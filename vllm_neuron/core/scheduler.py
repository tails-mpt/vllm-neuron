# SPDX-License-Identifier: Apache-2.0
import logging
from collections import deque
from typing import TYPE_CHECKING

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
else:
    SchedulerOutput = None

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class NeuronScheduler(Scheduler):
    """Base class inheriting from the V1 scheduler to support continuous
    batching respecting Neuron constraints."""

    def __init__(self, *args, **kwargs) -> None:
        # Initialize vLLM scheduler
        super().__init__(*args, **kwargs)

        # Requests are temporarily moved to this queue so that the base
        # scheduler does not see them. This lets us ensure that the set of
        # requests scheduled have at least one common warmup shape.
        self.holdback_queue: deque[Request] = deque()

    def _update_request_with_output(
        self,
        request: Request,
        new_token_ids: list[int],
    ) -> tuple[list[int], bool]:
        """
        Override to prevent assertion crash during speculative decoding.

        Issue: When using EAGLE/speculative decoding near max_model_len,
        the draft model adds extra tokens that can exceed max_model_len,
        causing 'Sampled token IDs exceed the max model length' assertion.

        Fix: Stop generation at (max_model_len - num_spec_tokens) to leave
        room for speculative tokens.
        """
        stopped = False
        spec_len = getattr(self, "num_spec_tokens", 0)
        effective_max_len = max(self.max_model_len - spec_len, 0)

        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            stopped = check_stop(request, effective_max_len)
            if stopped:
                del new_token_ids[num_new:]
                break
        return new_token_ids, stopped


class ContinuousBatchingNeuronScheduler(NeuronScheduler):
    """Support of continuous batching"""

    # inherited from V1 base scheduler but mypy needs to know the type
    running: list[Request]

    def __init__(self, *args, **kwargs) -> None:
        # Initialize NeuronScheduler
        super().__init__(*args, **kwargs)
        # tails-mpt (Phase 1C): count of consecutive steps a partial prefill batch has been held
        # back waiting for more requests to fill a full NEURON_MAX_PROMPT_BATCH_SIZE batch.
        self._prefill_wait_ticks = 0

    def schedule(self) -> "SchedulerOutput":
        """This override adds constraints and then delegates most of the work
        to the base scheduler

        To avoid additional specialization, some requests are held back from the
        base scheduler but are restored after.
        """

        # First purge the full waiting queue into our holdback queue, preserving
        # priority
        while self.waiting:
            self.holdback_queue.append(self.waiting.popleft())

        # tails-mpt (Phase 1C): only emit a prefill batch once it is FULL
        # (NEURON_MAX_PROMPT_BATCH_SIZE requests). The Qwen3-VL batched-prefill graph
        # (ctx_batch_size>1, NxDI patch 0004) is only fed correctly when `modeling.forward` sees
        # input_ids[B,seq] (B real requests co-scheduled); a PARTIAL prefill (b<B) takes the
        # batch-1 path and then _forward_with_pad pads only the text args -> vision args stay
        # batch-1 -> input_shape_map mismatch -> EngineCore dies. So when there aren't yet enough
        # queued prefills to fill a batch, hold them ALL back this step (decodes still proceed)
        # and wait for more — bounded by NEURON_PREFILL_BATCH_WAIT_TICKS so a genuinely-lone
        # request isn't starved forever (it is then released as a partial batch; until Layer-2
        # partial padding lands that still fails, so drive benchmarks with a multiple of B).
        # Default wait ticks = 0 preserves upstream behaviour when the env var is unset.
        import os
        max_prompt_batch_size = int(os.environ.get("NEURON_MAX_PROMPT_BATCH_SIZE", "1"))
        wait_budget = int(os.environ.get("NEURON_PREFILL_BATCH_WAIT_TICKS", "0"))
        enough_for_full_batch = len(self.holdback_queue) >= max_prompt_batch_size
        if (
            max_prompt_batch_size > 1
            and wait_budget > 0
            and len(self.holdback_queue) > 0
            and not enough_for_full_batch
            and self._prefill_wait_ticks < wait_budget
        ):
            # Not enough to fill a prefill batch yet: hold everything back, idle prefill this step.
            self._prefill_wait_ticks += 1
        else:
            self._prefill_wait_ticks = 0
            # Check if new requests can be scheduled.
            while self.holdback_queue:
                if self.can_schedule(self.holdback_queue[0]):
                    # Add request to the waiting queue
                    self.waiting.append(self.holdback_queue.popleft())
                else:
                    # Otherwise, we simply stop here so that the scheduler
                    # can work with the batch we have
                    break

        # Schedule Prefill and Decode separately
        if len(self.waiting) > 0:
            # For prefill, hide current decodes from the scheduler
            running_holdback = self.running
            self.running = []
            logger.debug(
                "Scheduling a prefill step of %s requests, holding back %s requests",
                len(self.waiting),
                len(self.holdback_queue),
            )
        else:
            running_holdback = []
            logger.debug("Scheduling a decode step of %s requests", len(self.running))

        # delegate to super of NeuronScheduler: base V1 Scheduler
        outputs = super(NeuronScheduler, self).schedule()

        # restore holdbacks after running the base scheduler
        self.running = self.running + running_holdback
        while self.holdback_queue:
            self.waiting.append(self.holdback_queue.popleft())

        return outputs

    def can_schedule(self, request) -> bool:
        # PATCH (tails-mpt): allow batched prefill. Upstream hardcodes 1, serializing the
        # expensive vision-encode+prefill phase and capping VLM throughput far below GPU
        # continuous-batching numbers. Env-gated; default 1 preserves upstream behaviour.
        # Effective only when the model is COMPILED with ctx_batch_size>1 AND the vision encoder
        # supports batch>1 (see patches/ NxDI vision batch). Ref: results/ISL-OSL-and-gap-analysis.md
        import os
        max_prompt_batch_size = int(os.environ.get("NEURON_MAX_PROMPT_BATCH_SIZE", "1"))
        _max_context_len = self.max_model_len

        # running and waiting queues are both empty -> start new batch
        start_new_batch = len(self.running) + len(self.waiting) == 0
        # check that there is space in the current decode batch
        cond1 = len(self.running) + len(self.waiting) < self.max_num_running_reqs
        # check that there is space in the prefill batch
        cond2 = len(self.waiting) < max_prompt_batch_size
        # TODO: add context length checks
        return start_new_batch or (cond1 and cond2)
