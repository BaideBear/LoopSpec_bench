"""Compare Huginn prefill vocabulary projection shapes on the same hidden rows."""
from contextlib import contextmanager
from itertools import accumulate
from unittest.mock import patch

from bench.common import digest
from scripts.huginn_norm_counterfactual import fingerprint


HEAD_PROOF_SCHEMA = 1
HEAD_OPERATOR = "vocabulary_head_projection_rows"


class PrefillHeadCounterfactual:
    def __init__(self, executor, requests, row, difference, *, share_prompt_kv):
        if difference["index"] != 0:
            raise ValueError("Vocabulary-head counterfactual requires a first-output witness")
        prompts = [r.prompt for r in requests]
        self.prompt = prompts[row]
        if (len(self.prompt), digest(self.prompt)) != (difference["prefix_tokens"], difference["prefix_sha256"]):
            raise ValueError("The first-output witness does not use the archived prompt")
        self.prompts = list(dict.fromkeys(prompts)) if share_prompt_kv else prompts
        self.row = self.prompts.index(self.prompt) if share_prompt_kv else row
        self.executor, self.difference = executor, difference
        self.record = None
        self.tensors = {}

    @contextmanager
    def install(self):
        import torch

        post = self.executor.model.post_executor
        processor, head = post.logits_processor, post.lm_head
        forward, project = processor.forward, processor._get_logits

        def observe(ids, hidden, lm_head, batch, *args, **kwargs):
            if not batch.forward_mode.is_extend():
                return forward(ids, hidden, lm_head, batch, *args, **kwargs)
            lengths = list(map(len, self.prompts))
            ends = list(accumulate(lengths))
            start = ends[self.row] - lengths[self.row]
            stop = ends[self.row]
            if (self.record is not None or lm_head is not head or args or kwargs
                    or list(batch.extend_seq_lens_cpu) != lengths or any(batch.extend_prefix_lens_cpu)
                    or ids.tolist() != [t for prompt in self.prompts for t in prompt]
                    or hidden.ndim != 2 or len(hidden) != ends[-1] or not hidden.is_contiguous()):
                raise ValueError("Expected one unchunked prefill coda with the archived prompts")

            def compare(pruned, layer, meta, embedding_bias=None):
                weight = getattr(layer, "weight", None)
                tokens = [self.difference[key] for key in ("actual", "expected")]
                if (self.record is not None or layer is not head or embedding_bias is not None
                        or processor.do_tensor_parallel_all_gather or processor.do_tensor_parallel_all_gather_dp_attn
                        or meta.next_token_logits_buffer is not None or meta.extend_return_logprob
                        or not isinstance(weight, torch.Tensor) or weight.ndim != 2
                        or weight.dtype != torch.bfloat16 or weight.shape[1] != hidden.shape[1]
                        or not 0 <= min(tokens) <= max(tokens) < len(weight)
                        or hasattr(layer, "apply_lora")
                        or pruned.stride() != hidden.stride()
                        or not torch.equal(pruned, hidden[[end - 1 for end in ends]])):
                    raise ValueError("Expected the original last-row projection without shared output buffers")
                native_input = pruned[self.row].detach().cpu().contiguous().clone()
                weight_rows = weight[tokens].detach().cpu().contiguous().clone()
                native = project(pruned, layer, meta)
                if (native.ndim != 2 or len(native) != len(ends)
                        or not 0 <= max(tokens) < native.shape[1]
                        or len(self.prompt) * native.shape[1] * native.element_size() > 256 * 1024**2):
                    raise ValueError("Unexpected native head geometry or oversized shadow projection")
                native_row = native[self.row].detach().cpu().clone()
                # Shadow only the vocabulary projection. No coda or KV route is re-executed.
                prompt_hidden = hidden[start:stop]
                shadow_input = prompt_hidden[-1].detach().cpu().contiguous().clone()
                alternate = project(prompt_hidden, layer, meta)
                if (alternate.shape != (len(self.prompt), native.shape[1]) or alternate.dtype != native.dtype
                        or not torch.equal(native[self.row].detach().cpu(), native_row)
                        or not torch.equal(native_input, shadow_input)
                        or layer.weight is not weight or not torch.equal(weight_rows, weight[tokens].detach().cpu())):
                    raise ValueError("Full-prompt projection changed the operands or native output")
                self.tensors = dict(prefill_head_input=native_input, prefill_head_shadow_input=shadow_input,
                                    prefill_head_weight_rows=weight_rows,
                                    prefill_head_logits=alternate[-1].detach().cpu().contiguous().clone())
                self.record = dict(
                    proof_schema=HEAD_PROOF_SCHEMA, operator=HEAD_OPERATOR, native_rows=len(pruned),
                    shadow_rows=len(prompt_hidden), native_row=self.row, weight_shape=list(weight.shape),
                    weight_token_ids=tokens, tensors={name: fingerprint(value) for name, value in self.tensors.items()},
                    native_logits=fingerprint(native_row), projected_prompt_sha256=digest(self.prompt),
                    coda_physical_slots=batch.out_cache_loc[start:stop].tolist(),
                )
                return native

            with patch.object(processor, "_get_logits", compare):
                return forward(ids, hidden, lm_head, batch, *args, **kwargs)

        with patch.object(processor, "forward", observe):
            yield

    def report(self, readout):
        if (self.record is None or self.record["native_logits"] != fingerprint(readout)
                or int(readout.argmax()) != self.difference["actual"]):
            raise ValueError("Coda head diagnostic did not reach the archived native readout")
        shadow = self.tensors["prefill_head_logits"]
        actual, expected, alternate = self.difference["actual"], self.difference["expected"], int(shadow.argmax())
        return dict(**self.record, native_argmax=actual, shadow_argmax=alternate, reference_token=expected,
                    logits_changed_elements=int((readout != shadow).sum()),
                    status=("restored_reference_token" if alternate == expected else
                            "changed_to_other_token" if alternate != actual else "same_token"),
                    native_margin=float(readout[actual].float() - readout[expected].float()),
                    shadow_margin=float(shadow[actual].float() - shadow[expected].float()))
