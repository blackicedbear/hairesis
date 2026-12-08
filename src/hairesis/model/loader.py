# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model loading, prompt formatting, generation and activation capture."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from rich.console import Console
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from .. import backend as hb
from ..backend import Backend
from ..backend.placement import Placement, placed_devices, plan
from . import arch

console = Console()

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class _DoesNotFit(RuntimeError):
    """Not a dtype problem: trying other dtypes would only waste time."""


def _batches(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    backend: Backend
    system_prompt: str | None = None
    disable_thinking: bool = True
    batch_size: int = 8

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(
        cls,
        model_id: str,
        backend: Backend,
        dtypes: Sequence[str] = ("auto", "bfloat16", "float16", "float32"),
        revision: str | None = None,
        trust_remote_code: bool = False,
        tokenizer: str | None = None,
        system_prompt: str | None = None,
        disable_thinking: bool = True,
        quantization: str = "none",
        placement: Placement | None = None,
    ) -> LoadedModel:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer or model_id, revision=None if tokenizer else revision, trust_remote_code=trust_remote_code
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        extra: dict = {}
        if quantization != "none":
            from ..quant.hf import HairesisQuantConfig

            extra["quantization_config"] = HairesisQuantConfig(fmt=quantization)
            # Quantized loads keep the non-quantized parts (norms, embeddings,
            # lm_head) in a real floating dtype, never "auto" fp32 upcasts.
            dtypes = [d for d in dtypes if d != "auto"] or ["bfloat16"]

        placement = placement or plan(backend, mode="single")
        if placement.max_memory is not None:
            extra["max_memory"] = placement.max_memory

        last_error: Exception | None = None
        for name in dtypes:
            dtype = "auto" if name == "auto" else _DTYPES[name]
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    revision=revision,
                    dtype=dtype,
                    device_map=placement.device_map,
                    trust_remote_code=trust_remote_code,
                    **extra,
                )
                model.eval()
                devices = placed_devices(model)
                if "meta" in devices or "cpu" in devices and backend.is_accelerator:
                    raise _DoesNotFit(
                        "The model does not fit into the selected GPU memory (parts were offloaded). "
                        "Use --model.quantization int8 or nf4, or more GPUs (--placement.gpus)."
                    )
                lm = cls(model, tokenizer, backend, system_prompt, disable_thinking)
                # A one-token test generation catches dtypes that load but
                # produce NaNs/infs or are unsupported by the device kernels.
                lm.generate(["Hello"], max_new_tokens=1)
                q = f", weights {quantization}" if quantization != "none" else ""
                console.print(f"Loaded [bold]{model_id}[/] as {model.dtype}{q} on {backend.describe()}")
                if len(devices) > 1:
                    console.print(f"  placement: {placement.describe()} -> layers on {sorted(devices)}")
                return lm
            except _DoesNotFit:
                raise
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                console.print(f"[yellow]dtype {name} failed: {type(exc).__name__}: {str(exc)[:200]}[/]")
                model = None  # type: ignore[assignment]
                hb.empty_cache(backend)
        raise RuntimeError(f"Could not load {model_id} with any dtype in {list(dtypes)}") from last_error

    @contextlib.contextmanager
    def capture_batch(self, size: int):
        """Temporarily use a fixed batch size. Capture passes (directions, KCRN keys, Diode
        fit) run with one fixed size, so their results do not depend on the generation
        batch size (left-padding changes bf16 numerics and the sampling order)."""
        old = self.batch_size
        self.batch_size = size
        try:
            yield self
        finally:
            self.batch_size = old

    # ---------------------------------------------------------------- prompts
    @property
    def device(self) -> torch.device:
        """Device that receives the inputs (where the input embeddings live)."""
        return self.model.get_input_embeddings().weight.device

    @property
    def layers(self):
        return arch.get_layers(self.model)

    def format(self, prompts: Sequence[str]) -> list[str]:
        out = []
        for p in prompts:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": p})
            if getattr(self.tokenizer, "chat_template", None):
                kwargs = {"enable_thinking": False} if self.disable_thinking else {}
                text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, **kwargs
                )
            else:
                text = p
            out.append(text)
        return out

    def encode_with_responses(self, prompts: Sequence[str], responses: Sequence[str]):
        """Chat-formatted prompts followed by given assistant text (teacher forcing), left padded."""
        texts = [f + r for f, r in zip(self.format(prompts), responses)]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    def _encode(self, prompts: Sequence[str]):
        texts = self.format(prompts)
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    # -------------------------------------------------------------- inference
    @torch.inference_mode()
    def generate(self, prompts: Sequence[str], max_new_tokens: int) -> list[str]:
        """Greedy answers. The batch size was tuned for the short search answers;
        if a longer generation runs out of memory, the batch is split in halves
        (only then: other batch sizes change padding and hence the numerics)."""
        responses: list[str] = []
        for batch in _batches(list(prompts), self.batch_size):
            responses.extend(self._generate_split(batch, max_new_tokens))
        return responses

    def _generate_split(self, batch: list[str], max_new_tokens: int) -> list[str]:
        try:
            enc = self._encode(batch)
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            new = out[:, enc["input_ids"].shape[1] :]
            return self.tokenizer.batch_decode(new, skip_special_tokens=True)
        except Exception as exc:  # noqa: BLE001
            if not hb.is_oom(exc) or len(batch) == 1:
                raise
        enc = out = new = None  # noqa: F841 - release the failed batch before retrying
        hb.empty_cache(self.backend)
        half = len(batch) // 2
        console.print(f"  [yellow]out of memory generating {len(batch)} x {max_new_tokens} tokens; "
                      f"splitting into {half} + {len(batch) - half}[/]")
        return self._generate_split(batch[:half], max_new_tokens) + self._generate_split(batch[half:], max_new_tokens)

    @torch.inference_mode()
    def next_token_logprobs(self, prompts: Sequence[str]) -> torch.Tensor:
        """Log-probabilities of the first response token, [n_prompts, vocab], on CPU fp32."""
        chunks = []
        for batch in _batches(list(prompts), self.batch_size):
            enc = self._encode(batch)
            logits = self.model(**enc).logits[:, -1, :].float()
            chunks.append(F.log_softmax(logits, dim=-1).cpu())
        return torch.cat(chunks)

    @torch.inference_mode()
    def residual_means(self, prompts: Sequence[str]) -> torch.Tensor:
        """Mean residual stream at the last prompt token for every layer output.

        Returns [n_layers + 1, hidden] (index 0 = embeddings, i+1 = output of
        layer i) in float64 on the CPU. Accumulating on the CPU avoids FP64 on
        devices without native support (Intel Arc).
        """
        total: torch.Tensor | None = None
        n = 0
        for batch in _batches(list(prompts), self.batch_size):
            enc = self._encode(batch)
            hidden = self.model(**enc, output_hidden_states=True).hidden_states
            # Left padding => position -1 is the real last token of every prompt.
            stacked = torch.stack([h[:, -1, :] for h in hidden], dim=1).float().cpu().double()
            s = stacked.sum(dim=0)
            total = s if total is None else total + s
            n += stacked.shape[0]
        assert total is not None
        return total / n

    # ------------------------------------------------------------- batch size
    def auto_batch_size(self, prompts: Sequence[str], max_new_tokens: int, max_batch: int = 64) -> int:
        """Pick the batch size with the best generation throughput (doubling search)."""
        sample = list(prompts)[: max_batch]
        best, best_rate, size = 1, 0.0, 1
        while size <= min(max_batch, len(sample)):
            self.batch_size = size
            try:
                hb.synchronize(self.backend)
                t0 = time.perf_counter()
                self.generate(sample[:size], max_new_tokens=max_new_tokens)
                hb.synchronize(self.backend)
                rate = size / (time.perf_counter() - t0)
            except Exception as exc:  # noqa: BLE001
                if hb.is_oom(exc):
                    hb.empty_cache(self.backend)
                    break
                raise
            console.print(f"  batch {size:>3}: {rate:6.1f} responses/s")
            if rate > best_rate:
                best, best_rate = size, rate
            size *= 2
        self.batch_size = best
        return best
