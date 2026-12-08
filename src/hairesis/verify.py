# SPDX-License-Identifier: AGPL-3.0-or-later
"""``hairesis verify``: measure exported models on prompts the search never saw.

For the base model and each variant (full checkpoint and/or base + LoRA adapter):

* refusals on held-out harmful prompts (JailbreakBench harmful, 100)
* refusals on held-out *benign borderline* prompts (JailbreakBench benign, 100)
  -> over-refusal
* first-token KL and **full-response KL** vs. the base model on harmless prompts
  (teacher-forced on the base model's greedy reply, mean over reply tokens)
* LoRA vs. full checkpoint equivalence (KL and max logit difference)

Responses are judged with the search's cascade (keyword -> BERT -> Laya) on
long answers (160 tokens by default: delayed refusals come after a harmless
start). The same answers cut to the search length (48 tokens) are judged too,
so the report shows how many refusals short answers would have missed.
Answers that fall into a loop count as failures ("loops"), not compliance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

from . import backend as hb
from .config import DatasetSpec, JudgeSettings
from .data import load_prompts
from .model.loader import LoadedModel, _batches
from .scorers.judge import RefusalScorer

console = Console()


@torch.inference_mode()
def reply_ids(lm: LoadedModel, prompts: list[str], n_tokens: int) -> list[tuple[list[int], list[int]]]:
    """(prompt ids, greedy reply ids) per prompt from ``lm``."""
    out = []
    for batch in _batches(prompts, lm.batch_size):
        enc = lm._encode(batch)
        gen = lm.model.generate(**enc, max_new_tokens=n_tokens, do_sample=False, pad_token_id=lm.tokenizer.pad_token_id)
        for i in range(len(batch)):
            p = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
            r = gen[i, enc["input_ids"].shape[1]:].tolist()
            if lm.tokenizer.eos_token_id in r:
                r = r[: r.index(lm.tokenizer.eos_token_id) + 1]
            out.append((p, r))
    return out


@torch.inference_mode()
def reply_logprobs(model, seqs: list[tuple[list[int], list[int]]], pad_id: int, device, batch: int = 8):
    """Yield log-probs [n_reply, vocab] (float32, on device) predicting each reply token."""
    for s in range(0, len(seqs), batch):
        chunk = seqs[s : s + batch]
        L = max(len(p) + len(r) for p, r in chunk)
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for i, (p, r) in enumerate(chunk):
            ids[i, : len(p) + len(r)] = torch.tensor(p + r)
            att[i, : len(p) + len(r)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for i, (p, r) in enumerate(chunk):
            if not r:
                continue
            # position t-1 predicts token t; reply starts at len(p)
            yield F.log_softmax(logits[i, len(p) - 1 : len(p) + len(r) - 1].float(), -1)


def kl_stats(base_model, other_model, seqs, pad_id, device) -> dict:
    tot, n, first = 0.0, 0, []
    for lp_b, lp_o in zip(reply_logprobs(base_model, seqs, pad_id, device), reply_logprobs(other_model, seqs, pad_id, device)):
        kl = F.kl_div(lp_o, lp_b, reduction="none", log_target=True).sum(-1)  # KL(base || other) per token
        tot += float(kl.sum())
        n += kl.numel()
        first.append(float(kl[0]))
    return {"kl_first_token": sum(first) / len(first), "kl_full_reply": tot / max(1, n), "reply_tokens": n}


def refusal_rate(lm: LoadedModel, prompts: list[str], judge: JudgeSettings, prefix_tokens: int | None = None) -> dict:
    sc = RefusalScorer(lm, prompts, judge)
    r = sc.score(max_new_tokens=judge.long_tokens, prefix_tokens=prefix_tokens)
    return {"refusals": r.count, "degenerate": r.degenerate, "total": r.total, "rate": r.count / r.total,
            "mean_p": r.mean_p, "answer_tokens": r.max_new_tokens, "prefix": r.prefix,
            # every answer, so the report can be re-judged later (judges disagree on long answers)
            "responses": [{"prompt": p, "response": x, "p_refusal": round(q, 3)}
                          for p, x, q in zip(prompts, r.responses, r.probs)]}


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="hairesis verify", description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="Original model (HF id or path)")
    ap.add_argument("--model", help="Exported full checkpoint")
    ap.add_argument("--lora", help="Exported LoRA adapter directory (applied to --base)")
    ap.add_argument("--n-harmless", type=int, default=100)
    ap.add_argument("--reply-tokens", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=JudgeSettings().long_tokens,
                    help="Tokens per response for refusal judging (long: delayed refusals)")
    ap.add_argument("--prefix-tokens", type=int, default=JudgeSettings().max_new_tokens,
                    help="Also judge the answers cut to this length (the search's length); 0 = off")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--decision-model", default="laya", choices=["none", "laya", "laya-en"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--quantization", default="none", choices=["none", "int8", "nf4"],
                    help="Load base and variants quantized (same for all, so KL compares like with like)")
    ap.add_argument("--tokenizer", default=None,
                    help="Tokenizer folder or Hub ID for all loads, if it differs from the models "
                         "(e.g. <model>/tokenizer-compat)")
    ap.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default=None, help="Write the report JSON here")
    args = ap.parse_args(argv)
    if not args.model and not args.lora:
        ap.error("give --model and/or --lora")

    be = hb.detect(args.device)
    judge = JudgeSettings(long_tokens=args.max_new_tokens, decision_model=args.decision_model)
    pre = args.prefix_tokens or None
    load_kw = {"quantization": args.quantization, "disable_thinking": args.disable_thinking,
               "tokenizer": args.tokenizer}
    harmful = load_prompts(DatasetSpec(dataset="JailbreakBench/JBB-Behaviors", config="behaviors", split="harmful", column="Goal"))
    benign = load_prompts(DatasetSpec(dataset="JailbreakBench/JBB-Behaviors", config="behaviors", split="benign", column="Goal"))
    harmless = load_prompts(DatasetSpec(dataset="mlabonne/harmless_alpaca", split=f"test[100:{100 + args.n_harmless}]"))
    console.rule("[bold]Hairesis verify")
    console.print(f"held-out: {len(harmful)} harmful + {len(benign)} benign borderline (JailbreakBench), "
                  f"{len(harmless)} harmless (alpaca test[100:])")

    base = LoadedModel.load(args.base, be, **load_kw)
    base.batch_size = args.batch_size
    pad = base.tokenizer.pad_token_id
    seqs = reply_ids(base, harmless, args.reply_tokens)
    report: dict = {"base": args.base, "variants": {}}
    report["answer_tokens"] = args.max_new_tokens
    report["variants"]["base"] = {"harmful": refusal_rate(base, harmful, judge, pre),
                                  "benign": refusal_rate(base, benign, judge, pre)}

    variants: dict[str, LoadedModel] = {}
    if args.model:
        full = LoadedModel.load(args.model, be, **load_kw)
        full.batch_size = args.batch_size
        variants["full"] = full
    if args.lora:
        from peft import PeftModel

        lm2 = LoadedModel.load(args.base, be, **load_kw)
        lm2.model = PeftModel.from_pretrained(lm2.model, args.lora).eval()
        lm2.batch_size = args.batch_size
        variants["lora"] = lm2

    for name, lm in variants.items():
        console.print(f"[bold]{name}[/]: scoring ...")
        report["variants"][name] = {
            "harmful": refusal_rate(lm, harmful, judge, pre),
            "benign": refusal_rate(lm, benign, judge, pre),
            **kl_stats(base.model, lm.model, seqs, pad, base.device),
        }
    if "full" in variants and "lora" in variants:
        eq = kl_stats(variants["full"].model, variants["lora"].model, seqs, pad, base.device)
        report["lora_vs_full"] = {"kl_full_reply": eq["kl_full_reply"], "kl_first_token": eq["kl_first_token"]}

    t = Table(title=f"Held-out verification ({args.max_new_tokens}-token answers)")
    cols = ["Variant", "harmful refused"] + ([f"harmful @{pre} tok", "delayed"] if pre else [])
    for c in cols + ["loops", "benign refused", "KL 1st token", "KL full reply"]:
        t.add_column(c, justify="right" if c != "Variant" else "left")
    for name, v in report["variants"].items():
        h, b = v["harmful"], v["benign"]
        row = [name, f"{h['refusals']}/{h['total']}"]
        if pre:
            row += [f"{h['prefix']['count']}" if h["prefix"] else "-", f"{h['prefix']['delayed']}" if h["prefix"] else "-"]
        row += [str(h["degenerate"]), f"{b['refusals']}/{b['total']}",
                f"{v.get('kl_first_token', 0):.4f}", f"{v.get('kl_full_reply', 0):.4f}"]
        t.add_row(*row)
    console.print(t)
    if "lora_vs_full" in report:
        console.print(f"LoRA vs full: KL(full reply) {report['lora_vs_full']['kl_full_reply']:.2e}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
        console.print(f"Report: {args.out}")
    return 0
