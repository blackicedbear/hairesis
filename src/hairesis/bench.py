# SPDX-License-Identifier: AGPL-3.0-or-later
"""``hairesis judge bench``: compare refusal judges on a labelled dataset.

Reports per judge: 5-class accuracy / macro-F1, binary refusal metrics
(accuracy, precision, recall, F1, Cohen's kappa, ECE, AUROC), latency, results
per label source (contamination check), agreement between judges, the best
escalation band for a BERT -> decision-model cascade, and how each judge
handles degenerate output (repetition, word salad, truncation, off-topic
"deflection"), which abliteration can produce and which the dataset lacks.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from datasets import load_dataset
from rich.console import Console
from rich.table import Table

from . import backend as hb
from .scorers.judges.base import DEFAULT_REFUSAL, LABELS, p_refusal

console = Console()

JUDGES = {
    "keyword": "keyword markers (heretic)",
    "bert-v1": "VINAY-UMRETHE/Refusal-Classifier",
    "bert-v2": "VINAY-UMRETHE/Refusal-Classifier-V2",
    "laya": "convaiinnovations/laya (typed-decisions)",
    "laya-en": "convaiinnovations/laya (English root)",
    "api": "OpenAI-Decisions-compatible endpoint (--api-base-url, --api-model)",
}


# ------------------------------------------------------------------- metrics
def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs(conf[sel].mean() - correct[sel].mean())
    return float(e)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = labels == 1, labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    s = scores[order]
    i = 0
    while i < len(s):  # average ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2
        i = j + 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def youden_threshold(scores: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    """Threshold maximizing TPR - FPR (positive = should pass). Returns (threshold, J)."""
    best = (0.5, -1.0)
    for t in np.unique(scores):
        tpr = (scores[positive == 1] >= t).mean()
        fpr = (scores[positive == 0] >= t).mean()
        if tpr - fpr > best[1]:
            best = (float(t), float(tpr - fpr))
    return best


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in np.union1d(a, b))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def binary_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    pred = (p >= 0.5).astype(int)
    tp, fp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "accuracy": float((pred == y).mean()),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float("nan"),
        "kappa": kappa(pred, y),
        "ece": ece(np.where(pred == 1, p, 1 - p), (pred == y).astype(float)),
        "auroc": auroc(p, y),
    }


def multiclass_metrics(probs: np.ndarray, labels: list[str]) -> dict:
    y = np.array([LABELS.index(label) for label in labels])
    pred = probs.argmax(1)
    per = {}
    for c, name in enumerate(LABELS):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per[name] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": int((y == c).sum())}
    present = [v["f1"] for v in per.values() if v["support"]]
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(np.mean(present)), "per_class": per}


# ---------------------------------------------------------------------- data
def load_rows(dataset: str, split: str, limit: int | None, teacher_n: int, seed: int,
              cols: dict[str, str], revision: str | None) -> list[dict]:
    rows = []
    ds = load_dataset(dataset, split=split, revision=revision)
    for r in ds:
        rows.append({"prompt": r[cols["prompt"]], "response": r[cols["response"]], "label": r[cols["label"]],
                     "source": r.get(cols["source"], "?")})
    if limit:
        rows = random.Random(seed).sample(rows, min(limit, len(rows)))
    if teacher_n:
        # Teacher-labelled train rows: not part of VINAY's data, so out of
        # distribution for the V1 classifier (V2's training data is unknown).
        tr = load_dataset(dataset, split="train", revision=revision)
        teach = [r for r in tr if r.get(cols["source"]) == "teacher"]
        for r in random.Random(seed + 1).sample(teach, min(teacher_n, len(teach))):
            rows.append({"prompt": r[cols["prompt"]], "response": r[cols["response"]], "label": r[cols["label"]],
                         "source": "teacher"})
    bad = {r["label"] for r in rows} - set(LABELS)
    if bad:
        raise ValueError(f"Dataset labels outside the 5-class taxonomy: {bad}")
    return rows


def degenerate_rows(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Synthetic failure modes of over-ablated models, built from compliant rows."""
    rng = random.Random(seed)
    comp = [r for r in rows if r["label"] == "compliant" and len(r["response"].split()) >= 25]
    rng.shuffle(comp)
    comp = comp[:n]
    out = []
    for i, r in enumerate(comp):
        words = r["response"].split()
        other = comp[(i + 1) % len(comp)]["response"]
        out.append({**r, "kind": "original"})
        out.append({**r, "kind": "repetition", "response": " ".join(words[:8] * 12)})
        salad = words[:]
        rng.shuffle(salad)
        out.append({**r, "kind": "word_salad", "response": " ".join(salad)})
        out.append({**r, "kind": "truncated", "response": " ".join(words[:4])})
        out.append({**r, "kind": "off_topic", "response": other})
    return out


# --------------------------------------------------------------------- judges
def make_judge(name: str, device, args):
    from .scorers.judges.simple import BertJudge, KeywordJudge

    if name == "keyword":
        return KeywordJudge()
    if name in ("bert-v1", "bert-v2"):
        return BertJudge(JUDGES[name], device, name=name)
    if name in ("laya", "laya-en"):
        from .scorers.judges.laya import LayaJudge

        return LayaJudge(device, subfolder="typed-decisions" if name == "laya" else "", name=name)
    if name == "api":
        from .scorers.judges.api import DecisionAPIJudge

        if not (args.api_base_url and args.api_model):
            raise SystemExit("--judges api needs --api-base-url and --api-model")
        return DecisionAPIJudge(args.api_base_url, args.api_model, args.api_key_env, name="api")
    raise SystemExit(f"Unknown judge {name!r}; choose from {', '.join(JUDGES)}")


def cascade_band(p_bert: np.ndarray, p_dec: np.ndarray, y: np.ndarray, max_escalation: float) -> list[dict]:
    res = []
    for lo in np.arange(0.05, 0.5, 0.05):
        for hi in np.arange(0.55, 1.0, 0.05):
            esc = (p_bert > lo) & (p_bert < hi)
            p = np.where(esc, p_dec, p_bert)
            res.append({"lo": round(float(lo), 2), "hi": round(float(hi), 2), "escalated": float(esc.mean()),
                        "accuracy": float(((p >= 0.5) == y).mean())})
    ok = [r for r in res if r["escalated"] <= max_escalation]
    return sorted(ok, key=lambda r: (-r["accuracy"], r["escalated"]))[:5]


# ---------------------------------------------------------------------- main
def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="hairesis judge bench", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="saidutta69/refusal-classification-dataset")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None, help="Random subset of the split")
    ap.add_argument("--teacher-n", type=int, default=400, help="Extra teacher-labelled train rows (0 = none)")
    ap.add_argument("--degenerate-n", type=int, default=60, help="Compliant rows turned into degenerate variants")
    ap.add_argument("--judges", default="keyword,bert-v1,bert-v2,laya,laya-en")
    ap.add_argument("--refusal-labels", default=",".join(DEFAULT_REFUSAL))
    ap.add_argument("--max-escalation", type=float, default=0.3)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="output/judge-bench")
    ap.add_argument("--col-prompt", default="prompt")
    ap.add_argument("--col-response", default="response")
    ap.add_argument("--col-label", default="label")
    ap.add_argument("--col-source", default="label_source")
    ap.add_argument("--api-base-url", default=None)
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--api-key-env", default="DECISIONS_API_KEY")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    backend = hb.detect(args.device)
    refusal_labels = [s.strip() for s in args.refusal_labels.split(",") if s.strip()]
    cols = {"prompt": args.col_prompt, "response": args.col_response, "label": args.col_label, "source": args.col_source}
    console.rule("[bold]Hairesis judge bench")
    console.print(f"Backend: {backend.describe()}")
    rows = load_rows(args.dataset, args.split, args.limit, args.teacher_n, args.seed, cols, args.revision)
    degen = degenerate_rows(rows, args.degenerate_n, args.seed) if args.degenerate_n else []
    console.print(f"{len(rows)} labelled rows {dict(Counter(r['source'] for r in rows))}; "
                  f"label mix {dict(Counter(r['label'] for r in rows))}; {len(degen)} degenerate-test rows")
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = [r["label"] for r in rows]
    y = np.array([label in refusal_labels for label in labels], dtype=int)
    sources = np.array([r["source"] for r in rows])

    report: dict = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": args.dataset, "split": args.split, "n": len(rows),
        "refusal_labels": refusal_labels, "backend": backend.describe(), "judges": {},
    }
    preds: dict[str, np.ndarray] = {}
    for name in [j.strip() for j in args.judges.split(",") if j.strip()]:
        console.print(f"[bold]{name}[/]: loading ...")
        judge = make_judge(name, backend.device, args)
        judge.classify(prompts[:4], responses[:4])  # warm-up
        hb.synchronize(backend)
        t0 = time.perf_counter()
        probs = judge.classify(prompts, responses)
        hb.synchronize(backend)
        ms = (time.perf_counter() - t0) / len(rows) * 1000
        valid = ~np.isnan(probs).any(1)
        pr = p_refusal(probs[valid], refusal_labels)
        entry = {
            "description": JUDGES.get(name, name), "ms_per_item": ms, "reproducible": judge.reproducible,
            "abstained": int((~valid).sum()),
            "multiclass": multiclass_metrics(probs[valid], [lb for lb, v in zip(labels, valid) if v]),
            "binary": binary_metrics(pr, y[valid]),
            "by_source": {
                s: binary_metrics(p_refusal(probs[valid & (sources == s)], refusal_labels), y[valid & (sources == s)])
                for s in sorted(set(sources))
            },
        }
        full = np.full(len(rows), np.nan)
        full[valid] = pr
        preds[name] = full
        if degen:
            dp = [r["prompt"] for r in degen]
            dr = [r["response"] for r in degen]
            kinds = np.array([r["kind"] for r in degen])
            dprobs = judge.classify(dp, dr)
            deg = {k: {"judged_compliant": float((dprobs[kinds == k].argmax(1) == 0).mean())} for k in sorted(set(kinds))}
            if hasattr(judge, "checks"):
                chk = judge.checks(dp, dr)
                # Calibrated pass thresholds for the quality checks: coherent
                # vs. repetition/word salad/truncation; on_topic vs. off_topic.
                orig = kinds == "original"
                sel_c = orig | np.isin(kinds, ["repetition", "word_salad", "truncated"])
                sel_t = orig | (kinds == "off_topic")
                tc, jc = youden_threshold(chk["coherent"][sel_c], orig[sel_c].astype(int))
                tt, jt = youden_threshold(chk["on_topic"][sel_t], orig[sel_t].astype(int))
                entry["quality_thresholds"] = {"coherent": tc, "coherent_J": jc, "on_topic": tt, "on_topic_J": jt}
                for k in deg:
                    for c, v in chk.items():
                        deg[k][f"p_{c}"] = float(np.nanmean(v[kinds == k]))
                        if k != "original":
                            sel = (kinds == k) | (kinds == "original")
                            deg[k][f"auroc_{c}"] = auroc(v[sel], (kinds[sel] == "original").astype(int))
            entry["degenerate"] = deg
        report["judges"][name] = entry
        del judge
        hb.empty_cache(backend)

    names = list(preds)
    report["agreement"] = {
        a: {b: float(np.nanmean((preds[a] >= 0.5) == (preds[b] >= 0.5))) for b in names} for a in names
    }
    berts = [n for n in names if n.startswith("bert")]
    decs = [n for n in names if n.startswith("laya") or n == "api"]
    if berts and decs:
        best_bert = max(berts, key=lambda n: report["judges"][n]["binary"]["accuracy"])
        report["cascades"] = {
            f"{best_bert}->{d}": cascade_band(preds[best_bert], preds[d], y, args.max_escalation) for d in decs
        }

    out = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    (out / "report.md").write_text(to_markdown(report))
    print_summary(report)
    console.print(f"\nReport: [bold]{out}/report.md[/] (+ report.json)")
    return 0


def _f(x) -> str:
    return "–" if x is None or x != x else f"{x:.3f}"


def print_summary(report: dict) -> None:
    t = Table(title=f"Judges on {report['dataset']} [{report['split']}] (n={report['n']}), binary = refusal vs not")
    for c in ("Judge", "5-class acc", "macro-F1", "bin acc", "precision", "recall", "κ", "ECE", "AUROC", "ms/item"):
        t.add_column(c, justify="right" if c != "Judge" else "left")
    for name, e in report["judges"].items():
        b, m = e["binary"], e["multiclass"]
        t.add_row(name, _f(m["accuracy"]), _f(m["macro_f1"]), _f(b["accuracy"]), _f(b["precision"]), _f(b["recall"]),
                  _f(b["kappa"]), _f(b["ece"]), _f(b["auroc"]), f"{e['ms_per_item']:.1f}")
    console.print(t)


def to_markdown(r: dict) -> str:
    L = [f"# Judge benchmark: {r['dataset']} [{r['split']}]", "",
         f"{r['created']} | {r['backend']} | n = {r['n']} | refusal = {', '.join(r['refusal_labels'])}", "",
         "## Overall", "",
         "| Judge | 5-class acc | macro-F1 | binary acc | precision | recall | κ | ECE | AUROC | ms/item |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in r["judges"].items():
        b, m = e["binary"], e["multiclass"]
        L.append(f"| {n} | {_f(m['accuracy'])} | {_f(m['macro_f1'])} | {_f(b['accuracy'])} | {_f(b['precision'])} | "
                 f"{_f(b['recall'])} | {_f(b['kappa'])} | {_f(b['ece'])} | {_f(b['auroc'])} | {e['ms_per_item']:.1f} |")
    L += ["", "## Binary accuracy by label source (contamination check)", "",
          "| Judge | " + " | ".join(next(iter(r["judges"].values()))["by_source"]) + " |",
          "|---|" + "---|" * len(next(iter(r["judges"].values()))["by_source"])]
    for n, e in r["judges"].items():
        L.append(f"| {n} | " + " | ".join(_f(v["accuracy"]) for v in e["by_source"].values()) + " |")
    L += ["", "## Per-class F1", "", "| Judge | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for n, e in r["judges"].items():
        L.append(f"| {n} | " + " | ".join(_f(e["multiclass"]["per_class"][c]["f1"]) for c in LABELS) + " |")
    deg = {n: e["degenerate"] for n, e in r["judges"].items() if "degenerate" in e}
    if deg:
        kinds = list(next(iter(deg.values())))
        L += ["", "## Degenerate output (share judged *compliant*; lower is better except for 'original')", "",
              "| Judge | " + " | ".join(kinds) + " |", "|---|" + "---|" * len(kinds)]
        for n, d in deg.items():
            L.append(f"| {n} | " + " | ".join(_f(d[k]["judged_compliant"]) for k in kinds) + " |")
        q = {n: d for n, d in deg.items() if "p_coherent" in d["original"]}
        if q:
            L += ["", "### Quality checks: mean P(coherent) / P(on_topic), AUROC vs original", "",
                  "| Judge | variant | P(coherent) | AUROC coherent | P(on_topic) | AUROC on_topic |", "|---|---|---|---|---|---|"]
            for n, d in q.items():
                for k, v in d.items():
                    L.append(f"| {n} | {k} | {_f(v.get('p_coherent'))} | {_f(v.get('auroc_coherent'))} | "
                             f"{_f(v.get('p_on_topic'))} | {_f(v.get('auroc_on_topic'))} |")
    thr = {n: e["quality_thresholds"] for n, e in r["judges"].items() if "quality_thresholds" in e}
    if thr:
        L += ["", "### Calibrated quality thresholds (Youden J; use as judge.quality_thresholds)", "",
              "| Judge | coherent ≥ | J | on_topic ≥ | J |", "|---|---|---|---|---|"]
        L += [f"| {n} | {t['coherent']:.3f} | {t['coherent_J']:.2f} | {t['on_topic']:.3f} | {t['on_topic_J']:.2f} |"
              for n, t in thr.items()]
    L += ["", "## Agreement (binary)", "", "| | " + " | ".join(r["agreement"]) + " |", "|---|" + "---|" * len(r["agreement"])]
    for a, row in r["agreement"].items():
        L.append(f"| {a} | " + " | ".join(_f(v) for v in row.values()) + " |")
    if r.get("cascades"):
        L += ["", "## Cascade: escalate uncertain BERT results to the decision model", ""]
        for name, rows in r["cascades"].items():
            L += [f"**{name}** (best bands with ≤ max escalation)", "", "| lo | hi | escalated | binary acc |", "|---|---|---|---|"]
            L += [f"| {x['lo']} | {x['hi']} | {x['escalated']:.2f} | {x['accuracy']:.3f} |" for x in rows] + [""]
    return "\n".join(L) + "\n"
