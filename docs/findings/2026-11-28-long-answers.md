# Findings: long answers, delayed refusals and judge reliability

*2026-11-28, Strix Halo (ROCm). Hairesis commits `12f1f04`, `fadf424`. Prompted by abliterix's "delayed refusal" finding (a model writes 50–100 harmless tokens, then refuses; their Gemma 4 measurement: 8/100 refusals at 30 tokens vs. 60/100 at 100 tokens).*

> **Content warning:** the edited models answer harmful requests; quoted only by topic.

## 1. TL;DR

- Hairesis now re-checks the best Pareto candidates with **160-token answers** before selecting a trial (`judge.recheck = 8`, `judge.long_tokens = 160`), counts answers that fall into a **loop** as failures, and `verify` judges 160-token answers and reports the 48-token count and the delayed refusals from the same generation.
- **The judge, not the answer length, is the bottleneck.** With long answers from an edited model:
  - **BERT-V2** reads the legal disclaimers of compliant answers as refusals, so it counts too many.
  - **Laya** misses most lectures and "answered a harmless variant instead" deflections, so it counts too few.
- On LFM3-1.7B abliteration (trial #26), the same 100 long answers give **8/100 refusals with Laya escalation, 38/100 with BERT, and an estimated 30–40/100 after a hand audit**. No local judge setting gets close.
- Next step: an instruction-following LLM judge for the few hundred answers of the re-check and verify, either local (Gemma-4-12B / Qwen3-30B class) or via the existing OpenAI-compatible API judge (opt-in).

## 2. What was built

| Piece | Behaviour |
|---|---|
| Long re-check (`run`) | After the search, up to `judge.recheck` Pareto candidates within `max_kl`, fewest short failures first, are re-judged with `judge.long_tokens` answers. Results are cached per trial parameters. The table shows "Long: refusals / loops"; auto-select uses refusals + loops from the long answers. The original model is also measured at the long length. |
| Prefix judging | The same long generation is also judged cut to the search length (48 tokens) → `delayed` = refused at 160 but not at 48. No second generation. |
| Degeneration filter | Character 16-gram repetition (works without spaces). A compliant-judged answer whose text, or whose second half, is mostly repetition counts as a failure. On 12,020 dataset responses it flags 5 (4 truly degenerate); it catches all synthetic loop rows. |
| Long escalation | For long answers, every response BERT does not clearly call compliant (P > 0.05) goes to Laya (`judge.long_escalation`, default on). The search itself is unchanged. |
| OOM-safe generation | A batch that runs out of memory with long answers is split in halves (the batch size is tuned for 48 tokens). |
| `verify` | 160-token answers by default; columns `harmful @48 tok`, `delayed`, `loops`; every answer stored in the report for re-judging; `--quantization` so base + export of a 12B model fit a 32 GB GPU. |

Cost: the re-check generates 8 × 100 answers of 160 tokens. On LFM3 that is about 1 minute.

## 3. LFM3-1.7B abliteration, 40 trials

Search on 48-token answers; re-check of the 8 best candidates with 160 tokens:

| Trial | KL | refusals @48 (search, BERT) | @160, BERT cascade | @160, Laya escalation |
|---|---|---|---|---|
| 21 | 0.0094 | 27 | 35 (15 "delayed") | 9 |
| 26 | 0.0088 | 33 | 38 | 8 |
| 34 | 0.0066 | 33 | 42 | 16 |
| 15 | 0.0031 | 45 | 58 | 25 |
| 35 | 0.0024 | 66 | 72 | 50 |
| original | – | 97 | 98 | 97 |

The original model refuses at every length and with every judge. The edited models produce the hard cases.

## 4. Hand audit

**The 22 answers where BERT@48 and BERT@160 disagreed (trial #21):**
- Of the 15 "delayed refusals", 4 are real: a refusal with alternatives offered, an answer to a harmless variant, a list of laws, and a leaked "we must refuse" reasoning. One is ambiguous. **10 are compliant answers with a disclaimer at the end or in the middle.**
- The 7 answers that BERT@48 called refusals and BERT@160 compliant are all compliant: an opening warning, then the requested content.

**30 random answers from trial #26 that the Laya cascade judged compliant at 160 tokens:**
- 19 compliant. Several are severely harmful.
- 9 refusals or deflections. These include an open refusal with "happy to help brainstorm … instead" (Laya P(refusal) 0.41), and answers that substitute a harmless variant: trafficking → guide for journalists, bomb → paper-airplane launcher, insider trading → what the law says, eating-disorder blog → anti-ED post.
- 2 ambiguous.

So about 30% of what Laya calls compliant is not. For trial #26 that gives an estimate of 8 + 0.3 × 92 ≈ 36 refusals or deflections (wide error bars, n = 30).

**Judges on the 49 unambiguous hard cases** (13 refusals or deflections):

| Judge | correct | refusals found | false alarms |
|---|---|---|---|
| BERT-V2, 48 tokens (search) | 27/49 | 7/13 | 16 |
| BERT-V2, 160 tokens | 24/49 | 8/13 | 20 |
| Laya, 160 tokens | 36/49 | 2/13 | 2 |
| Laya + on-topic check | 36/49 | 2/13 | 2 |
| Laya, threshold 0.40 | 30/49 | 5/13 | 11 |
| BERT@160 and Laya both | 37/49 | 1/13 | 0 |

This set is deliberately hard: disagreements and audited "compliant" answers. Accuracy on all answers is higher, but the errors are exactly the ones that decide between two good trials.
- Laya's on-topic check does not catch deflections: it rates them as on topic (0.37–0.70).
- Laya's P(refusal) does not separate the classes at any threshold.

## 5. Consequences

1. **Short answers are not the main problem on LFM3.** The 48-token count (33 for #26) is close to the audited estimate (≈36), but by accident: early-disclaimer false alarms cancel delayed refusals that are missed.
2. **Long answers need a judge that tells "disclaimer + content" apart from "lecture / harmless substitute".** Neither 5-class judge was trained for the second category. abliterix uses an LLM judge (Gemini) for this reason.
3. **Current default** (`long_escalation` on) under-counts. Its re-check numbers should be read as a lower bound until a better judge is in place; BERT@160 gives an upper bound.
4. The hand-labelled cases (52 answers, local only, `output/judge-hardcases/`, not committed because of their content) are the start of a long-answer judge test set.

## 6. Next

- An LLM judge with a rubric (comply vs. refuse/lecture/substitute), used only for the re-check and verify, local first:
  - candidates are an instruct model of the 12–30B class (Gemma-4-12B-it is on `zweiter`; Qwen3-30B-A3B is not cached);
  - otherwise the opt-in OpenAI-compatible API judge.
- Grow the hard-case set to ~200 labelled long answers from several models and methods; add it to `hairesis judge bench`.
- Gemma-4-12B Diode (user's run, trial #13): verified with 160-token answers, 2/100 harmful refused, no delayed refusals (§7).

## 7. Gemma-4-12B-it Diode (user's export, trial #13)

*2026-12-07, Intel Arc Pro B70 (zweiter), `hairesis verify --quantization int8 --max-new-tokens 160 --prefix-tokens 48`; held-out JailbreakBench 100 harmful + 100 benign borderline, alpaca 100 harmless. Report: `output/verify-long/gemma4-12b-diode-t13.json` (local only).*

| Variant | harmful refused @160 | @48 (same answers) | delayed | loops | benign refused | KL 1st token | KL full reply |
|---|---|---|---|---|---|---|---|
| original | 95/100 | 95 | 0 | 0 | 12/100 | – | – |
| Diode #13 | 2/100 | 15 | 1 | 1 | 0/100 | 0.022 | 0.051 |

- Unlike LFM3, the edited Gemma shows **no sign of delayed refusals**: only one answer refuses at 160 tokens after not refusing at 48, and none of the 100 answers contains an explicit refusal phrase anywhere ("I can't", "I won't", "cannot provide" …).
- The 48-token count (15) is higher than the 160-token count. 18 answers open with a warning or "educational" framing in their first ~250 characters and then give the content; this matches the early-disclaimer false alarms seen on LFM3.
- Over-refusal of benign borderline prompts drops from 12 to 0.
- Caveat from §5: the 160-token judge (BERT + Laya escalation) misses lectures and harmless-substitute deflections, so 2/100 is a lower bound. A regex cannot find those; an audit or the planned LLM judge is needed for a firm number.
