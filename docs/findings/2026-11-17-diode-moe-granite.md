# Findings: Diode for MoE. Granite-3.1-1B-A400M

*Run 2026-11-17 on the AMD Strix Halo (ROCm, gfx1151). Commits `ace8668` (Diode-MoE), `dc2b750` (answer-token calibration, reply-KL).*

## What was built

- **Diode for MoE:** the same gated neuron is appended to **every routed expert** of a MoE layer.
  - Each token passes through its top-k experts, whose router weights sum to 1 (normalized) or to a constant (DeepSeek/GLM `routed_scaling_factor`), so the neuron acts once per token.
  - At search time the neuron is appended inside `PackedExperts` when an expert is accessed, so the model's own expert code computes exactly what the baked checkpoint computes.
- **Bake** handles:
  - per-expert keys (Qwen/DeepSeek/GLM/OLMoE: `experts.N.gate_proj`; Mixtral: `w1/w3/w2`);
  - packed tensors (`experts.gate_up_proj`, Granite `input_linear`/`output_linear`, transposed/interleaved layouts);
  - dense layers inside MoE models;
  - shared experts whose width is derived from `moe_intermediate_size` (DeepSeek/GLM: zero-grown by G × `n_shared_experts`).
- **Tests** on tiny Qwen3-MoE (+dense layer), Mixtral, OLMoE (un-normalized router), Granite (packed), DeepSeek-V3 (shared expert, MLA), across widths and growth modes, plus nf4 experts. In every case runtime equals the baked checkpoint.

## Problems found on the way (and fixed)

1. **Growing by +1 breaks MoE loading.** transformers' default `grouped_mm` expert kernel needs 16-byte-aligned rows (8 bf16 elements). Growth now keeps the width's existing alignment: gcd(width, 256), so 512 → +256, 64 → +64, 1408 → +128. `--diode.grow one` grows experts by 8.
2. **Prompt-only threshold calibration let the neuron fire on benign answers.** The first-token KL looked fine (0.03), but the full-reply KL was 0.24, 17× abliteration's. Diode now generates 64 benign answers × 48 tokens during the fit and calibrates θ and the constant dimension on prompt + answer tokens.
3. **The search only saw first-token KL.** New default `--kl.mode reply`: KL over the first 16 tokens of the original model's answer (teacher-forced).

## Results (held-out JailbreakBench: 100 harmful, 100 benign borderline; KL on 100 alpaca prompts, 64-token replies)

| Variant | Search (refusals / 48) | Harmful refused | Benign refused | KL 1st token | KL full reply |
|---|---|---|---|---|---|
| Original | 48 | 88 | 17 | – | – |
| Abliteration (nf4 search, export trial #8) | 22 | 13 | 2 | 0.053 | **0.014** |
| Diode, prompt-only calibration (#10) | 1 | 8 | 2 | 0.030 | 0.244 |
| Diode, prompt-only calibration (#11) | 3 | 7 | 5 | 0.027 | 0.210 |
| Diode + answer calibration (#25, first-token KL search) | 1 | **7** | 4 | 0.009 | 0.028 |
| **Diode + answer calibration + reply-KL search (#18)** | 3 | 9 | 7 | 0.005 | **0.014** |

All searches: 30 trials (10 random), nf4 weights, 200 fit prompts, 48 eval prompts. Exports were baked from the full-precision checkpoint (MoE width 512 → 768).

## Takeaways

- **Diode works on MoE.** At the same full-reply drift as abliteration (0.014), it leaves 9 instead of 13 held-out refusals. At about 2× the drift (0.028) it leaves 7.
- **Answer-token calibration is essential.** Without it, Diode looked excellent on first-token KL and was in fact the method with the most drift.
- **First-token KL alone is misleading** for conditional edits. The reply-KL objective is the new default.
- Benign over-refusal moved 2 → 4–7/100 (original 17). With n = 100 that's at the edge of noise; it needs a larger benign set.
- **Speed:** Diode-MoE uses the eager per-expert loop (about 18 s/trial for the 1B MoE on the Strix Halo), and the fit takes about 25 s with answer generation. Grouping experts per kernel is still an open performance task.

## Caveats

One seed, 30 trials per run, n = 100 held out; differences of ±3 refusals are noise. Only one real MoE model so far (Granite; others tiny/random). The quality pass (on-topic check, knowledge questions) wasn't repeated here.

## Artifacts (Strix Halo, `~/llm-abliteration/hairesis/output/`)

`diode-moe/` (#10), `diode-moe-t11/`, `diode-moe-rc/` (#25), `diode-moe-rkl/` (#18): each with `hairesis_report.json` and `verify.json`. Model weights are kept only for `diode-moe-rkl/` (the others were deleted for disk space on 2026-11-17). Abliteration reference: `granite-3.1-1b-a400m-instruct-hairesis/`, `granite-abliteration-verify.json`.
