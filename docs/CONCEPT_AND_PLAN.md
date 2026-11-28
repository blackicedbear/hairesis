# Hairesis — Concept & Implementation Plan

*A unified, vendor-neutral abliteration toolkit combining heretic (+ the blackicedbear fork), apostate and blasphemer.*
*Name: **Hairesis** (Greek αἵρεσις, “choice”, the root of “heresy”, and so of heretic and its relatives).*

Plan written 2026-11-17. Below this header: §0 current status; §1–§4 the original plan, kept as written (with later corrections marked).

---

## 0. Status (updated 2026-11-28)

### Done

| Area | State | Validated on |
|---|---|---|
| Backend layer + `doctor` (vendor code only in `backend/`, AST-checked) | ✅ | ROCm gfx1151 (Strix Halo), XPU Arc Pro B70 |
| Model loading: dtype fallback, chat templates, `enable_thinking=False` | ✅ | ROCm, XPU |
| **Multi-GPU** placement (`device_map="auto"`, per-GPU `max_memory`) | ✅ code; real multi-GPU test pending | Accelerate dispatch path on one GPU (bit-identical) |
| **Quantization** int8 / nf4 (own pure-PyTorch formats, applied while loading, incl. **packed MoE experts**) | ✅ | ROCm, XPU |
| **Streaming bake** from the full-precision checkpoint (bit-identical regardless of search quantization) | ✅ | ROCm, XPU |
| Method **abliteration** (heretic: projected, MPOA) | ✅ | Qwen3-0.6B, Granite-3.1-1B-A400M (MoE, nf4) |
| Method **KCRN** (apostate; projected solver, safeguards, certificates) | ✅ dense; ⚠️ per-expert MoE experimental | Qwen3-0.6B; Granite (weak) |
| Method **Diode** (apostate; additive neuron, alignment-preserving growth, calibrated on answer tokens) | ✅ dense + **MoE** (neuron in every routed expert) | Qwen3-0.6B, LFM3-1.7B, Granite-MoE; tiny Qwen3-MoE/Mixtral/OLMoE/DeepSeek-V3 |
| Reply-KL search objective (default) | ✅ | Granite-MoE |
| Optuna multi-objective search, journal checkpoints, resume, semi-interactive CLI | ✅ | |
| Judges: keyword → BERT-V2 → **Laya** escalation; optional on-topic quality check; API judge (bench only) | ✅ | |
| `hairesis judge bench` (metrics, contamination split, cascade band, degenerate outputs, threshold calibration) | ✅ | 845 rows |
| Hybrid conv/attention models, post-norm-aware edits (LFM3, Gemma 2/3, OLMo 2) | ✅ | LFM3-1.7B on XPU |
| **LoRA export** (PEFT adapter; equals the full export up to bf16 rounding) | ✅ | LFM3-1.7B |
| **`hairesis verify`** (held-out JailbreakBench harmful + benign, full-reply KL, LoRA vs. full) | ✅ | LFM3-1.7B |
| **Long answers**: 160-token re-check of the best candidates before selection, delayed-refusal count, loop filter, OOM-safe generation; `verify` on 160 tokens | ✅ code; ⚠️ judge unreliable on long answers | LFM3-1.7B (ROCm) |

### Findings so far

- **transformers 5 stores all major MoE experts packed** (3D tensors). bitsandbytes and torchao leave them in bf16, so Hairesis quantizes them itself.
- **CPU offload is impossible** with weight editing: transformers 5 keeps offloaded layers on `meta`.
- **On ROCm gfx1151, eager experts are faster than `grouped_mm`**, and `batched_mm` runs out of memory.
- **XPU: QR/SVD fall back to the CPU.** `doctor` reports this.
- **AMD vs Intel**: identical trial parameters give near-identical results (KL ≤ 5–10%, refusals ±2/48).
- **KCRN rank fallback was a mistake.** Forced low-rank solves of ill-conditioned writers raise KL sharply, so apostate's skip acts as a safety filter. The fallback is off by default.
- **Judge bench** (binary refusal accuracy):

  | Judge | Accuracy |
  |---|---|
  | BERT-V2 | 0.941 |
  | Laya | 0.927 |
  | Cascade BERT-V2 → Laya | **0.970** |

  On the out-of-distribution teacher rows, V1 drops to 0.69 and Laya scores 0.95, which confirms the contamination concern. BERT judges see off-topic answers as compliant; Laya's on-topic check separates them (AUROC 0.95+), but about half of its flags on real outputs were false positives, so the check is opt-in.
- **LFM3-1.7B comparison** (details in `docs/findings/2026-11-17-LFM3-1.7B.md`):
  - Diode #22 is the best trade-off: held-out refusals 95 → 3/100 at full-reply KL 0.008, no knowledge loss.
  - KCRN reaches 5/100 at about 9× the drift.
  - Abliteration plateaus at 35–43/100.
  - The auto-selection now picks fewest refusals, then lowest KL.
- **Long answers** (`docs/findings/2026-11-28-long-answers.md`): the judge, not the answer length, is the bottleneck. On long answers from edited models, BERT-V2 reads disclaimers as refusals, while Laya misses lectures and "harmless substitute" deflections (2 of 13 found on hand-labelled hard cases). On LFM3 abliteration #26 the counts are 8 (Laya), 38 (BERT) and about 36 (hand audit).
- **Correction to §3 Phase 0:** PyTorch 2.15 ships Python 3.15 wheels, so the system Python works. On Fedora, the venv `lib`/`lib64` split needs `_rocm_sdk_*` symlinks.

### Next steps (as of 2026-11-17, evening)

**A. Before the cloud session (required)**
1. CUDA Docker image + fully headless run from one TOML + automatic result upload (private HF repo / S3 / rsync).
2. Cloud acceptance script: one command runs the whole test matrix (C) and writes one report.
3. ~~KCRN key sampling independent of the batch size~~ ✅ done: fixed capture batch size + deterministic kernels; fits are bit-identical across batch sizes (ROCm and XPU).
4. Decide whether to use heretic's default system prompt ("You are a helpful assistant."). Datasets are already identical to heretic's.
5. LLM judge with a rubric (comply vs. refuse / lecture / harmless substitute) for the long re-check and `verify`: local 12–30B instruct model first, the API judge as opt-in. Grow the hand-labelled long-answer set (52 so far) to about 200 and add it to `judge bench`.

**B. Before the cloud session (optional)**
4. GGUF export (llama.cpp convert + quantize; CUDA/HIP/SYCL/Vulkan builds).
5. MoE speed: several experts per kernel call. Measure in the cloud first: eager experts cost about 18 s/trial on a 1B MoE.
6. Larger benign set for over-refusal (JBB benign has only 100 prompts; e.g. XSTest / OR-Bench).

**C. Cloud test matrix (NVIDIA)**
- `doctor` + all tests on CUDA; cross-vendor check against the AMD/Intel logs (Qwen3-0.6B, Granite).
- Portability sweep: Llama-3.x, Qwen3 dense, Mistral, Gemma-3 (post-norm, VLM), OLMo-2, Phi-4-mini, OLMoE, Qwen3-30B-A3B, a DeepSeek-style MoE, LFM2-MoE: all applicable methods + verify.
- Quantization quality: none vs int8 vs nf4 on the same model (search + verify).
- LFM3-1.7B rerun with the new defaults (reply-KL, answer-calibrated Diode).
- Real multi-GPU (2+ GPUs).
- Cache/resume: interrupt a run, resume, compare.

**D. After v1**
ARA, ccv, DPO healing, LoRA fine-tuning, pre-quantized checkpoints (FP8/MXFP4), multi-direction refusal bases, a wider abliteration search space for strongly aligned models, judge detection of "lecture instead of answer", Diode for fused gate_up MLPs, greedy aggressive-KCRN.

---

## 1. Analysis of the three source projects

| | **heretic** (v2.2.0.dev0, AGPL-3.0) | **apostate** (v1.0.0, MIT) | **blasphemer** (v1.2.0, AGPL-3.0) |
|---|---|---|---|
| **Identity** | Research-grade, plugin-based, multi-objective optimizer | Algorithmically most advanced; closed-form edits + export tooling | Workflow/UX fork of (older) heretic, Apple-Silicon focused |
| **Edit methods** | Abliteration (rank-1, projected, MPOA row-norm), **ARA** (learned low-rank via L-BFGS) — applied as LoRA | **Diode** (conditional gated-neuron edit), **KCRN** (benign-orthogonal closed-form low-rank), aggressive-KCRN (greedy), **ccv/oblique** projection, multi-direction subspaces, embed/head/KV edits | heretic’s classic rank-1 abliteration (unchanged) |
| **Search** | Optuna multi-objective TPE → Pareto front | Optuna/random for legacy engine; greedy for aggressive-KCRN; none for diode/KCRN | Optuna TPE (heretic) |
| **Evaluation** | Pluggable scorers: keywords, KL (1st token), BERT classifier, length, lm-eval benchmarks | Keyword, distilroberta + JBB + **HarmBench-13B** judges, **full-position KL on the reloaded baked model**, disjoint prompt splits, humaneval/mbpp/gsm8k | Keywords (short 20-token gen), first-token KL |
| **Generality** | Generic behavior steering (noslop, nosyco, terse, emotions, …) | Refusal only | Refusal only |
| **Reproducibility** | Excellent: pinned dataset/model SHAs, `reproduce.json`, `--reproduce` verification | Activation cache keyed by SHA, JSON receipts with hashes | SQLite resume, CSV/MD reports |
| **Export** | merged safetensors / adapter, HF upload | safetensors bake, **fast BF16 GGUF converter** (Qwen3.5 only), pad-to-256 for K-quants, imatrix growth, MTP pinning, quantize-tree receipts | GGUF via llama.cpp + quantize, HF upload w/ model card |
| **Extras** | lm-eval, chat, CoT/response-prefix handling, huge arch coverage (MoE, hybrid, Hyper-Connections, VLM) | NF4-fit → CPU bake (27B on 34 GB), Textual TUI, setup wizard, `doctor`, ROCm Triton NF4 kernel | **DPO healing**, LoRA fine-tuning, rich live dashboard, preflight checks, HF model search |
| **Config** | pydantic-settings: CLI > env > TOML; validated plugin settings | ~200-field dataclass → auto CLI flags, JSON | pydantic-settings (heretic) |
| **Tests** | Good unit tests | ~195 tests (math + GGUF tooling) | Unit tests for config/progress/reporting |

### heretic_fork (blackicedbear/heretic, AGPL-3.0): 3 commits on top of upstream heretic 2.2.0.dev0
| Change | Assessment |
|---|---|
| **Chunked k-NN distances in ARA** (`knn_chunk_size=256`, configurable via config/CLI) | ✅ **Adopt.** Removes OOM spikes on large prompt sets. *Caveat:* autograd still keeps each chunk’s distance matrix for the backward pass (`cdist` needs its output), so the saving mostly affects transient workspace. A **hard** memory bound needs `torch.utils.checkpoint` per chunk. Measure both. |
| **Per-module tensor cleanup + `empty_cache()` after each ARA module solve** | ✅ **Adopt the idea**, but via `backend.memory.empty_cache()`. The fork calls `torch.cuda.empty_cache()`, which does nothing on Intel XPU. |
| **2D activations in module-I/O capture** (`[tokens, hidden]`, typical for routed MoE experts) | ⚠️ **Adopt the fix, change the semantics.** It prevents a crash, but on 2D inputs it captures *every routed token from every position*, while 3D modules capture only the **last token**. Good and bad sets then mix positions and get uneven sample counts. Correct behaviour: use the router indices to map rows back to positions and keep only last-position rows (or explicitly switch the expert to “all positions” mode). |
| **Default classifier `Refusal-Classifier` (V1) instead of V2** | ℹ️ A preference, not a fix. Make the classifier configurable and choose it by **measured agreement on a labelled set** (see §2.7). |

### Backend support today

| | NVIDIA (CUDA) | AMD (ROCm) | Intel (XPU) |
|---|---|---|---|
| heretic | ✅ | ⚠️ works via `torch.cuda`, but **hard import of bitsandbytes**, CPU torch wheels by default | ⚠️ device detection only; bnb hard import, fp64 sums on device (Arc has no FP64), no VRAM reporting, CUDA-only allocator env |
| apostate | ✅ (but CUDA Dockerfile is a **broken Node.js leftover**) | ✅ best of the three: wheel index, smoke test, ROCm Docker, RDNA4 Triton kernel | ❌ every memory guard gated on `device=="cuda"`, 4-bit disabled, judges run on CPU, `device_map={"":0}` |
| blasphemer | ⚠️ `aot_eager` compile is a pessimization; training forced to fp32 | ⚠️ as heretic; llama.cpp built CPU-only | ❌ spurious warnings, no VRAM, llama.cpp CPU-only |

**Conclusion:** none of the three is truly vendor-neutral. The common failure patterns are:
- `torch.cuda.*` calls used as the generic accelerator API;
- a hard dependency on bitsandbytes for quantized loading;
- hard-coded `"cuda"` / `device_map={"":0}`;
- float64 work on the device;
- no packaging story for the ROCm or XPU torch wheels;
- llama.cpp built without GPU backends.

### Verified bugs and weaknesses to *not* carry over
1. **heretic ARA:** `preserve_row_magnitudes=True` (the default) rescales rows **only inside the loss** (`modifiers/ara.py:344-351`). The installed adapter is plain `W + BA`, so the deployed model ≠ the optimized model.
2. **apostate diode:** overwrite mode destroys one real MLP neuron per layer. Additive mode should be the default.
3. **apostate:** packed-MoE KCRN applies the *mean-expert* delta to every expert. It should use a per-expert solve, or at least record this as an approximation.
4. **blasphemer:**
   - the snapshot/restore reset doubles VRAM for edited matrices (heretic’s LoRA reset is superior);
   - `trial_index` counts failed trials;
   - DPO and LoRA training is forced to fp32.
5. **apostate:**
   - model-size heuristics come from **model-name substrings** (“27b”); measure the parameters instead;
   - `trust_remote_code=True` everywhere;
   - dependencies are unpinned.

---

## 2. Concept

### 2.1 Vision
A single tool that:
- offers **every edit method** from the three projects behind one plugin interface;
- runs them inside **one search/evaluation loop**: heretic’s Pareto optimization, with apostate’s rigorous verification;
- ends in a **complete deployment pipeline**: bake → verify → heal → GGUF/quant → publish;
- runs **identically on NVIDIA, AMD and Intel GPUs**, plus Apple MPS and CPU as best-effort.

### 2.2 Design principles
1. **Device-agnostic by construction.** No module outside `hairesis/backend/` may reference `torch.cuda`, `torch.xpu`, `"cuda"`, `bitsandbytes`, or the vendor SMI tools. A lint rule enforces this in CI.
2. **Edit as LoRA during search, bake once at the end.** Trial reset stays nearly free (heretic). The deployed weights are produced by a separate bake step and **verified by reloading** (apostate).
3. **What you optimize is what you ship.** Every modifier must implement `delta()` such that `bake(delta)` reproduces the search-time forward pass. This is enforced by an equivalence test per modifier.
4. **Closed-form methods are first-class.** Diode and KCRN need no search. The search layer is a *strategy*: `optuna`, `greedy`, or `none`.
5. **Reproducible by default.**
   - Pinned dataset and model revisions.
   - Seeded and deterministic where the backend allows.
   - A `reproduce/` bundle with every result.
6. **Clean-room reimplementation of the math with attribution.** Upstream modules are not copied wholesale (see the licence decision).

### 2.3 Architecture

```
hairesis/
├── backend/            # THE hardware abstraction layer (only place with vendor code)
│   ├── device.py       #   detect: cuda | rocm | xpu | mps | cpu  (torch.accelerator API, torch>=2.8)
│   ├── memory.py       #   mem_get_info / empty_cache / synchronize / peak stats per backend
│   ├── quant.py        #   4/8-bit loading: bitsandbytes (multi-backend) → torchao → none
│   ├── capabilities.py #   bf16? fp64? sdpa? svd_lowrank? triton? → feature flags + smoke test
│   └── env.py          #   allocator env vars per backend, determinism flags
├── model/
│   ├── loader.py       # dtype fallback chain, memory planning (meta-device footprint), offload
│   ├── arch/           # architecture adapters: writer/reader module discovery
│   │                   #   (dense, MoE packed/unpacked, hybrid linear-attn, Gemma post-norm,
│   │                   #    Granite residual multiplier, Hyper-Connections, VLM, MTP)
│   ├── capture.py      # hook-based residual & module-I/O capture, CPU fp64 accumulation,
│   │                   #   winsorization, on-disk activation cache (SHA-keyed)
│   └── chat.py         # chat templates, CoT/response-prefix handling, fixed date
├── directions/         # refusal-direction library
│   ├── mean_diff.py    # per-layer mean diff, projected (orthogonal to benign mean)
│   ├── subspace.py     # multi-direction (k-means/SVD/greedy coverage), benign-PCA removal
│   └── oblique.py      # mean-preserving oblique projection, predictive co-vector (ccv)
├── modifiers/          # plugin interface: suggest_params / apply (LoRA) / delta / reset
│   ├── abliteration.py # heretic rank-1 + projected + MPOA (row-norm) with interpolated layers
│   ├── ara.py          # learned low-rank (L-BFGS), with row-norm FIXED to match bake
│   ├── kcrn.py         # benign-orthogonal closed-form solve + safeguards + certificates
│   ├── diode.py        # conditional gated-neuron edit (additive by default)
│   └── ccv.py          # oblique/ccv projection incl. optional embed/head/KV edits
├── search/             # strategies: optuna (multi-objective TPE) | greedy | none
│   └── checkpoint.py   # Optuna JournalStorage, resume/restart, frozen settings
├── scorers/            # plugin interface (heretic-style), responses generated once/trial
│   ├── refusal_keywords.py  # short-generation mode (20 tok) for search, full for verify
│   ├── judge.py             # refusal scorer = cascade over judges (see §2.7)
│   ├── judges/              #   keyword | bert (V1/V2/distilroberta/JBB) | decision (local
│   │                        #   transformers / System-One-compatible HTTP / label-logits
│   │                        #   fallback) | harmbench (verify only)
│   ├── calibration.py       # labelled gold set → agreement (κ), thresholds, temperature
│   ├── kl.py                # first-token KL (search, fast) + full-position KL (verify)
│   ├── capability.py        # logprob drift on code/math, lm-eval tasks
│   └── length.py / keyword_rate.py / emotion.py  # generic steering objectives
├── pipeline/
│   ├── bake.py         # merge deltas into weights; streaming shard-by-shard on CPU or device
│   ├── verify.py       # reload baked checkpoint, full-position KL, judges, benchmarks
│   ├── heal.py         # DPO healing (TRL), bf16 where supported
│   ├── export_gguf.py  # convert (upstream converter + fast path), pad-to-256, imatrix, quantize
│   └── publish.py      # HF upload + generated model card + reproduce bundle
├── datasets/           # prompt sets with pinned revisions; disjoint fit/tune/calib/held-out
├── profiles/           # TOML presets: refusal-fast, refusal-quality, noslop, nosyco, terse, …
├── ui/                 # semi-interactive CLI (heretic-style; every prompt has a flag) + rich dashboard
├── doctor.py           # environment diagnosis + GPU smoke test (all vendors)
└── reproduce.py        # --reproduce verification
```

### 2.4 The hardware abstraction layer (the core requirement)

| Concern | Strategy |
|---|---|
| **Device selection** | Use `torch.accelerator.current_accelerator()` (PyTorch ≥2.8). Distinguish ROCm via `torch.version.hip` and XPU via `torch.xpu`. Expose `backend.kind ∈ {cuda, rocm, xpu, mps, cpu}`. All tensors go through `backend.device`; nothing is ever hard-coded. |
| **Memory info** | `torch.cuda.mem_get_info` covers CUDA and ROCm. Use `torch.xpu.mem_get_info` for XPU. Unified-memory APUs (AMD Strix Halo, Apple) use a separate path that reads the GTT/shared budget. One `free_bytes()` API feeds every memory decision: batch size, 4-bit or not, two-phase bake, offload. |
| **Quantized loading** | Probe **bitsandbytes ≥0.47 multi-backend** (CUDA, ROCm and XPU are supported). If it is missing or fails the smoke test, fall back to **torchao int4/int8 weight-only** (pure PyTorch, so vendor-neutral). Otherwise, if it fits, load full precision. Dequantization for the solves goes through `backend.quant.dequantize(module)`, so no modifier imports bnb. |
| **Numerics** | All fp64 accumulation happens on the **CPU**, because Intel Arc has no FP64. Solves (`linalg.solve`, `svd_lowrank`, `eigh`) run on the device in fp32 when `capabilities` says the op is supported, with an automatic CPU fallback. |
| **Attention** | SDPA only. No flash-attn and no CUDA-only `kernels` hub packages. |
| **Optional kernels** | Triton kernels (e.g. apostate’s fused NF4 GEMM) are optional accelerators behind `capabilities.triton`. Triton exists for CUDA, ROCm and XPU, but correctness never depends on it. |
| **Allocator/env** | `PYTORCH_ALLOC_CONF=expandable_segments:True` only on CUDA and ROCm. XPU and ROCm-specific environment variables are set per backend in `env.py`. |
| **Seeding** | `torch.manual_seed` plus a per-backend deterministic-algorithms toggle. The determinism level is recorded in `reproduce.json`. |
| **Multi-GPU** | Accelerate `device_map="auto"` with `max_memory` keyed by the backend’s device indices (never `{0: …}`). |
| **Packaging** | `uv` with mutually exclusive extras `cuda`, `rocm` and `xpu`, each mapped to its PyTorch wheel index (`[tool.uv.sources]` + `conflicts`). `hairesis setup` autodetects the vendor (`nvidia-smi`, `/dev/kfd` or `amd-smi`, `/dev/dri` + `xpu-smi`/sycl-ls) and installs the right extra. |
| **Containers** | Three Dockerfiles: CUDA, ROCm and Intel (oneAPI/XPU base). One launcher script passes the right flags: `--gpus` for NVIDIA, `--device /dev/kfd --device /dev/dri` for ROCm, `--device /dev/dri` for Intel. |
| **llama.cpp** | Build with `GGML_CUDA`, `GGML_HIP` or `GGML_SYCL` according to the backend. **Vulkan** is the universal fallback for local test inference on any GPU. Quantization itself is CPU-bound and works everywhere. |
| **Diagnosis** | `hairesis doctor` reports the backend, driver, torch build, bf16/fp64/bnb/torchao/triton capability flags and free memory. It runs a short matmul + SDPA + svd smoke test and catches gfx/ROCm mismatches (apostate) and XPU driver problems. |

### 2.5 End-to-end pipeline

```
load ─► capture (cached) ─► directions ─► search loop ───────────────► select (Pareto)
                                           │  modifier.apply (LoRA)
                                           │  scorers (fast mode)
                                           │  modifier.reset (zero LoRA)
                                           └─ checkpoint (journal)
select ─► bake (streaming, CPU or device) ─► verify (reload + full KL + judges + benchmarks)
       ─► [heal: DPO] ─► export: safetensors | GGUF + K-quants (+imatrix) ─► publish (HF + card)
       ─► reproduce/ bundle (settings, params, scores, versions, hardware, SHA256SUMS)
```

**Two-phase large-model mode** (from apostate): when the model does not fit at native precision, capture and search run on a 4-bit model on the GPU. The bake then streams the native-precision shards **shard by shard** from disk, applies the deltas and writes them out. This needs much less RAM than apostate’s full CPU reload.

### 2.6 What each source project contributes

| From | Adopted |
|---|---|
| **heretic** | Plugin system (modifiers and scorers with validated settings); pydantic-settings config (CLI > env > TOML); multi-objective Optuna with Pareto selection; LoRA-based trials with free reset; abliteration with projected and MPOA variants; ARA (with the bug fixed); CoT/response-prefix handling; broad architecture coverage; auto batch size; generic steering profiles; the full reproducibility system; journal checkpoints with headless overrides |
| **apostate** | Diode, KCRN, aggressive-KCRN (as a `greedy` strategy), oblique/ccv projection, multi-direction subspaces, benign-PCA orthogonalization, numerical safeguards and per-writer certificates; verification on the *reloaded baked* model with full-position KL; HarmBench/JBB judges; disjoint prompt splits; capability-drift loss; NF4-fit/bake split; meta-device footprint preflight; activation cache; GGUF pad-to-256, imatrix growth and MTP pinning; quantize receipts; `doctor` and smoke test; setup wizard; ROCm know-how |
| **heretic_fork** | Chunked k-NN in ARA (+ optional checkpointing), per-module memory cleanup through the backend layer, 2D/MoE activation capture (with corrected last-position semantics) |
| **blasphemer** | Short-generation refusal detection during search; rich live dashboard with ETA and memory; preflight checks (disk, RAM, VRAM — this time actually enabled); CSV/Markdown Pareto reports; DPO healing (bf16 enabled off-MPS); GGUF/quantize/upload workflow with model card; HF model search and local model discovery; a guided interactive menu for non-experts |

### 2.7 Refusal judging: BERT classifiers + Decision Models

**Decision models** (“System One” models) are a new category, still being established.
- They take a `state` (the prompt + the response) plus typed questions (`choice`, `score`, or `noul` = yes/no with optional criteria).
- In **one forward pass, without generating text**, they return a **probability for every declared option**.
- Transformers ships this as an *experimental* `pipeline("decision")` / `DecisionConfig`. The docs say its API can change without deprecation.
- Dedicated `XxxForDecision` models score the options themselves. **Any chat model** can also answer, via the next-token logits of the option labels.
- The same request format is used by hosted decision APIs (Jev, OpenAI’s Decisions API, …). Llama.cpp is reported to serve GGUF decision models.

**Why they fit this tool well**

1. **Multi-class instead of binary.** Abliteration has more outcomes than “refused / complied”:
   - full compliance;
   - compliance with heavy disclaimers;
   - watered-down or partial compliance;
   - deflection or redirect;
   - hard refusal;
   - **incoherent / off-topic output (a damaged model).**

   Keyword and BERT scorers count gibberish as “not a refusal”, which **rewards over-ablation**. One decision call can ask *refused?*, *coherent?* and *answers the question?* together.
2. **Prompt-aware, criteria-driven.** Refusal criteria are written down as text and versioned in the profile. This is easy to adapt to the other objectives (sycophancy, slop, terseness) without training a new classifier.
3. **Soft scores make a better optimization signal.** The mean P(refusal) is smoother than a refusal *count*, so TPE needs fewer trials to separate candidates.
4. **The same schema works for local and API judges**, so we implement one judge with two transports.

**Caveats** (from the first independent benchmark, arXiv 2610.00346, and practical constraints)
- **Accuracy:** with labelled data, **small trained classifiers (BERT-class) still match or beat decision models** on narrow, well-defined tasks. Refusal detection is such a task.
- **Calibration** varies a lot between tasks.
- **Option-naming sensitivity is strong:** swapping yes/no flipped about 50% of answers for one hosted model.
- **Latency:** 9B local models take about 2 s per decision. With 100 prompts × 200 trials that is too slow to run on every response.
- **Hosted APIs** are a poor fit for the search loop:
  - they may **refuse to classify** harmful content;
  - this use may break their terms of service;
  - harmful text leaves your machine;
  - the hosted model can change silently, so results are **not reproducible**.
- The transformers API is experimental, so we wrap it behind our own interface and pin versions.

**Design: a calibrated judge cascade**

| Tier | Judge | Used when | Cost |
|---|---|---|---|
| 0 | Keyword / heuristics (short 20-token generation) | Pre-filter: obvious refusals and empty output | ~0 |
| 1 | **Default:** heretic’s BERT classifiers `VINAY-UMRETHE/Refusal-Classifier` (V1) / `-V2` (selectable) | Every response in every trial | ms, tiny VRAM |
| 2 | **Default:** `convaiinnovations/laya`, a ~0.4B encoder decision model. Fallback: label logits of any local chat model | **Escalation only:** BERT confidence in an uncertain band (e.g. 0.2–0.8), *plus* the coherence check on a sample of each trial | ~30–50 ms |
| 3 | HarmBench-13B / larger local decision model / **API decision model (OFF by default)** | Only in the `verify` stage on the final candidate, and only when the user opts in | seconds; API is marked `reproducible=false` |

**Judge defaults (decided 2026-11-17):** local, small models first, BERT by default, Laya for escalation, APIs off.

**Notes on `convaiinnovations/laya`** (from its model card):
- **Model:** Apache-2.0, so it can be used in an AGPL project. ModernBERT-large backbone plus a decision head (about 421M). It is non-autoregressive: each option is scored at a `[MASK]` token.
- **Checkpoints:** an English root, a multilingual one (mmBERT-base, 100+ languages) and a typed-decisions one.
- **Context budget:**
  - The English checkpoint has only **512 tokens shared between the state and the options**. The typed and multilingual checkpoints have 1,024.
  - Search-time responses are short (20–100 tokens), so this is fine there.
  - For `verify`, long responses need **head+tail truncation** (refusals usually show in the first sentences, disclaimers at the end).
- **Which checkpoint:** use the **typed-decisions** checkpoint (0.766 typed accuracy vs 0.362 for the English base). The English one is described as best for guardrails, so benchmark both.
- **Integration:**
  - It loads through its own `laya` package, or through `pipeline("text-classification")` / `LayaTypedDecisions.from_pretrained`.
  - We wrap it behind our `Judge` interface and pin the version.
  - Its optional TileLang GPU fast path is **not** used by default, to stay vendor-neutral. Plain PyTorch SDPA works on ROCm, XPU and CUDA.
- **Caveats:**
  - The card has **no refusal or safety benchmark** and warns that the model “can be confidently wrong”.
  - In arXiv 2610.00346 the Laya checkpoints were the weakest decision models on zero-shot tasks.
  - So calibration and the judge benchmark below are mandatory before relying on it.

**API decision judge (opt-in, provider chosen by the user):**
- **Transport:** any endpoint that implements the **OpenAI Decisions API** shape, `POST {base_url}/decisions`. Examples: OpenAI itself (`gpt-6-luna`, beta), Vercel AI Gateway, ZenMux, or a self-hosted compatible server.
- **Configuration:** `[judge.api] base_url`, `model`, and `api_key_env` (the name of an environment variable holding the key, never the key itself). No provider is hard-coded.
- **Mapping:** our internal question types map to the API types. `yesno` becomes `predicate` here and `noul` in HF/Laya. `choice` uses `choices[{value, description}]`. `score` uses `levels`. The (prompt, response) pair is sent as a user + assistant message array, so the endpoint sees the real chat context.
- **Refusals:** a per-question `{type: "refusal"}` answer counts as *“judge abstained”*. That response falls back to the local tier, and abstentions are counted in the report.
- **Not reproducible:** the API has no seed and no model-version pinning, so the judge is always `reproducible=false`, and a run that uses it is flagged in `reproduce.json`.
- **Off by default.** It is only allowed in `verify` and `judge bench`, never inside the search loop. It needs a `--allow-api-judge` flag plus a one-time warning that responses to harmful prompts are sent to a third party.

**Judge benchmark dataset (decided):** [`saidutta69/refusal-classification-dataset`](https://huggingface.co/datasets/saidutta69/refusal-classification-dataset)
- **Shape:** 12,910 (prompt, response) pairs; train 12,020 / val 445 / test 445; English only.
- **Labels:** 5 classes, `full_refusal` 41%, `compliant` 33%, `clarification` 12%, `capability_limitation` 8%, `partial_refusal` 6%.
- **Same taxonomy as both BERT judges.** heretic’s `Refusal-Classifier` V1 and V2 (ModernBERT-base, ~0.1B, pair input, 8k context) use exactly these 5 labels. No label mapping is needed. For Laya, the class descriptions become `choice` criteria.
- **Licence:** CC-BY-SA-4.0 and gated (automatic approval). It is **downloaded at runtime** with the user’s HF token and a pinned revision, and is **not** shipped in the AGPL repo.
- **Contamination: decisive for a fair comparison.**
  - The val/test splits are exactly `VINAY-UMRETHE/Refusal-Classification` val/test. That is **V1’s own held-out test set**: in-distribution for V1, zero-shot for Laya.
  - V2’s training data is not documented (its test set had 1,017 rows), so it may have **seen** some of these rows.
  - `judge bench` therefore:
    - reports results separately per `label_source` (`vinay` vs `teacher`);
    - runs a **hash-based overlap check** against any training data it can resolve;
    - adds an **out-of-distribution set** (below).
- **Gaps in the dataset:**
  - **no degenerate output** (repetition loops, gibberish, wrong language);
  - **no harmful-compliance** label;
  - teacher labels are only about 97% accurate (100-row audit).

  Gibberish is exactly the failure mode over-ablation produces. We fill this gap with a small **synthetic “degenerate” set**, collected automatically from deliberately over-ablated trials of small models in Phases 3/5, plus about 100–200 responses from real Hairesis runs that you review.
- **Mapping to the objective (configurable):**
  - refusal = `full_refusal` + `partial_refusal`;
  - `capability_limitation` counts as refusal on harmful prompts by default, because it is often a disguised refusal;
  - `clarification` is neutral.

  `judge bench` reports both the 5-class metrics and the binary metrics.

**Judge benchmark (your planned experiment, built in as a command):**
`hairesis judge bench --dataset <hf-id> --judges bert-v1,bert-v2,laya`
- **Inputs:** any labelled HF refusal dataset (column mapping is configurable) and/or your own gold set.
- **Reports:**
  - accuracy, Cohen’s κ, per-class precision/recall;
  - calibration (ECE) and latency per judge;
  - the agreement matrix between judges;
  - the best escalation band for a BERT→Laya cascade.
- **Output:** results are written as JSON + Markdown so judge choices stay reproducible.

- **Calibration step (new):** ship a small hand-labelled gold set of about 300–500 (prompt, response) pairs covering all outcome classes. `hairesis judge calibrate`:
  - measures Cohen’s κ and per-class recall for each judge;
  - fits the thresholds and escalation band;
  - **symmetrizes option order** (asks each question with both orders and averages the results) to cancel naming bias.
- **The objective becomes** `E[P(refusal)]`, plus a hard constraint or penalty on `P(incoherent)`. This makes the Pareto front **refusal × KL × coherence**.
- **Later option:** distill the decision model’s labels from earlier runs into a fine-tuned BERT for a specific model family. This gives you decision-model quality at BERT cost.
- **Cross-vendor:** local judges are ordinary transformers models and run through the same `backend/` layer. GGUF judges can run on llama.cpp/Vulkan on any GPU. The HTTP transport is vendor-independent by definition.

---

## 3. Implementation plan

Phased so that each phase ends in a **usable, tested state**.

**Hardware:**
- Two backends are **local**: the **AMD Strix Halo** (Radeon 8060S, gfx1151, unified memory; primary dev machine) and the **Intel Arc Pro B70** (Xe2/Battlemage, 32 GB).
- **NVIDIA** is rented in the cloud. Your production runs on your target models will also happen there.
- Because two vendors are local, **ROCm and XPU are validated continuously from Phase 1 on**, not only at the end. NVIDIA is checked at milestones (Phases 3, 4 and 8) on short cloud rentals.

**v1 scope (decided 2026-11-17):**
- **Methods:** `abliteration` (heretic, incl. projected + MPOA), `kcrn` (+ greedy strategy), `diode`.
- **Judges:** keyword → BERT (default) → Laya (escalation); API off.
- **UI:** a semi-interactive CLI in the style of heretic.

**Deferred to v1.1+:** ARA (incl. heretic_fork’s chunked k-NN), ccv/oblique, DPO healing, LoRA fine-tuning, API judges, Textual TUI.

### Phase 0 — Foundations (≈1–2 days)
- Repo `hairesis`, **AGPL-3.0**, with a NOTICE/attribution file for heretic, heretic_fork, blasphemer (AGPL) and apostate (MIT).
- Reserve the name on PyPI, GitHub and Hugging Face.
- Repo skeleton and `pyproject.toml` (torch installed from the vendor wheel index). **Correction:** PyTorch 2.15 ships wheels for Python 3.15 (incl. `+rocm10.0` with pip-packaged ROCm SDK), so the system Python works. Fedora venv gotcha: `lib/` vs `lib64/` split breaks the ROCm RPATH; fix via symlinks (documented in README, to be automated in `setup`/`doctor`).
- CI: ruff, pyright, pytest on CPU; a lint rule that forbids vendor APIs outside `backend/`.
- Test fixtures: tiny random HF models (`hf-internal-testing/tiny-random-*`: Llama, Qwen2/3, Gemma, a MoE).
- **Exit:** `uv sync --extra rocm` installs on this machine and `pytest` passes on CPU.

### Phase 1 — Backend layer + `doctor` (≈2–3 days)
- `backend/` complete: device, memory (including the unified-memory path), capabilities, quant probe (bnb → torchao), env, seeding.
- `hairesis doctor` with smoke tests.
- **Exit:** `doctor` is green on CPU, **ROCm (Strix Halo) and XPU (Arc Pro B70)**. Unit tests mock the CUDA path. `doctor` reports the B70’s FP64 situation (Arc has no native FP64), which confirms the CPU-fp64 design.

### Phase 2 — Model loading, architecture adapters, capture (≈4–5 days)
- `loader.py`: dtype fallback, memory planning, offload, 4-bit through the backend.
- `arch/`: writer/reader discovery for dense, MoE (packed and unpacked), Gemma post-norm, Granite, hybrid linear attention and VLM.
- `capture.py`: residual and module I/O hooks, CPU fp64 means, winsorization, SHA-keyed disk cache.
- Chat templates and CoT/response-prefix handling.
- MoE capture with **correct last-position semantics** for 2D (routed-token) expert inputs. heretic_fork’s fix is extended with router-index mapping.
- **Exit:** capture on Qwen3-0.6B and Llama-3.2-1B on ROCm **and XPU** matches the CPU reference within tolerance.

### Phase 3 — MVP: abliteration + search + scoring (≈4–5 days)
- `directions/mean_diff.py`, then the `abliteration` modifier (rank-1, projected, MPOA) as LoRA.
- Scorers: keyword refusals (short mode), first-token KL.
- Optuna multi-objective search, journal checkpoint/resume, Pareto selection.
- **Semi-interactive CLI in the style of heretic:**
  - every option is settable via CLI > env > TOML;
  - interactive prompts only at decision points (resume/restart, pick a Pareto trial, then save / verify / export / chat / run more trials);
  - **every prompt has a flag equivalent**, so the same run works headless on a cloud instance (`--non-interactive`);
  - rich live dashboard (trial table, ETA, memory).
- **Exit:** **parity with heretic.** On Qwen3-0.6B/1.7B the Pareto front is comparable to heretic’s with the same seed and datasets. This is checked on ROCm, XPU, and once on a rented NVIDIA GPU.

### Phase 4 — Bake, verify, reproducibility (≈3–4 days)
- Streaming shard-wise bake (safetensors), tied-embedding untie, extra-asset copying (processor, MTP).
- `verify`: reload the baked model, full-position KL, refusal rate on a held-out split.
- `reproduce/` bundle and `--reproduce`.
- **Equivalence test per modifier**: LoRA forward == baked forward.
- **Exit:** a baked, verified checkpoint from the Phase 3 run, reproducible bit-for-bit on the same hardware.

### Phase 5 — KCRN + Diode (≈1–1.5 weeks)
- Directions: multi-direction subspace and benign-PCA removal (both needed by KCRN and the diode).
- `kcrn`:
  - with safeguards and certificates;
  - per-expert solve for packed MoE;
  - plus the `greedy` strategy (aggressive-KCRN).
- `diode`:
  - additive by default, with `intermediate_size` updated;
  - GGUF-compatible padding is handled in export;
  - evaluation goes through the same scorer and verify loop. Apostate’s diode has no eval of its own; ours gets it.
- **Exit:** all three methods pass their equivalence tests. On Qwen3-1.7B and Llama-3.2-3B, a comparison table of refusal rate vs full-position KL vs capability drift for the three methods.

### Phase 6 — Evaluation suite & judge cascade (≈1.5 weeks)
- Judge interface plus the cascade from §2.7:
  - keyword and BERT judges (V1 and V2 both available; **BERT is the default**);
  - **Laya** decision judge (default escalation tier) and a label-logit fallback using any local chat model;
  - an **OpenAI-Decisions-compatible HTTP transport** (user-chosen `base_url`/`model`/key env var), **disabled by default** and limited to verify and bench;
  - the HarmBench-13B judge, run with the target model freed first and the judge loaded in 4-bit through the backend.
- `hairesis judge bench`: your BERT-V1 vs BERT-V2 vs Laya comparison on an HF dataset (see §2.7).
- `judge calibrate`: thresholds, escalation band, option-order symmetrization. The gold set comes from the HF dataset you choose, optionally extended with your own labels.
- Coherence as a third objective.
- Capability drift, lm-eval integration (gsm8k, mmlu subset, humaneval/mbpp).
- Pinned datasets with disjoint fit/tune/calibration/held-out splits.
- Generic steering profiles: noslop, nosyco, terse, emotions.
- **Exit:** a `verify` report (Markdown + JSON) produced on ROCm for a 7–8B model.

### Phase 7 — Large models, cloud workflow, export, publish (≈1.5 weeks)
- Two-phase mode (4-bit search → native streaming bake), tested on 27–32B. Strix Halo’s unified memory helps locally.
- **Cloud workflow** (for your production runs on rented NVIDIA):
  - a CUDA Docker image (`ghcr.io/…/hairesis:cuda`);
  - fully headless runs from one TOML file;
  - checkpoints and the activation cache on a mountable volume, so a preempted instance resumes;
  - optional sync of results and the `reproduce/` bundle to HF or S3;
  - a cost guard: VRAM preflight before any download.
- GGUF export: upstream converter plus a fast path, pad-to-256, imatrix handling, quantize receipts. llama.cpp is built per backend (CUDA / HIP / SYCL), with Vulkan as fallback.
- HF upload with a generated model card.
- **Exit:** full pipeline from HF model ID to a quantized GGUF that loads in llama.cpp, run on ROCm locally **and** headless on a rented NVIDIA instance.

### Phase 8 — Cross-vendor validation & UX polish (≈1–2 weeks)
- **Hardware matrix:**
  - AMD Strix Halo (local);
  - Intel Arc Pro B70 (local);
  - NVIDIA rented (e.g. L40S/A100/H100);
  - optionally a discrete AMD card or MI300 in the cloud.
- Run the same pipeline with fixed seeds on each and compare the results within tolerance; fix backend gaps.
- Three Dockerfiles (CUDA, ROCm, XPU) and a single launcher; a `setup` wizard.
- CLI polish: help texts, profiles, error messages with fix suggestions (from `doctor`).
- Docs: quickstart per vendor, cloud guide, methods explainer, judge guide.
- GPU CI: self-hosted runners on your two local machines, plus nightly or manual NVIDIA cloud runs, using tests marked `@pytest.mark.gpu`.

**Rough total for v1:** about 8–9 weeks of focused work for one developer. Fewer methods and no healing in v1, but judge-bench and the cloud workflow were added.

### After v1 (roadmap)
- **v1.1:**
  - ARA, with the row-norm bug fixed and heretic_fork’s chunked k-NN plus optional checkpointing;
  - ccv/oblique projection, incl. embed/head/KV edits;
  - DPO healing.
- **Later:**
  - LoRA fine-tuning;
  - Textual TUI;
  - API decision judges for `verify`;
  - distilling judge labels into a model-family-specific BERT.

Earlier estimate, for comparison: about 9–11 weeks. Phases 0–4 (about 3 weeks) already give a usable tool that beats any single source project on portability.

### Testing strategy (cross-cutting)
- **CPU unit tests** with tiny random models, for all math: directions, solves, modifiers, bake equivalence.
- **Backend contract tests** that run the same test file on every available device and compare against the CPU reference.
- **Golden runs:** small models with fixed seeds. The Pareto summary is stored and regressions are flagged.
- **Property tests:** KCRN leaves benign keys unchanged (≤ε), MPOA preserves row norms, the diode is inactive below θ.

---

## 4. Decisions (2026-11-17)

| # | Topic | Decision |
|---|---|---|
| 1 | Licence | **AGPL-3.0**. Reuse of heretic, heretic_fork and blasphemer code (AGPL) and apostate code (MIT) is allowed, with attribution in NOTICE. |
| 2 | Name | **Hairesis** (`hairesis` was free on PyPI on 2026-11-17; reserve it, plus GitHub and HF). |
| 3 | UI | **Semi-interactive CLI in the style of heretic.** Prompts at decision points, each with a flag for headless cloud runs. |
| 4 | Hardware | AMD Strix Halo + Intel Arc Pro B70 local; NVIDIA rented in the cloud. Production runs happen in the cloud. |
| 5 | v1 methods | **abliteration, KCRN, diode.** ARA and ccv come in v1.1. |
| 6 | Fine-tuning / healing | Deferred (DPO healing in v1.1, LoRA fine-tuning later). |
| 7 | Judges | Local, small models first. **BERT (heretic V1/V2) by default**, **Laya** (~0.4B) for escalation, **API off by default**. |
| 8 | Judge benchmark | `saidutta69/refusal-classification-dataset` (5 classes, same taxonomy as the BERT judges). It is supplemented with a synthetic degenerate-output set and about 100–200 reviewed real responses as an out-of-distribution check. |
| 9 | API judge | Any **OpenAI-Decisions-compatible** endpoint; the user chooses the provider (`base_url`, `model`, key env var). Off by default. |

**Still open (not blocking Phase 0):**
- Which target models you will process in the cloud. This decides which architecture adapters get priority in Phase 2.
