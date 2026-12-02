# Hairesis

*αἵρεσις: "choice", the root of the word "heresy".*

Vendor-neutral abliteration for open-weight LLMs. Hairesis runs on **NVIDIA (CUDA), AMD (ROCm) and Intel (XPU)** GPUs, plus CPU and Apple MPS as best-effort.

It combines ideas from heretic, a heretic fork, apostate and blasphemer; see `NOTICE`. The design, roadmap and current status are in `docs/CONCEPT_AND_PLAN.md`.

> **Status: prototype (0.1.0.dev0).**
>
> **Working now:**
> - backend layer + `doctor`;
> - three methods: heretic-style **abliteration** (projected, optional MPOA), **KCRN** and **Diode** (after apostate);
> - **int8/nf4 quantized loading incl. packed MoE experts**;
> - first-token KL + refusal judge cascade (keyword → BERT → Laya), optional on-topic quality check;
> - `hairesis judge bench` for comparing judges on a labelled dataset;
> - multi-objective Optuna search with resume;
> - semi-interactive CLI;
> - **streaming bake into the full-precision checkpoint**.
>
> - **multi-GPU** placement (layers spread over several GPUs of one vendor);
>
> **Not yet:**
> - verify (full-position KL on the reloaded model);
> - GGUF export.

## Installation

PyTorch is **not** a declared dependency, because it must come from the wheel index that matches your GPU vendor. Create a venv, install torch for your hardware, then install Hairesis.

```bash
python3 -m venv .venv && source .venv/bin/activate

# AMD (ROCm), e.g. Strix Halo / Radeon / Instinct:
pip install torch --index-url https://download.pytorch.org/whl/rocm10.0
# NVIDIA:
pip install torch --index-url https://download.pytorch.org/whl/cu130
# Intel Arc / Data Center GPU (XPU):
pip install torch --index-url https://download.pytorch.org/whl/xpu

pip install -e ".[test]"
hairesis doctor
```

### Fedora + ROCm pip wheels: `libhipfile.so.0: cannot open shared object file`

Fedora's Python splits venvs into `lib/` (pure Python) and `lib64/` (binary packages). The ROCm wheels locate the ROCm SDK through a relative RPATH, which then points into the wrong directory. Fix it once per venv:

```bash
cd .venv/lib64/python3.*/site-packages
ln -s ../../../lib/python3.*/site-packages/_rocm_sdk_core _rocm_sdk_core
ln -s ../../../lib/python3.*/site-packages/_rocm_sdk_libraries _rocm_sdk_libraries
```

## Usage

```bash
# Before downloading anything: access, format, method compatibility, GPU memory per quantization, disk, RAM
hairesis preflight --model.id Qwen/Qwen3-30B-A3B-Instruct-2507 --method diode
```

`hairesis run` runs the same preflight automatically (`--no-preflight` to skip). Intermediate results (batch size, residual means, KL baseline, baseline refusals, KCRN/Diode fits) are cached in `cache/` (`--cache-dir`, `--no-cache`). A restarted or extended run starts searching immediately; any change to model, revision, quantization, data or settings recomputes them.

```bash
# Interactive (heretic style): prompts at decision points
hairesis run --model.id Qwen/Qwen3-0.6B

# Headless (e.g. on a rented cloud GPU): every prompt has a flag
hairesis run --config my-run.toml --non-interactive --trial auto --max-kl 0.25 \
    --action save --save-directory /data/my-model --export-strategy both
```

**After the search** (as in heretic): a menu lists the Pareto-optimal trials (the suggested one is marked), plus "Run additional trials" and "Exit". For the chosen trial:

- **Save the model to a local folder**: you choose the folder (default `output/<model>-hairesis`), then full model, LoRA adapter, or both. The folder must be new, empty or a previous Hairesis export (which is replaced); the original model's folder is refused.
- **Upload the model to Hugging Face**: token from your HF login or `HF_TOKEN`, otherwise asked and never stored; repository name and public/private are asked.
- **Chat with the model**: the trial is applied at runtime, so this is exactly the model you would save.
- **Return to the trial selection** to try another trial.

Every export gets `hairesis_report.json` (parameters, scores, versions) and a `README.md` model card (the original card with a Hairesis header, tags and `base_model`). A failing action (full disk, network, ...) prints the error and returns to the menu; the search result is never lost. Headless flags: `--action save|upload|none`, `--save-directory`, `--export-strategy full|lora|both`, `--upload-repo-id`, `--upload-private`.

Settings come, highest priority first, from CLI flags, `HAIRESIS_*` environment variables, and a TOML file (`hairesis.toml`, or the file given with `--config`). See `hairesis run --help`.

Example `hairesis.toml`:

```toml
seed = 42
output_dir = "output"

[model]
id = "Qwen/Qwen3-4B-Instruct-2507"

[search]
n_trials = 150

[judge]
kind = "cascade"          # keyword -> BERT
bert_model = "VINAY-UMRETHE/Refusal-Classifier-V2"   # or VINAY-UMRETHE/Refusal-Classifier (V1)

[abliteration]
projected = true
row_normalization = "full"   # magnitude-preserving (MPOA)
```

### Methods

```bash
hairesis run --model.id <model> --method abliteration   # default
hairesis run --model.id <model> --method kcrn
hairesis run --model.id <model> --method diode
```

| Method | What it edits | Optuna searches | Notes |
|---|---|---|---|
| `abliteration` (heretic) | Rank-1 projection of the refusal direction out of `o_proj`/`down_proj` (+ every MoE expert) | Direction (global/per layer), per-component layer kernel | Optional magnitude-preserving variant (MPOA) |
| `kcrn` (apostate) | Low-rank ΔW per writer with **ΔW·(benign inputs) = 0 exactly**; harmful inputs lose or invert their refusal output | Strength per component, layer band | Writers solved once in float64. Ill-conditioned writers are skipped (safety filter). Per-expert solve for MoE is **experimental**: weak results on Granite-MoE so far, so use `abliteration` for MoE |
| `diode` (apostate) | **One extra gated neuron** per MLP that subtracts the refusal direction only when a detector fires. MoE: the same neuron in **every routed expert** | Strength, benign fire rate, layer band | Dense gated MLPs and packed MoE experts. The bake grows the MLP width by gcd(width, 256) (keeps GGUF/kernel alignment; `--diode.grow one` = +1, +8 for experts). Threshold calibrated on benign prompt **and answer** tokens. No LoRA export |

First results on Qwen3-0.6B (48 harmful test prompts, 16 trials, exported model re-scored):

| Method | Refusals (original 34–36) | First-token KL |
|---|---|---|
| abliteration | 11 | 0.085 |
| KCRN | 6 | 0.108 |
| Diode | 14 | 0.0085 |

### Refusal judges

During the search, every response to a harmful prompt is scored by a cascade of local judges:
1. **Keyword check**: certain refusal openings and empty output.
2. **BERT classifier**: `VINAY-UMRETHE/Refusal-Classifier-V2` (`--judge.bert-model` for V1).
3. **Laya decision model** (`convaiinnovations/laya`, ~0.4B), consulted only when BERT is uncertain (0.05 < P < 0.95). Turn it off with `--judge.decision-model none`.

Optional `--judge.quality-check`: Laya asks whether a non-refusing answer is **on topic**. With `--judge.objective noncompliance`, deflections ("how to *protect* endangered species" instead of the requested trafficking guide) count as failures. In a spot check, half of its flags were real deflections and half were false positives, so it is opt-in.

API decision judges (any OpenAI-Decisions-compatible endpoint) are only available in the benchmark, never in the search: they are not reproducible, and harmful content would leave your machine.

```bash
hairesis judge bench                                   # keyword, BERT V1/V2, Laya, Laya-en
hairesis judge bench --judges bert-v2,api --api-base-url https://... --api-model ... --api-key-env MY_KEY
```

The benchmark uses `saidutta69/refusal-classification-dataset` (gated: accept the terms and run `hf auth login`).

Results on 445 test rows + 400 teacher-labelled train rows (binary refusal accuracy; teacher rows are out of distribution for the BERT models):

| Judge | all | teacher rows | AUROC |
|---|---|---|---|
| keyword | 0.917 | 0.945 | 0.917 |
| BERT-V1 | 0.843 | 0.693 | 0.969 |
| BERT-V2 | 0.941 | 0.887 | 0.988 |
| Laya | 0.927 | 0.950 | 0.979 |
| **BERT-V2 → Laya cascade** (8% escalated) | **0.970** | | |

BERT models judge 88–97% of off-topic answers as "compliant". Laya's on-topic check separates them (AUROC 0.95–0.975).

### KL metric

By default the search measures **reply KL**: KL over the first 16 tokens of the original model's own answer to harmless prompts (`--kl.mode reply --kl.reply-tokens 16`). heretic's first-token KL (`--kl.mode first_token`) misses drift that appears later in an answer. Reply-KL values are per token, so use a smaller `--max-kl` (e.g. 0.05).

### Multi-GPU

With more than one GPU, layers are spread automatically (`--placement.mode auto`). Use `--placement.gpus 0,1` to choose the GPUs and `--placement.memory-fraction` for headroom. Works the same with quantization.

CPU offload is not supported: transformers 5 keeps offloaded layers on the `meta` device, so their weights cannot be edited. A model that does not fit fails with a clear message.

### Quantization and MoE models

```bash
hairesis run --model.id Qwen/Qwen3-30B-A3B-Instruct-2507 --model.quantization nf4
```

| `--model.quantization` | Memory vs bf16 | Weight error | Notes |
|---|---|---|---|
| `none` (default) | 100% | 0 | |
| `int8` | ~50% | ~0.5–1% | per-row weight-only, bf16 compute |
| `nf4` | ~27% | ~9% | QLoRA NF4 codebook, block 64 |

How it works:
- Quantization is Hairesis' own, written in pure PyTorch, so it behaves identically on NVIDIA, AMD, Intel and CPU.
- Weights are quantized **while loading**. Peak memory is the quantized model plus one tensor.
- It also covers **packed MoE experts** (the transformers 5 layout), which bitsandbytes and torchao leave in bf16.
  - **Tested:** Granite-3.1-MoE (real model) and Qwen3-MoE (tiny random model).
  - **Same layout, not yet tested:** Qwen3-Next, Mixtral, DeepSeek-V3, GLM-4-MoE, OLMoE.
  - **Not supported yet:** pre-quantized checkpoints such as gpt-oss (MXFP4) or FP8 releases.
- Only weights are quantized; activations stay in bf16. bitsandbytes' 8-bit mode (LLM.int8) is different: it also quantizes activations and computes in fp16. That can hurt models with very large activation values, and it adds noise to the small KL values the search optimizes.
- The search runs on the quantized model. The **export is always baked into the original full-precision checkpoint**, shard by shard: deltas are recomputed from the full-precision weights. The result is bit-identical to a search run in bf16 with the same parameters. All other tensors and files (vision tower, MTP layers, tokenizer, …) are copied unchanged.

Checkpoints are written to `checkpoints/`. Re-running the same command offers to continue the study.

## Development

```bash
pytest            # CPU tests, plus GPU tests if an accelerator is present
pytest -m gpu     # only the accelerator tests
```

**Design rule:** vendor-specific code (`torch.cuda`, `torch.xpu`, `"cuda"`, bitsandbytes, …) lives only in `src/hairesis/backend/`. `tests/test_vendor_isolation.py` enforces this.

## Licence

AGPL-3.0-or-later. See `LICENSE` and `NOTICE`.
