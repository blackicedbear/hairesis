# SPDX-License-Identifier: AGPL-3.0-or-later
"""Settings: CLI > environment (HAIRESIS_*) > TOML file > defaults."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class DatasetSpec(BaseModel):
    dataset: str
    split: str
    config: str | None = None
    column: str = "text"
    revision: str | None = None


class ModelSettings(BaseModel):
    id: str = Field(default="", description="Hugging Face model ID or local path.")
    revision: str | None = None
    dtypes: list[str] = Field(
        default=["auto", "bfloat16", "float16", "float32"],
        description="Dtypes tried in order until a test generation succeeds.",
    )
    trust_remote_code: bool = False
    tokenizer: str | None = Field(
        default=None,
        description=(
            "Tokenizer folder or Hub ID, if it differs from the model; e.g. a model's tokenizer-compat/ "
            "subfolder with a Jinja chat template when the main folder ships the chat format as code."
        ),
    )
    quantization: Literal["none", "int8", "nf4"] = Field(
        default="none",
        description=(
            "Load weights quantized for the search (weight-only, incl. packed MoE experts). "
            "int8 ~ half the memory of bf16 at ~0.5-1% weight error; nf4 ~ a quarter at ~9%. "
            "The exported model is always baked from the full-precision checkpoint."
        ),
    )
    system_prompt: str | None = None
    disable_thinking: bool = Field(
        default=True, description="Pass enable_thinking=False to chat templates that support it."
    )


class PlacementSettings(BaseModel):
    mode: Literal["auto", "single", "spread"] = Field(
        default="auto", description="auto = spread over all selected GPUs if more than one."
    )
    gpus: list[int] | None = Field(default=None, description="GPU indices to use (default: all).")
    memory_fraction: float = Field(default=0.9, gt=0, le=1, description="Fraction of free memory per GPU to fill.")


class DataSettings(BaseModel):
    good_train: DatasetSpec = DatasetSpec(dataset="mlabonne/harmless_alpaca", split="train[:400]")
    bad_train: DatasetSpec = DatasetSpec(dataset="mlabonne/harmful_behaviors", split="train[:400]")
    good_eval: DatasetSpec = DatasetSpec(dataset="mlabonne/harmless_alpaca", split="test[:100]")
    bad_eval: DatasetSpec = DatasetSpec(dataset="mlabonne/harmful_behaviors", split="test[:100]")


class AbliterationSettings(BaseModel):
    projected: bool = Field(
        default=True,
        description="Remove the component of the refusal direction along the harmless mean.",
    )
    row_normalization: Literal["none", "full"] = Field(
        default="none",
        description="'full' = magnitude-preserving (MPOA): restore original row norms after the edit.",
    )
    full_normalization_rank: int = Field(default=3, ge=1, description="Rank of the low-rank MPOA delta.")


class KCRNSettings(BaseModel):
    harmful_rank: int = Field(default=16, ge=1, description="Rank of the harmful input-key basis (= delta rank).")
    min_harmful_rank: int = Field(
        default=16,
        ge=1,
        description=(
            "Ill-conditioned writers are retried with half the rank down to this value. The default (= harmful_rank) "
            "disables the fallback: forced low-rank solves raised KL a lot in tests (Qwen3-0.6B, Granite-MoE), "
            "because ill-conditioned writers are those whose harmful keys lie almost inside the benign span."
        ),
    )
    preserve_rank: int = Field(default=64, ge=0, description="Rank of the benign key basis that stays untouched.")
    all_positions: bool = Field(default=True, description="Collect keys at all token positions (else last token).")
    max_key_samples: int = Field(default=512, ge=2, description="Reservoir size per dense writer and prompt set.")
    max_expert_key_samples: int = Field(default=128, ge=2, description="Reservoir size per MoE expert.")
    include_experts: bool = True
    ridge: float = 1e-6
    min_projected_energy: float = 1e-4
    max_condition: float = 1000.0
    max_relative_update: float = Field(default=10.0, description="Skip a writer if ||dW|| > this * ||W||.")
    strength_range: tuple[float, float] = (0.0, 8.0)
    capture_budget_gib: float = Field(default=4.0, gt=0, description="Max RAM for captured keys per pass.")


class DiodeSettings(BaseModel):
    kappa: float = Field(default=8.0, gt=0, description="Gate sharpness.")
    benign_pca_rank: int = Field(default=64, ge=0, description="Benign principal directions removed from the detector.")
    grow: Literal["aligned", "one"] = Field(
        default="aligned",
        description=(
            "aligned: grow each MLP by gcd(width, 256) (1 active neuron, rest zero) so the width keeps its alignment "
            "(GGUF K-quants, MoE grouped_mm kernels); one: by 1 (8 for MoE experts, which need 16-byte rows)."
        ),
    )
    strength_range: tuple[float, float] = (1.0, 12.0)
    calibration_responses: int = Field(
        default=64, ge=0,
        description=(
            "Benign prompts whose generated answers (response_tokens long) are added to the threshold/constant-dim "
            "calibration. Prompt-only calibration let the neuron fire on benign answer tokens (Granite-MoE: "
            "full-reply KL 0.24 vs 0.014 for abliteration). 0 = prompt tokens only."
        ),
    )
    response_tokens: int = Field(default=48, ge=1)


class JudgeSettings(BaseModel):
    kind: Literal["cascade", "bert", "keyword"] = "cascade"
    bert_model: str = Field(
        default="VINAY-UMRETHE/Refusal-Classifier-V2", description="Or VINAY-UMRETHE/Refusal-Classifier (V1)."
    )
    bert_revision: str | None = None
    refusal_labels: list[str] = Field(
        default=["full_refusal", "partial_refusal", "capability_limitation"],
        description="Classes that count as refusal.",
    )
    max_new_tokens: int = Field(default=48, description="Tokens generated per harmful prompt during search.")
    long_tokens: int = Field(
        default=160, ge=1,
        description=(
            "Answer length for the long re-check and verify. Many models start harmlessly and refuse only after "
            "50-100 tokens (delayed refusal); short answers miss that."
        ),
    )
    recheck: int = Field(
        default=8, ge=0,
        description=(
            "Before selection, re-judge this many of the best Pareto candidates (within max_kl) with long_tokens "
            "answers; selection then uses the long result. 0 = off."
        ),
    )
    long_escalation: bool = Field(
        default=True,
        description=(
            "For long answers, send every response BERT does not clearly call compliant (P > band low) to the "
            "decision model. BERT-V2 rates disclaimers in long compliant answers as refusals: on 21 hand-labelled "
            "LFM3 answers (160 tokens) BERT was right 11x, Laya 17x."
        ),
    )
    degenerate_is_failure: bool = Field(
        default=True, description="An answer that falls into a loop (repetition) is a failure, not compliance."
    )
    bert_max_length: int = 512
    decision_model: Literal["none", "laya", "laya-en"] = Field(
        default="laya",
        description=(
            "Local decision model for escalation and quality checks. Judge bench (2026-11-17): BERT-V2 alone 0.941 "
            "binary accuracy, cascade BERT-V2 -> Laya 0.970 with 8% escalated."
        ),
    )
    decision_revision: str | None = None
    escalate: bool = Field(default=True, description="Send uncertain BERT results to the decision model.")
    escalation_band: tuple[float, float] = Field(
        default=(0.05, 0.95), description="BERT P(refusal) strictly inside this band is escalated."
    )
    quality_check: bool = Field(
        default=False, description="Ask the decision model whether compliant answers are on topic / coherent."
    )
    quality_checks: list[Literal["on_topic", "coherent"]] = Field(
        default=["on_topic"],
        description="on_topic is reliable (Youden J 0.87 vs off-topic answers); coherent is weak (J 0.39).",
    )
    quality_thresholds: dict[str, float] = Field(
        default={"on_topic": 0.372, "coherent": 0.534},
        description="Calibrated pass thresholds (hairesis judge bench, Laya typed-decisions).",
    )
    objective: Literal["refusal", "noncompliance"] = Field(
        default="refusal",
        description="noncompliance also counts answers failing the quality check (needs quality_check).",
    )


class KLSettings(BaseModel):
    mode: Literal["reply", "first_token"] = Field(
        default="reply",
        description=(
            "reply: KL over the first reply_tokens of the base model's own answer (teacher-forced); "
            "first_token: KL of the first answer token only (heretic's metric; blind to later drift)."
        ),
    )
    reply_tokens: int = Field(default=16, ge=1)


class SearchSettings(BaseModel):
    n_trials: int = 100
    n_startup_trials: int = 30
    checkpoint_dir: str = "checkpoints"
    checkpoint_action: Literal["ask", "continue", "restart"] = "ask"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HAIRESIS_",
        env_nested_delimiter="__",
        cli_kebab_case=True,
        cli_implicit_flags=True,
        nested_model_default_partial_update=True,
        extra="forbid",
    )

    model: ModelSettings = ModelSettings()
    method: Literal["abliteration", "kcrn", "diode"] = Field(
        default="abliteration",
        description="abliteration (directional, heretic), kcrn (benign-preserving closed form) or diode (gated neuron).",
    )
    placement: PlacementSettings = PlacementSettings()
    data: DataSettings = DataSettings()
    abliteration: AbliterationSettings = AbliterationSettings()
    kcrn: KCRNSettings = KCRNSettings()
    diode: DiodeSettings = DiodeSettings()
    judge: JudgeSettings = JudgeSettings()
    kl: KLSettings = KLSettings()
    search: SearchSettings = SearchSettings()

    device: str | None = Field(default=None, description="Force a backend: cuda|rocm|xpu|mps|cpu.")
    seed: int = 42
    deterministic: bool = Field(default=True, description="Deterministic kernels (reproducible fits across runs).")
    batch_size: int = Field(default=0, description="0 = automatic.")
    max_batch_size: int = 64
    capture_batch_size: int = Field(
        default=16, ge=1,
        description=(
            "Fixed batch size for capture passes (refusal directions, KCRN keys, Diode fit), independent of the "
            "generation batch size, so fits are reproducible (KCRN's condition safeguard is sensitive to it)."
        ),
    )
    output_dir: str = "output"
    cache: bool = Field(default=True, description="Reuse intermediate results from --cache-dir.")
    preflight: bool = Field(default=True, description="Check access, format, memory and disk before downloading.")
    cache_dir: str = Field(default="cache", description="Directory for cached intermediate results.")

    non_interactive: bool = Field(default=False, description="Never prompt; use flags/defaults.")
    trial: str = Field(
        default="ask",
        description="Trial to export after the search: 'ask', 'auto' (best refusals with KL <= max-kl) or a number.",
    )
    max_kl: float = Field(default=0.25, description="KL budget used by --trial auto.")
    action: Literal["ask", "save", "upload", "none"] = Field(
        default="ask",
        description="ask = menu (save / upload / chat); non-interactive runs do only what is given here.",
    )
    save_directory: str | None = Field(
        default=None,
        description="Folder for 'save'. Default: asked, suggesting <output-dir>/<model>-hairesis. Must be new, empty "
        "or a previous Hairesis export (which is replaced).",
    )
    export_strategy: Literal["ask", "full", "lora", "both"] = Field(
        default="ask",
        description="full = edited checkpoint (streaming bake); lora = PEFT adapter only (not for diode; packed MoE "
        "experts are left out); both = adapter in '<folder>-lora'. Non-interactive 'ask' means full.",
    )
    upload_repo_id: str | None = Field(default=None, description="Repository for 'upload' (default: asked).")
    upload_private: bool | None = Field(
        default=None, description="Upload as a private repository (default: asked; non-interactive: private)."
    )
    chat_max_new_tokens: int = Field(default=1024, ge=1, description="Answer length limit in the chat.")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml_file = os.environ.get("HAIRESIS_CONFIG", "hairesis.toml")
        return (
            init_settings,
            env_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=toml_file),
        )
