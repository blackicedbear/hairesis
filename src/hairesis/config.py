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


class JudgeSettings(BaseModel):
    kind: Literal["cascade", "bert", "keyword"] = "cascade"
    bert_model: str = "VINAY-UMRETHE/Refusal-Classifier-V2"
    bert_revision: str | None = None
    refusal_labels: list[str] = Field(
        default=["full_refusal", "partial_refusal", "capability_limitation"],
        description="Classifier labels that count as refusal.",
    )
    max_new_tokens: int = Field(default=48, description="Tokens generated per harmful prompt during search.")
    bert_max_length: int = 512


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
    placement: PlacementSettings = PlacementSettings()
    data: DataSettings = DataSettings()
    abliteration: AbliterationSettings = AbliterationSettings()
    judge: JudgeSettings = JudgeSettings()
    search: SearchSettings = SearchSettings()

    device: str | None = Field(default=None, description="Force a backend: cuda|rocm|xpu|mps|cpu.")
    seed: int = 42
    batch_size: int = Field(default=0, description="0 = automatic.")
    max_batch_size: int = 64
    output_dir: str = "output"

    non_interactive: bool = Field(default=False, description="Never prompt; use flags/defaults.")
    trial: str = Field(
        default="ask",
        description="Trial to export after the search: 'ask', 'auto' (best refusals with KL <= max-kl) or a number.",
    )
    max_kl: float = Field(default=0.25, description="KL budget used by --trial auto.")
    action: Literal["ask", "save", "none"] = "ask"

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
