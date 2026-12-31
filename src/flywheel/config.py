"""Typed settings for the flywheel, loaded from the environment / `.env`.

The API key is deliberately *optional* on the model so that the entire Phase-1
test suite (world, tools, guards, metrics) runs with no key and spends nothing.
Code paths that actually call a model go through :meth:`Settings.require_api_key`,
which fails fast with an actionable message rather than surfacing a ``None`` key
somewhere deep in a 900-episode sweep.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class MissingAPIKeyError(RuntimeError):
    """Raised when a model call is attempted without an OpenRouter key."""


class Settings(BaseSettings):
    """All runtime configuration. Immutable once constructed."""

    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # --- OpenRouter ---------------------------------------------------------
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_app_url: str = "https://github.com/SajidurRahmancode/support-agent-flywheel"
    openrouter_app_title: str = "support-agent-flywheel"

    # --- Agent under test ---------------------------------------------------
    # NOTE: no temperature. Claude Sonnet 5 rejects `temperature`/`top_p`/`top_k`
    # with HTTP 400 (removed across the 4.6+ family). Depth is set by `effort`.
    agent_model: str = "anthropic/claude-sonnet-5"
    agent_effort: Effort = "medium"
    agent_max_tokens: int = 4096

    # --- Simulated customer -------------------------------------------------
    # 1.0 is deliberate: without conversational variation across repeat trials,
    # pass^k measures nothing.
    user_sim_model: str = "deepseek/deepseek-chat-v3.1"
    user_sim_temperature: float = 1.0
    user_sim_max_tokens: int = 512

    # --- Tone judge ---------------------------------------------------------
    judge_model: str = "deepseek/deepseek-chat-v3.1"
    judge_temperature: float = 0.0
    judge_max_tokens: int = 512

    # --- Episode limits -----------------------------------------------------
    max_turns: int = 20
    trials_per_scenario: int = 6
    eval_concurrency: int = 8

    # --- Cost control -------------------------------------------------------
    cost_ceiling_usd: float = 25.0
    llm_cache_dir: Path = Path(".cache/llm")
    llm_cache_enabled: bool = True

    # --- Paths / logging ----------------------------------------------------
    runs_dir: Path = Path("runs")
    log_level: str = "INFO"

    @field_validator("user_sim_temperature", "judge_temperature")
    @classmethod
    def _temp_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 2.0:
            raise ValueError(f"temperature must be within [0.0, 2.0], got {v}")
        return v

    @field_validator("trials_per_scenario")
    @classmethod
    def _trials_sane(cls, v: int) -> int:
        # pass^k requires n >= k, and n == k collapses the estimator to a 0/1
        # indicator per task. Strictly more trials than the largest reported k.
        if v < 2:
            raise ValueError("trials_per_scenario must be >= 2 for pass^k to mean anything")
        return v

    @field_validator("cost_ceiling_usd")
    @classmethod
    def _ceiling_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("cost_ceiling_usd must be positive")
        return v

    # --- Derived ------------------------------------------------------------
    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    @property
    def policy_path(self) -> Path:
        return Path(__file__).resolve().parent / "world" / "policy.md"

    @property
    def schema_path(self) -> Path:
        return Path(__file__).resolve().parent / "world" / "schema.sql"

    @property
    def seeds_dir(self) -> Path:
        return Path(__file__).resolve().parent / "scenarios" / "seeds"

    def abs_runs_dir(self) -> Path:
        p = self.runs_dir if self.runs_dir.is_absolute() else REPO_ROOT / self.runs_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def abs_cache_dir(self) -> Path:
        p = self.llm_cache_dir if self.llm_cache_dir.is_absolute() else REPO_ROOT / self.llm_cache_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def require_api_key(self) -> str:
        """Return the key, or fail with an actionable message."""
        if not self.openrouter_api_key or self.openrouter_api_key.startswith("sk-or-v1-replace"):
            raise MissingAPIKeyError(
                "OPENROUTER_API_KEY is not set (or is still the placeholder).\n"
                f"  1. cp .env.example .env\n"
                f"  2. put a real key from https://openrouter.ai/keys into {REPO_ROOT / '.env'}\n"
                "Phase-1 tests do not need a key: run `pytest -m 'not llm'`."
            )
        return self.openrouter_api_key

    def load_policy(self) -> str:
        """The policy text injected into the agent's system prompt."""
        return self.policy_path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
