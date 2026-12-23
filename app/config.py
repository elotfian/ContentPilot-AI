"""Validated settings; external processing stays disabled."""
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    app_mode: Literal["dev", "test"] = "dev"
    # Literal on purpose: enabling provider calls needs a reviewed code change,
    # not only an environment variable.
    external_processing_allowed: Literal[False] = False
    generation_policy: Literal["e2-v1", "e2-v3", "e3-v2"] = "e2-v1"
    app_scope: str = Field(default="local-demo", min_length=1, max_length=100)
    context_ttl_seconds: int = Field(default=86_400, gt=0, le=86_400)

    @property
    def artifact_mode(self) -> Literal["synthetic", "experimental"]:
        # Derived, so the label cannot contradict the policy. No policy is released.
        return "synthetic" if self.generation_policy == "e2-v1" else "experimental"

    @property
    def sqlite_path(self) -> Path:
        prefix = "contexts-experimental" if self.artifact_mode == "experimental" else "contexts"
        return Path("private") / "runtime" / f"{prefix}-{self.app_mode}.sqlite3"

    @classmethod
    def from_env(cls) -> "Settings":
        external = os.getenv("EXTERNAL_PROCESSING_ALLOWED", "false")
        if external.strip().lower() != "false":
            raise ValueError("External processing is disabled.")
        return cls(
            app_mode=os.getenv("APP_MODE", "dev"),
            generation_policy=os.getenv("GENERATION_POLICY", "e2-v1"),
            app_scope=os.getenv("APP_SCOPE", "local-demo"),
            context_ttl_seconds=int(os.getenv("CONTEXT_TTL_SECONDS", "86400")),
        )
