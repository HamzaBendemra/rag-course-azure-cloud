"""Environment configuration and capability detection.

Every notebook in this course is designed to run in one of two modes:

* **Azure mode**  - real calls to Azure AI Search / Azure OpenAI / Azure AI Foundry.
* **Local mode**  - a dependency-free fallback so you can learn the concepts
  before you provision anything (or when you want to stop spending money).

Nothing here raises if credentials are missing. Instead the notebooks ask
``settings.has_azure_openai`` (etc.) and branch. This keeps the teaching code
identical in both modes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _load_dotenv() -> None:
    """Load a .env file from the repo root if python-dotenv is installed."""
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:  # pragma: no cover - dotenv is optional
        # Minimal parser so the course still works without python-dotenv.
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _clean(value: Optional[str]) -> Optional[str]:
    """Treat empty strings and unreplaced placeholders as 'not configured'."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    # Guard against people running with the .env.example values still in place.
    if value.startswith("<") and value.endswith(">"):
        return None
    return value


@dataclass
class Settings:
    """Resolved configuration for the whole course."""

    # --- Azure AI Search ---
    search_endpoint: Optional[str] = None
    search_api_key: Optional[str] = None
    search_index_name: str = "rag-course"

    # --- Azure OpenAI ---
    openai_endpoint: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_api_version: str = "2024-10-21"
    # gpt-5-mini is the cheapest generally available chat model a new
    # subscription can deploy. Every non-reasoning model (gpt-4o-mini,
    # gpt-4.1-mini, gpt-4o) is Deprecated on Azure: still served for
    # subscriptions that already deployed one, closed to everyone else.
    # Reasoning models fix temperature and top_p - see ragcourse/llm.py.
    chat_deployment: str = "gpt-5-mini"
    embedding_deployment: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # --- Azure AI Foundry (project-scoped features: agents, evaluation runs) ---
    foundry_project_endpoint: Optional[str] = None

    # --- Behaviour ---
    force_local: bool = False
    data_dir: Path = field(default_factory=lambda: DATA_DIR)

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        return cls(
            search_endpoint=_clean(os.getenv("AZURE_SEARCH_ENDPOINT")),
            search_api_key=_clean(os.getenv("AZURE_SEARCH_API_KEY")),
            search_index_name=_clean(os.getenv("AZURE_SEARCH_INDEX_NAME")) or "rag-course",
            openai_endpoint=_clean(os.getenv("AZURE_OPENAI_ENDPOINT")),
            openai_api_key=_clean(os.getenv("AZURE_OPENAI_API_KEY")),
            openai_api_version=_clean(os.getenv("AZURE_OPENAI_API_VERSION")) or "2024-10-21",
            chat_deployment=_clean(os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")) or "gpt-5-mini",
            embedding_deployment=(
                _clean(os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")) or "text-embedding-3-small"
            ),
            embedding_dimensions=int(_clean(os.getenv("AZURE_OPENAI_EMBEDDING_DIMENSIONS")) or 1536),
            foundry_project_endpoint=_clean(os.getenv("AZURE_AI_PROJECT_ENDPOINT")),
            force_local=(os.getenv("RAG_COURSE_FORCE_LOCAL", "").lower() in {"1", "true", "yes"}),
        )

    # ------------------------------------------------------------------
    # Capability flags - notebooks branch on these
    # ------------------------------------------------------------------
    @property
    def has_azure_openai(self) -> bool:
        if self.force_local:
            return False
        # An endpoint alone is enough when using Entra ID (DefaultAzureCredential).
        return self.openai_endpoint is not None

    @property
    def has_azure_search(self) -> bool:
        if self.force_local:
            return False
        return self.search_endpoint is not None

    @property
    def has_foundry_project(self) -> bool:
        if self.force_local:
            return False
        return self.foundry_project_endpoint is not None

    @property
    def uses_entra_id(self) -> bool:
        """True when we should authenticate with DefaultAzureCredential instead of keys."""
        return self.openai_endpoint is not None and self.openai_api_key is None

    def summary(self) -> str:
        def mark(ok: bool) -> str:
            return "available" if ok else "not configured -> local fallback"

        lines = [
            "RAG course environment",
            "=" * 46,
            f"  Azure OpenAI      : {mark(self.has_azure_openai)}",
            f"  Azure AI Search   : {mark(self.has_azure_search)}",
            f"  Azure AI Foundry  : {mark(self.has_foundry_project)}",
        ]
        if self.has_azure_openai:
            lines += [
                f"      chat deployment      : {self.chat_deployment}",
                f"      embedding deployment : {self.embedding_deployment} ({self.embedding_dimensions}d)",
                f"      api version          : {self.openai_api_version}",
                f"      auth                 : {'Entra ID' if self.uses_entra_id else 'API key'}",
            ]
        if self.has_azure_search:
            lines.append(f"      index name           : {self.search_index_name}")
        if self.force_local:
            lines.append("\n  RAG_COURSE_FORCE_LOCAL is set - Azure calls are disabled.")
        if not (self.has_azure_openai or self.has_azure_search):
            lines.append(
                "\n  Running in full local mode. Every notebook still executes;\n"
                "  see setup/00_environment_setup.ipynb to connect real Azure resources."
            )
        return "\n".join(lines)


_SETTINGS: Optional[Settings] = None


def get_settings(refresh: bool = False) -> Settings:
    """Return the process-wide Settings singleton."""
    global _SETTINGS
    if _SETTINGS is None or refresh:
        _SETTINGS = Settings.from_env()
    return _SETTINGS
