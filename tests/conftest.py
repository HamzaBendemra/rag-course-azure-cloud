"""Shared test fixtures.

The whole suite runs offline. ``RAG_COURSE_FORCE_LOCAL`` is set before
``ragcourse`` is imported anywhere, so no test can reach Azure even if the
machine running it has credentials in the environment or a populated ``.env``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Must happen before the first `import ragcourse` - Settings is a singleton
# resolved from the environment on first use.
os.environ["RAG_COURSE_FORCE_LOCAL"] = "1"
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def documents():
    """The tracked corpus. Never downloads: the cache in data/ always wins."""
    from ragcourse.corpus import load_documents

    return load_documents(allow_download=False, verbose=False)


@pytest.fixture(scope="session")
def chunks(documents):
    from ragcourse.corpus import chunk_documents

    return chunk_documents(documents)
