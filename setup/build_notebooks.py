#!/usr/bin/env python
"""Execute every course notebook offline as an integration check.

    python setup/build_notebooks.py --execute
    python setup/build_notebooks.py --execute --only lab2_1

Execution runs with RAG_COURSE_FORCE_LOCAL=1 so no notebook makes a billed API
call during verification.

The .ipynb files are the source of truth for course content — edit them
directly. A green run here proves only that nothing raised; the grading
assertions live in `tests/`. See AGENTS.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Execution order. Keys are stable short names used by --only.
NOTEBOOKS = {
    "m0_setup": "setup/00_environment_setup.ipynb",

    "m1_lab1": "module1_rag_overview/lab1_1_rag_anatomy.ipynb",
    "m1_lab2": "module1_rag_overview/lab1_2_first_rag_on_azure.ipynb",
    "m1_assignment": "module1_rag_overview/assignment1_graded.ipynb",

    "m2_lab1": "module2_information_retrieval/lab2_1_keyword_search_bm25.ipynb",
    "m2_lab2": "module2_information_retrieval/lab2_2_semantic_search_embeddings.ipynb",
    "m2_lab3": "module2_information_retrieval/lab2_3_hybrid_search_and_evaluation.ipynb",
    "m2_assignment": "module2_information_retrieval/assignment2_graded.ipynb",

    "m3_lab1": "module3_vector_databases/lab3_1_ann_and_hnsw.ipynb",
    "m3_lab2": "module3_vector_databases/lab3_2_azure_ai_search_vectors.ipynb",
    "m3_lab3": "module3_vector_databases/lab3_3_chunking_and_reranking.ipynb",
    "m3_assignment": "module3_vector_databases/assignment3_graded.ipynb",

    "m4_lab1": "module4_llms_generation/lab4_1_sampling_and_generation.ipynb",
    "m4_lab2": "module4_llms_generation/lab4_2_prompting_and_grounding.ipynb",
    "m4_lab3": "module4_llms_generation/lab4_3_agentic_rag.ipynb",
    "m4_assignment": "module4_llms_generation/assignment4_graded.ipynb",

    "m5_lab1": "module5_production/lab5_1_rag_evaluation.ipynb",
    "m5_lab2": "module5_production/lab5_2_observability_and_cost.ipynb",
    "m5_lab3": "module5_production/lab5_3_security_and_scaling.ipynb",
    "m5_assignment": "module5_production/assignment5_graded.ipynb",
}


def execute(only: str = "") -> int:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    env = dict(os.environ, RAG_COURSE_FORCE_LOCAL="1", PYTHONPATH=str(REPO_ROOT))
    failures = 0
    targets = [p for p in NOTEBOOKS.values() if not only or only in p]

    for rel in targets:
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        print(f"\n{'=' * 72}\nEXECUTING {rel}\n{'=' * 72}")
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(
            nb,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
            allow_errors=False,
        )
        start = time.perf_counter()
        try:
            for key, value in env.items():
                os.environ[key] = value
            client.execute()
            print(f"  OK  ({time.perf_counter() - start:.1f}s)")
        except CellExecutionError as exc:
            failures += 1
            print(f"  FAILED ({time.perf_counter() - start:.1f}s)")
            message = str(exc)
            print("  " + "\n  ".join(message.strip().splitlines()[-18:]))
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run every notebook offline")
    parser.add_argument("--only", default="", help="substring filter for --execute")
    args = parser.parse_args()

    if not args.execute:
        parser.print_help()
        return 0

    failures = execute(args.only)
    print(f"\n{'=' * 72}")
    print("ALL NOTEBOOKS EXECUTED CLEANLY" if failures == 0 else f"{failures} NOTEBOOK(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
