#!/usr/bin/env python
"""Convert jupytext percent-format sources to .ipynb and optionally execute them.

    python setup/build_notebooks.py --src <dir> --convert
    python setup/build_notebooks.py --execute            # run every .ipynb offline

Execution runs with RAG_COURSE_FORCE_LOCAL=1 so no notebook makes a billed API
call during verification.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# source stem -> destination path (relative to repo root)
MAPPING = {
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


def convert(src_dir: Path) -> list:
    import jupytext

    written = []
    for stem, dest_rel in MAPPING.items():
        src = src_dir / f"{stem}.py"
        if not src.exists():
            continue
        dest = REPO_ROOT / dest_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        nb = jupytext.read(src, fmt="py:percent")
        nb.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        nb.metadata["language_info"] = {"name": "python", "version": "3.12"}
        jupytext.write(nb, dest, fmt="ipynb")
        written.append(dest_rel)
        print(f"  wrote {dest_rel}  ({len(nb.cells)} cells)")
    return written


def execute(only: str = "") -> int:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    env = dict(os.environ, RAG_COURSE_FORCE_LOCAL="1", PYTHONPATH=str(REPO_ROOT))
    failures = 0
    targets = [p for p in MAPPING.values() if not only or only in p]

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="")
    parser.add_argument("--convert", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", default="", help="substring filter for --execute")
    args = parser.parse_args()

    if args.convert:
        src_dir = Path(args.src).expanduser().resolve()
        print(f"Converting from {src_dir}")
        convert(src_dir)

    if args.execute:
        failures = execute(args.only)
        print(f"\n{'=' * 72}")
        print("ALL NOTEBOOKS EXECUTED CLEANLY" if failures == 0 else f"{failures} NOTEBOOK(S) FAILED")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
