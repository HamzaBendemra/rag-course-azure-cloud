# Repository Guidelines

## Project Structure & Module Organization

`ragcourse/` is the shared Python package used by every notebook. Keep retrieval, embeddings, generation, metrics, configuration, and grading logic in their existing focused modules. Course content is organized sequentially under `module1_rag_overview/` through `module5_production/`; labs follow `labN_M_<topic>.ipynb`, and each module has an `assignmentN_graded.ipynb`. Environment setup and notebook verification utilities live in `setup/`; the offline test suite lives in `tests/`. `data/corpus.json` is the one checked-in dataset, and it is tracked deliberately: it pins the exact corpus so retrieval results are identical for every learner and in CI. Everything else under `data/` is generated — the embedding cache and the `eval_data.jsonl` that Module 5 Lab 1 writes on each run — and must stay untracked.

## Build, Test, and Development Commands

Create a Python 3.10+ environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run `jupyter lab setup/00_environment_setup.ipynb` to validate the environment and select Azure or local mode. Use `python setup/build_notebooks.py --execute` for the full offline verification suite; it forces `RAG_COURSE_FORCE_LOCAL=1`, so it cannot incur Azure charges. During iteration, target one notebook with `python setup/build_notebooks.py --execute --only lab2_1`.

## Coding Style & Naming Conventions

Use four-space indentation, PEP 8 naming (`snake_case` functions and modules, `PascalCase` classes), type hints on public interfaces, and concise docstrings that explain behavior or tradeoffs. Keep shared algorithms in `ragcourse/`, not copied between notebooks. The `.ipynb` files are the source of truth for course content — edit them directly; there is no generation step. Preserve notebook naming and module numbering because `setup/build_notebooks.py` lists those paths explicitly. No formatter or linter is configured; match the surrounding style and keep imports grouped standard-library, third-party, then local.

## Testing Guidelines

Install `requirements-dev.txt`, then run `pytest` before submitting. The suite has two halves: unit tests over `ragcourse/` and the shipped corpus, and `tests/test_assignment_solutions.py`, which splices each assignment's own worked solutions into its exercise cells, executes the notebook, and fails unless every grader check passes. Use `pytest -m "not slow"` to skip the notebook-executing cases while iterating. `python setup/build_notebooks.py --execute` remains the full integration sweep.

Note that a green `--execute` run proves only that the notebooks do not raise: `Grader` records failures rather than raising, so an assignment with broken solutions still executes cleanly. That is what the solutions test exists to catch — if you add an exercise, add its solution block and update `EXPECTED_TOTALS` in `tests/assignment_solutions.py` alongside the README table.

Add deterministic checks near new shared logic when practical. Tests must not require Azure credentials, create paid resources, or depend on network availability; `tests/conftest.py` forces local mode before `ragcourse` is imported, and the corpus loader is called with `allow_download=False`.

That constraint means no automated test covers the Azure branches. `python setup/azure_smoke_test.py --yes` does, against real resources and real charges — run it by hand after changing `azure_search.py`, `embeddings.py` or `llm.py`, and after any Azure SDK version bump. Keep it out of `pytest`.

## Commit & Pull Request Guidelines

History currently contains only `Initial commit`, so no established commit convention exists. Use short, imperative subjects such as `Add hybrid retrieval exercise`. Pull requests should summarize the learner-visible change, list notebooks executed, link relevant issues, and include screenshots only for meaningful rendered-output changes. Do not commit notebook outputs, `.env`, credentials, virtual environments, or generated caches.

## Content Provenance & Security

Write explanations, exercises, and solutions in original language. Use public course syllabi only for topic alignment; do not copy official lesson text, notebooks, assessments, or solutions. Attribute external material in `THIRD_PARTY_NOTICES.md`. Keep secrets in the ignored `.env` file; `.env.example` documents every variable and must stay in step with `ragcourse/config.py`. Prefer `./setup/provision.sh --keyless`, which grants data-plane roles to the signed-in user instead of writing keys to disk. Azure provisioning is optional; if used, run `./setup/provision.sh --destroy` after testing to stop hourly Search charges.
