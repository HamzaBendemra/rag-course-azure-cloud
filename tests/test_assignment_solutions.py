"""Execute every graded assignment with its own worked solutions.

This is the test the README's verification table depends on. Without it,
`build_notebooks.py --execute` proves only that the assignments do not crash
with every answer left as ``None`` - the grader never raises, so a broken
solution is invisible.

Slow by nature (each case boots a kernel and runs a whole notebook), so it is
marked ``slow`` and can be skipped during quick iteration:

    pytest -m "not slow"
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from assignment_solutions import (
    EXPECTED_TOTALS,
    build_solved_notebook,
    expected_total,
    extract_mcq_answers,
    extract_solution_blocks,
)

ASSIGNMENTS = sorted(
    (Path(__file__).resolve().parent.parent).glob("module*/assignment*_graded.ipynb")
)
SCORE_LINE = re.compile(r"SOLVED_SCORE (?P<earned>[\d.]+)/(?P<total>[\d.]+)")


def _id(path: Path) -> str:
    return path.stem


def test_every_assignment_is_covered():
    """A new module must not silently escape the verification table."""
    assert [p.stem for p in ASSIGNMENTS] == sorted(EXPECTED_TOTALS), (
        "assignments on disk do not match EXPECTED_TOTALS in assignment_solutions.py"
    )


@pytest.mark.parametrize("path", ASSIGNMENTS, ids=_id)
def test_solutions_map_onto_exercises(path: Path):
    """Cheap structural check: every solution splices into exactly one cell.

    Runs no kernel, so it fails fast and with a clear message when an exercise
    is renamed or a solution block is left behind.
    """
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    blocks = extract_solution_blocks(notebook)
    assert len(blocks) >= 6, f"{path.stem} has only {len(blocks)} solution blocks"
    assert extract_mcq_answers(notebook), f"{path.stem} has no multiple-choice answers"
    build_solved_notebook(notebook)  # raises if anything fails to map


@pytest.mark.slow
@pytest.mark.parametrize("path", ASSIGNMENTS, ids=_id)
def test_worked_solutions_score_full_marks(path: Path, capsys):
    import nbformat
    from nbclient import NotebookClient

    notebook = nbformat.read(path, as_version=4)
    solved = build_solved_notebook(notebook)

    client = NotebookClient(
        solved,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    )
    client.execute()

    printed = "\n".join(
        output.get("text", "")
        for cell in solved["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )
    match = SCORE_LINE.search(printed)
    assert match, "the injected assertion cell produced no score line"

    earned = float(match.group("earned"))
    total = float(match.group("total"))
    assert earned == total
    assert total == expected_total(path), (
        f"{path.stem} is worth {total:g} points but the README table says "
        f"{expected_total(path):g}. Update EXPECTED_TOTALS and the README together."
    )
