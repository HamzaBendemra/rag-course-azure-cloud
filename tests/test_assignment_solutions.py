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


def _execute(notebook, path: Path):
    from nbclient import NotebookClient

    NotebookClient(
        notebook,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
        allow_errors=False,
    ).execute()
    return "\n".join(
        output.get("text", "")
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream"
    )


@pytest.mark.slow
@pytest.mark.parametrize("path", ASSIGNMENTS, ids=_id)
def test_grader_total_does_not_depend_on_the_answers(path: Path):
    """The denominator must be fixed, or the pass mark means different things.

    Exercises guard their detailed checks behind `if isinstance(result, ...)`
    and mirror them in an `else` branch that records the same names at zero.
    Keeping the two halves in step is manual, and it has drifted before: a
    missing `else` silently shrank Module 1 from 20.5 points to 18.5, so a
    learner who skipped that exercise was scored out of a smaller total than
    one who attempted it.
    """
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    notebook["cells"].append(nbformat.v4.new_code_cell("print(f'UNSOLVED_TOTAL {grader.total:g}')"))
    printed = _execute(notebook, path)

    match = re.search(r"UNSOLVED_TOTAL ([\d.]+)", printed)
    assert match, "no total reported"
    assert float(match.group(1)) == expected_total(path), (
        f"{path.stem} is scored out of {match.group(1)} when unsolved but "
        f"{expected_total(path):g} when solved. Every guarded check needs an "
        "else branch recording the same name and points."
    )


@pytest.mark.slow
@pytest.mark.parametrize("path", ASSIGNMENTS, ids=_id)
def test_worked_solutions_score_full_marks(path: Path):
    import nbformat

    notebook = nbformat.read(path, as_version=4)
    solved = build_solved_notebook(notebook)
    printed = _execute(solved, path)

    match = SCORE_LINE.search(printed)
    assert match, "the injected assertion cell produced no score line"

    earned = float(match.group("earned"))
    total = float(match.group("total"))
    assert earned == total
    assert total == expected_total(path), (
        f"{path.stem} is worth {total:g} points but the README table says "
        f"{expected_total(path):g}. Update EXPECTED_TOTALS and the README together."
    )
