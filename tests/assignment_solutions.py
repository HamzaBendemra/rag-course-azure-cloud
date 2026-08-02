"""Build a solved copy of a graded assignment from its own worked solutions.

Every assignment ships with TODO stubs for the learner and a "Solutions"
markdown cell containing the reference implementation of each exercise. Nothing
checks that those two halves still agree - the grader records failures instead
of raising, so a notebook whose solutions have gone stale still executes
cleanly and still prints a score nobody reads.

This module closes that gap. It reads the solutions out of the markdown,
splices them into the notebook, and hands back a notebook that must score full
marks. ``tests/test_assignment_solutions.py`` executes the result.

Two kinds of exercise are handled:

* **Code exercises** - ``### Exercise N`` followed by a ```python fence. The
  solution is *appended* to the cell that stubs the same top-level names rather
  than replacing it, because those cells often also define fixtures the
  solution does not repeat (``REFUSAL_PATTERNS`` and friends). Appending lets
  the reference implementation shadow the stub and leaves everything else
  intact.

* **Multiple choice** - ``qN_answer = None`` stubs. The expected letter is not
  in the solutions prose; it is the third argument of the grader's own
  ``check_equal`` call, so that is where it is read from.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

SOLUTION_BLOCK = re.compile(r"###\s*(?P<label>.+?)\n+```python\n(?P<code>.*?)```", re.DOTALL)
MCQ_STUB = re.compile(r"^(?P<name>q\d+_answer)\s*=\s*None", re.MULTILINE)
MCQ_KEY = re.compile(
    r"check_equal\(\s*[^,]+,\s*(?P<name>q\d+_answer)\s*,\s*[\"'](?P<letter>[a-z])[\"']"
)

# Points available to a fully solved assignment in local mode, mirrored in the
# README table. Pinning the total as well as the percentage means an exercise
# cannot silently disappear behind a still-passing 100%.
#
# The total is not a constant of the notebook: several exercises award their
# detailed checks only once the previous answer has the right shape, so an
# unsolved run reports a smaller denominator than a solved one (Module 1:
# 18.5 unsolved, 20.5 solved). These are the solved figures.
EXPECTED_TOTALS: Dict[str, float] = {
    "assignment1_graded": 20.5,
    "assignment2_graded": 23,
    "assignment3_graded": 20.5,
    "assignment4_graded": 22.5,
    "assignment5_graded": 22.5,
}


def _source(cell) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def top_level_names(code: str) -> Set[str]:
    """Module-level functions, classes and assignment targets.

    Uses the AST rather than a regex so that ``Rules:`` inside a prompt string
    is not mistaken for an assignment.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()

    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def find_solutions_cell(notebook: dict) -> str:
    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown" and "# Solutions" in _source(cell):
            return _source(cell)
    raise AssertionError("no '# Solutions' markdown cell found")


def extract_solution_blocks(notebook: dict) -> List[Tuple[str, str]]:
    """Return ``[(label, code), ...]`` from the solutions cell, in order."""
    blocks = [(m.group("label").strip(), m.group("code")) for m in SOLUTION_BLOCK.finditer(find_solutions_cell(notebook))]
    if not blocks:
        raise AssertionError("solutions cell contains no ```python blocks")
    return blocks


def extract_mcq_answers(notebook: dict) -> Dict[str, str]:
    """Map ``qN_answer`` to the letter the grader expects."""
    code = "\n".join(_source(c) for c in notebook["cells"] if c["cell_type"] == "code")
    stubs = {m.group("name") for m in MCQ_STUB.finditer(code)}
    keys = {m.group("name"): m.group("letter") for m in MCQ_KEY.finditer(code)}
    missing = sorted(stubs - keys.keys())
    if missing:
        raise AssertionError(f"multiple-choice stubs with no grader key: {missing}")
    return {name: keys[name] for name in stubs}


def _target_cell(notebook: dict, names: Set[str], label: str) -> int:
    """Index of the single code cell that stubs ``names``."""
    matches = [
        i
        for i, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code" and top_level_names(_source(cell)) & names
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"{label}: expected exactly one cell defining {sorted(names)}, found cells {matches}. "
            "The solution and the exercise cell have drifted apart."
        )
    return matches[0]


def _append_to_cell(notebook: dict, index: int, code: str, banner: str) -> None:
    cell = notebook["cells"][index]
    cell["source"] = _source(cell).rstrip() + f"\n\n# --- {banner} ---\n" + code.strip() + "\n"


def build_solved_notebook(notebook: dict) -> dict:
    """Return a copy of ``notebook`` with every exercise answered.

    Raises ``AssertionError`` if a solution cannot be matched to exactly one
    exercise cell, which is itself the failure worth catching.
    """
    import copy

    solved = copy.deepcopy(notebook)

    for label, code in extract_solution_blocks(solved):
        names = top_level_names(code)
        if not names:
            raise AssertionError(f"{label}: solution block defines no top-level names")
        _append_to_cell(solved, _target_cell(solved, names, label), code, f"solution: {label}")

    for name, letter in extract_mcq_answers(solved).items():
        index = _target_cell(solved, {name}, name)
        _append_to_cell(solved, index, f'{name} = "{letter}"', f"solution: {name}")

    # nbclient requires NotebookNode cells, not plain dicts.
    import nbformat

    solved["cells"].append(nbformat.v4.new_code_cell(_ASSERT_FULL_MARKS))
    return solved


# Appended as the final cell. Runs after the notebook's own grader.summary(),
# so a failure names the exact checks that regressed.
_ASSERT_FULL_MARKS = '''
# --- injected by tests/assignment_solutions.py ---
_failed = [r.name for r in grader.results if not r.passed]
assert grader.total > 0, "grader recorded no checks"
assert not _failed, f"worked solutions did not pass every check: {_failed}"
print(f"SOLVED_SCORE {grader.earned:g}/{grader.total:g}")
'''.lstrip()


def expected_total(path: Path) -> float:
    stem = path.stem
    if stem not in EXPECTED_TOTALS:
        raise AssertionError(f"no expected total recorded for {stem}")
    return EXPECTED_TOTALS[stem]
