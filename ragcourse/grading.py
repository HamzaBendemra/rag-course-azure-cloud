"""Auto-grader for the graded assignments.

Usage inside an assignment notebook::

    grader = Grader("Module 2 - Assignment")
    grader.check("tokenizer lowercases", tokenize("HELLO") == ["hello"])
    grader.check_close("idf of a rare term", idf, 2.31, tol=0.01)
    grader.summary()

Checks never raise. A failing check prints a hint and keeps going, so one broken
exercise does not hide the rest of your results.
"""

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence


@dataclass
class CheckResult:
    name: str
    passed: bool
    points: float
    detail: str = ""


@dataclass
class Grader:
    title: str = "Assignment"
    results: List[CheckResult] = field(default_factory=list)
    verbose: bool = True

    # ------------------------------------------------------------------
    def _record(self, name: str, passed: bool, points: float, detail: str = "") -> bool:
        self.results.append(CheckResult(name, passed, points, detail))
        if self.verbose:
            mark = "PASS" if passed else "FAIL"
            line = f"  [{mark}] {name}"
            if not passed and detail:
                line += f"\n         -> {detail}"
            print(line)
        return passed

    # ------------------------------------------------------------------
    def check(self, name: str, condition: Any, points: float = 1.0, hint: str = "") -> bool:
        """Pass when ``condition`` is truthy."""
        try:
            passed = bool(condition)
        except Exception as exc:
            return self._record(name, False, points, f"raised {type(exc).__name__}: {exc}")
        return self._record(name, passed, points, "" if passed else (hint or "condition was falsy"))

    def check_equal(self, name: str, actual: Any, expected: Any, points: float = 1.0, hint: str = "") -> bool:
        passed = actual == expected
        detail = "" if passed else f"expected {expected!r}, got {actual!r}. {hint}".strip()
        return self._record(name, passed, points, detail)

    def check_close(
        self, name: str, actual: Any, expected: float, tol: float = 1e-6,
        points: float = 1.0, hint: str = "",
    ) -> bool:
        try:
            passed = math.isfinite(float(actual)) and abs(float(actual) - expected) <= tol
        except (TypeError, ValueError):
            return self._record(name, False, points, f"{actual!r} is not a number. {hint}".strip())
        detail = "" if passed else f"expected {expected} +/- {tol}, got {actual}. {hint}".strip()
        return self._record(name, passed, points, detail)

    def check_in_range(
        self, name: str, actual: Any, low: float, high: float,
        points: float = 1.0, hint: str = "",
    ) -> bool:
        try:
            passed = low <= float(actual) <= high
        except (TypeError, ValueError):
            return self._record(name, False, points, f"{actual!r} is not a number. {hint}".strip())
        detail = "" if passed else f"expected a value in [{low}, {high}], got {actual}. {hint}".strip()
        return self._record(name, passed, points, detail)

    def check_type(self, name: str, value: Any, expected_type, points: float = 1.0) -> bool:
        passed = isinstance(value, expected_type)
        detail = "" if passed else f"expected {expected_type}, got {type(value)}"
        return self._record(name, passed, points, detail)

    def check_raises(self, name: str, fn: Callable, exc_type=Exception, points: float = 1.0) -> bool:
        try:
            fn()
        except exc_type:
            return self._record(name, True, points)
        except Exception as exc:
            return self._record(name, False, points, f"raised {type(exc).__name__}, expected {exc_type.__name__}")
        return self._record(name, False, points, f"did not raise {exc_type.__name__}")

    def check_no_error(self, name: str, fn: Callable, points: float = 1.0) -> bool:
        try:
            fn()
            return self._record(name, True, points)
        except Exception as exc:
            return self._record(name, False, points, f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=1)}")

    def check_contains_all(
        self, name: str, haystack: Sequence, needles: Sequence, points: float = 1.0, hint: str = "",
    ) -> bool:
        missing = [n for n in needles if n not in haystack]
        passed = not missing
        detail = "" if passed else f"missing: {missing}. {hint}".strip()
        return self._record(name, passed, points, detail)

    def check_not_implemented(self, name: str, value: Any, points: float = 1.0) -> bool:
        """Fail clearly when a TODO was left untouched."""
        passed = value is not None and value is not Ellipsis
        return self._record(name, passed, points,
                            "" if passed else "still set to None/... - complete the TODO above")

    # ------------------------------------------------------------------
    @property
    def earned(self) -> float:
        return sum(r.points for r in self.results if r.passed)

    @property
    def total(self) -> float:
        return sum(r.points for r in self.results)

    def summary(self, pass_mark: float = 0.8) -> float:
        pct = (self.earned / self.total) if self.total else 0.0
        bar_width = 40
        filled = int(round(pct * bar_width))
        print()
        print("=" * 62)
        print(f"  {self.title}")
        print("=" * 62)
        failed = [r for r in self.results if not r.passed]
        if failed:
            print(f"  {len(failed)} check(s) still failing:")
            for r in failed:
                print(f"    - {r.name}")
            print()
        print(f"  [{'#' * filled}{'.' * (bar_width - filled)}]  {pct:.0%}")
        print(f"  Score: {self.earned:g} / {self.total:g} points")
        verdict = "PASSED" if pct >= pass_mark else f"NOT YET PASSING (need {pass_mark:.0%})"
        print(f"  Status: {verdict}")
        print("=" * 62)
        return pct
