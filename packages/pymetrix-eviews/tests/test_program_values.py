"""EViews programs translated: the program's own values, function by function, each against what EViews's
documentation gives (worked out by hand in the comments), run both as the script and as steps; loops stepped as
EViews steps them (bounds that are not whole numbers, the control variable after the loop); and division by zero."""

import pytest

from pymetrix_eviews import translate_program


def _values(program: str) -> dict:
    t = translate_program(program)
    assert t.report.counts()["error"] == 0 and t.report.counts()["left out"] == 0, [r.reason for r in t.report]
    namespace: dict = {}
    exec(compile(t.script, "<script>", "exec"), namespace)
    out = t.run()
    for k, v in out.items():
        if k != "session":
            assert namespace[k] == v, (k, namespace[k], v)
    return out


@pytest.mark.parametrize("expression, value", [
    ('@lower("AbC")', "abc"), ('@upper("AbC")', "ABC"),
    ('@trim("  a b  ")', "a b"), ('@ltrim("  a ")', "a "), ('@rtrim(" a  ")', " a"),
    ('@left("abcdef", 2)', "ab"), ('@left("abc", 0)', ""), ('@left("abc", 9)', "abc"),
    ('@right("abcdef", 2)', "ef"), ('@right("abc", 0)', ""), ('@right("abc", 9)', "abc"),
    ('@mid("abcdef", 2, 3)', "bcd"), ('@mid("abcdef", 4)', "def"),  # 1-based: from the 2nd, 3 characters
    ('@replace("a-b-c", "-", "+")', "a+b+c"),
    ('@word("x y z", 2)', "y"),
    ('@str(3)', "3"),
])
def test_string_functions(expression, value):
    assert _values(f"%r = {expression}\n")["r"] == value


@pytest.mark.parametrize("expression, value", [
    ('@len("abcd")', 4), ('@length("")', 0),
    ('@instr("abcabc", "ca")', 3), ('@instr("abc", "z")', 0),  # the 1-based position, 0 when it is not there
    ('@wcount("x  y z")', 3), ('@wfind("x y z", "z")', 3), ('@wfind("x y z", "Z")', 0), ('@wfindnc("x y z", "Z")', 3),
    ('@val("2.5") * 2', 5.0),
    ("@abs(-3)", 3), ("@sqrt(16)", 4.0),
    ("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("2 ^ 3", 8), ("10 / 4", 2.5),
])
def test_numbers(expression, value):
    assert _values(f"!r = {expression}\n")["r"] == value


@pytest.mark.parametrize("condition, holds", [
    ("@floor(2.7) = 2", True), ("@floor(-2.2) = -3", True), ("@ceiling(2.2) = 3", True), ("@ceiling(-2.7) = -2", True),
    ("1 = 1 and 2 <> 3", True), ("not 1 > 2", True), ("1 > 2 or 2 > 3", False), ("not (1 < 2 and 3 < 2)", True),
    ('"ab" = "a" + "b"', True), ("@len(@left(\"abc\", 0)) = 0", True),
])
def test_conditions(condition, holds):
    out = _values(f"if {condition} then\n  %r = \"yes\"\nelse\n  %r = \"no\"\nendif\n")
    assert out["r"] == ("yes" if holds else "no")


@pytest.mark.parametrize("header, iterations", [
    ("for !i = 1 to 3", [1, 2, 3]),
    ("for !i = 3 to 1", []),  # EViews skips a loop whose start is past its end
    ("for !i = 1 to 7 step 3", [1, 4, 7]),
    ("for !i = 6 to 1 step -2", [6, 4, 2]),
    ("for !i = 1 to !n", [1, 2]),  # !n = 4/2, a whole number
    ("for !i = !n to 2 * !n step !n", [2, 4]),
])
def test_loop_bounds(header, iterations):
    out = _values(f"!n = 4/2\n!seen = 0\n{header}\n  !seen = !seen * 10 + !i\nnext\n")
    expected = 0
    for i in iterations:
        expected = expected * 10 + i
    assert out["seen"] == expected


@pytest.mark.parametrize("header, values, after", [
    ("for !x = 0 to 1 step 0.25", [0, 0.25, 0.5, 0.75, 1], 1.25),
    ("for !x = 0.5 to 2", [0.5, 1.5], 2.5),  # EViews: 0.5, then 1.5; 2.5 is past the end
    ("for !x = 1 to 2.5", [1, 2], 3),
    ("for !x = 1 to !h", [1, 2], 3),  # !h = 5/2
    ("for !x = !h to 1 step -0.5", [2.5, 2, 1.5, 1], 0.5),
    ("for !x = 0 to 0.3 step 0.1", [0, 0.1, 0.2, 0.3], 0.4),  # start + k*step: no drift to 0.30000000000000004 > 0.3
    ("for !x = 2.5 to 1", [], 2.5),  # zero passes: the start value
])
def test_loops_over_numbers_that_are_not_whole_step_as_eviews(header, values, after):
    # EViews (Command and Programming Reference, "Control of Execution"): the body runs with the start value unless it
    # is past the end; the variable then grows by the step, and the loop stops once it is past the end
    out = _values(f"!h = 5/2\n!t = 0\n!n = 0\n{header}\n  !t = !t + !x\n  !n = !n + 1\nnext\n!r = !x\n")
    assert out["n"] == len(values) and out["t"] == pytest.approx(sum(values), abs=1e-12)
    assert out["r"] == pytest.approx(after, abs=1e-12)


@pytest.mark.parametrize("header, after", [
    ("for !i = 1 to 3", 4), ("for !i = 3 to 1", 3), ("for !i = 1 to 7 step 3", 10), ("for !i = 6 to 1 step -2", 0),
    ("for !i = 1 to !n", 3), ("for !i = 5 to !n", 5),
])
def test_the_control_variable_after_the_loop(header, after):
    # one step past the last value, or the start value when the loop runs zero times
    out = _values(f"!n = 4/2\n!i = 99\n{header}\n  !s = 1\nnext\n!r = !i\n")
    assert out["r"] == after and type(out["r"]) is int  # whole numbers stay whole (x{!i} is x3, not x3.0)


def test_exitloop_leaves_the_control_variable_where_it_was():
    out = _values("for !i = 1 to 10\n  if !i = 4 then\n    exitloop\n  endif\nnext\n!r = !i\n")
    assert out["r"] == 4
    out = _values("for !x = 0.5 to 10\n  if !x > 2 then\n    exitloop\n  endif\nnext\n!r = !x\n")
    assert out["r"] == 2.5


def test_the_translated_loop_reads_plainly():
    t = translate_program("!t = 0\nfor !i = 1 to 3\n  !t = !t + !i\nnext\n")
    assert "for i in range(1, 4):" in t.script and "i = 4  # as EViews leaves it after the loop" in t.script
    t = translate_program("!t = 0\nfor !x = 0.5 to 2\n  !t = !t + !x\nnext\n")
    assert "x_steps = eviews_loops.Steps(0.5, 2)\nfor x in x_steps:" in t.script and "x = x_steps.after" in t.script
    assert "import pymetrix_eviews.loops as eviews_loops" in t.script
    assert t.report.line(2).status == "translated"


def _counting(n):
    return ("subroutine count(scalar n)\n  !t = 0\n  for !x = 1 to n\n    !t = !t + !x\n  next\n  !total = !t\n"
            "  !last = !x\nendsub\n"
            f"call count({n})\n")


def test_loop_bounds_known_only_when_the_program_runs():
    # a subroutine's argument: not known when the loop is translated, so Steps counts it as it runs, where int() would
    # have cut 2.5 to 2 (and 0.5 to 2 would have run 0, 1, 2 where EViews runs 0.5, 1.5)
    t = translate_program(_counting(3))
    assert "eviews_loops.Steps(1, n)" in t.script and t.report.line(3).status == "translated"
    out = _values(_counting(3))
    assert (out["total"], out["last"]) == (6, 4)
    out = _values(_counting(2.5))
    assert (out["total"], out["last"]) == (3, 3)


def test_a_zero_step_is_refused():
    from pymetrix.errors import SpecificationError
    from pymetrix_eviews.loops import Steps

    assert translate_program("for !i = 1 to 3 step 0\nnext\n").report.line(1).status == "error"
    with pytest.raises(SpecificationError, match="step is 0"):
        Steps(1, 3, 0)
    with pytest.raises(SpecificationError, match="not NA"):
        Steps(1, float("nan"))


def test_a_division_by_zero_gives_na_as_in_eviews():
    import numpy as np

    program = ("wfcreate a 2001 2006\nseries x = @obsnum\nseries q = x/(x > 3)\nseries z = (x - 1)/(x - 1)\n"
               "series h = x/2\n!m = @sum(1/(x - 2))\n")
    t = translate_program(program)
    assert 'q="iif((x > 3) == 0, na, x/(x > 3))"' in t.script  # readable: NA where the divisor is 0
    assert 'h="x/2"' in t.script  # a divisor that is a nonzero number stays as it is
    assert "EViews gives NA" not in " ".join(r.reason for r in t.report)
    out = _values(program)
    frame = out["session"]["untitled"].frame
    nan = np.nan
    np.testing.assert_array_equal(frame["q"], [nan, nan, nan, 4, 5, 6])  # x > 3 is 0 for 1, 2, 3: NA, as EViews
    np.testing.assert_array_equal(frame["z"], [nan, 1, 1, 1, 1, 1])  # 0/0: NA
    assert out["m"] == pytest.approx(-1 + 1 + 1 / 2 + 1 / 3 + 1 / 4)  # 1/(x - 2) for x = 1..6; @sum skips the NA at x = 2


def test_pymetrix_expressions_keep_their_own_division():
    import numpy as np
    import pandas as pd
    from pymetrix import Dataset

    data = Dataset.from_frame(pd.DataFrame({"x": [0.0, 1.0]}, index=pd.period_range("2001", periods=2, freq="Y")))
    with np.errstate(divide="ignore"):
        assert np.isinf(data.eval("1/x").iloc[0])  # unchanged: the translator writes iif(), the language is the same


def test_an_estimated_equation_still_says_how_zero_divisors_differ():
    t = translate_program("wfcreate a 2001 2010\nseries x = @obsnum\nseries y = x + 1\nequation eq.ls y/x c x\n")
    reasons = " ".join(r.reason for r in t.report)
    assert "EViews gives NA" in reasons
