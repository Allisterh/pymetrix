"""EViews programs translated: the program's own values, function by function, each against what EViews's
documentation gives (worked out by hand in the comments), run both as the script and as steps; and loops whose
bounds are not whole numbers, which Python's range cannot count."""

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


@pytest.mark.parametrize("header", ["for !x = 0 to 1 step 0.25", "for !x = 0.5 to 2", "for !x = 1 to 2.5", "for !x = 1 to !h"])
def test_loops_over_numbers_that_are_not_whole_are_left_out(header):
    # range() counts whole numbers: 0.5 to 2 would run 0, 1, 2 (EViews: 0.5, 1.5) and a step of 0.25 would fail
    t = translate_program(f"!h = 5/2\n!t = 0\n{header}\n  !t = !t + 1\nnext\n")
    row = t.report.line(3)
    assert row.status == "left out" and "not whole" in row.reason
