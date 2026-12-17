"""Matrix expressions (``pymetrix.matrix_expr``): what the checker refuses, what runs, and the live preview.

A matrix step reruns on opening a project without its typed code being trusted, so the expression must compute and do
nothing else. Checked here:

- reaching a module other than NumPy's numerical ones is refused as the expression runs (``np.f2py.os``), so a project
  whose matrix step was edited to call the operating system runs nothing when it is opened untrusted;
- methods that run code named in a string (pandas' ``eval``, ``query``, ``apply``, ``agg``) and the pandas writers not
  named before (``to_html``, ``to_string``, ...) are refused when checked;
- NumPy's numerical modules still work (``np.linalg``, ``np.polynomial.polynomial``), with values against a hand
  calculation;
- ``preview``: each reason an expression is not evaluated while typing, a decomposition's description, the shape and
  names of a matrix, and an evaluation's problem;
- ``evaluate(..., pair=True)``, ``expression_names`` and the parse errors for statements.
"""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from pymetrix import Matrix
from pymetrix.matrix_expr import ExpressionError, check_expression, evaluate, expression_names, preview

A = Matrix([[2.0, 1.0], [1.0, 3.0]], rows=["a", "b"], cols=["a", "b"])


@pytest.mark.parametrize("text, message", [
    ("Matrix(np.f2py.os.listdir('.'))", "f2py is the module numpy.f2py"),
    ("Matrix(np.testing.assert_equal(1, 1))", "testing is the module numpy.testing"),
    ("Matrix(np.polynomial.polyutils.functools.reduce(1, 2))", "functools is the module functools"),
    ("Matrix(np.random.mtrand.rand(2, 2))", "mtrand is the module numpy.random.mtrand"),
])
def test_modules_outside_numpys_numerical_ones_are_refused_as_it_runs(text, message):
    check_expression(text, [])  # nothing to see before it runs: the module is what an attribute gives
    with pytest.raises(ExpressionError, match=message):
        evaluate(text, {})
    assert message in preview(text, {}).problem


@pytest.mark.parametrize("text, message", [
    ("A.to_frame().eval('@np')", "eval runs code named in a string"),
    ("A.to_frame().query('a > 0')", "query runs code named in a string"),
    ("A.to_frame().apply('to_csv', path_or_buf='f.csv')", "apply runs code named in a string"),
    ("A.to_frame().agg('to_c' + 'sv', 'f.csv')", "agg runs code named in a string"),
    ("A.to_frame().aggregate('sum')", "aggregate runs code named in a string"),
    ("A.to_frame().transform('to_pickle', 'f.pkl')", "transform runs code named in a string"),
    ("A.to_frame().to_html('f.html')", "to_html reads or writes files"),
    ("A.to_frame().to_string('f.txt')", "to_string reads or writes files"),
    ("A.to_frame().to_latex('f.tex')", "to_latex reads or writes files"),
    ("A.to_frame().to_markdown('f.md')", "to_markdown reads or writes files"),
    ("A.to_frame().to_clipboard()", "to_clipboard reads or writes files"),
])
def test_string_code_and_writers_are_refused(text, message, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ExpressionError, match=message):
        evaluate(text, {"A": A})
    assert not list(tmp_path.iterdir())  # nothing was written


def test_a_project_whose_matrix_step_reaches_the_os_runs_nothing_untrusted(tmp_path, monkeypatch):
    from pymetrix.commands import DefineMatrix, Session
    from pymetrix.commands.project import load_project, project_code, save_project

    monkeypatch.chdir(tmp_path)
    s = Session()
    s.run(DefineMatrix("Matrix.identity(2)", name="M"))
    saved = save_project(s, tmp_path / "plain.pymx")
    with zipfile.ZipFile(saved) as z:
        items = {n: z.read(n) for n in z.namelist()}
    marker = tmp_path / "made_by_the_project"
    commands = items["commands.json"].decode().replace(
        "Matrix.identity(2)", f"Matrix.identity(len([np.f2py.os.makedirs({str(marker)!r})]) + 1)")
    assert commands != items["commands.json"].decode()
    items["commands.json"] = commands.encode()
    edited = tmp_path / "edited.pymx"
    with zipfile.ZipFile(edited, "w") as z:
        for name, data in items.items():
            z.writestr(name, data)
    assert project_code(edited).steps == ()  # a matrix step is not typed code: no trust is asked for
    assert "makedirs" in json.dumps(json.loads(commands))
    with pytest.raises(ExpressionError, match="the module numpy.f2py"):
        load_project(edited, trust=False)
    assert not marker.exists()


def test_numpys_numerical_modules_still_work():
    inv = evaluate("Matrix(np.linalg.inv(A.values))", {"A": A})
    np.testing.assert_allclose(inv.values, np.array([[3, -1], [-1, 2]]) / 5, rtol=1e-14)  # 1/det * adjugate, det = 5
    vander = evaluate("Matrix(np.polynomial.polynomial.polyvander(np.array([2.0, 3.0]), 2))")
    np.testing.assert_array_equal(vander.values, [[1, 2, 4], [1, 3, 9]])
    rng = evaluate("Matrix(np.random.default_rng(1).standard_normal((2, 2)))")
    np.testing.assert_array_equal(rng.values, np.random.default_rng(1).standard_normal((2, 2)))
    assert evaluate("Matrix(np.emath.sqrt(np.array([[-4.0]])))").values[0, 0] == 2j


@pytest.mark.parametrize("text, reason", [
    ("Matrix.identity(2000)", "it writes a number above 1,000"),
    ("Matrix(np.ones((999, 999, 2)))", "it may make a large array"),
    ("2**40 * A", "it computes with numbers alone"),
    ("B.kron(B)", "kron of matrices this large"),
    ("Big.T", "the objects it uses hold 40,401 numbers"),
])
def test_preview_says_why_it_did_not_evaluate(text, reason):
    objects = {"A": A, "B": Matrix(np.ones((60, 60))), "Big": Matrix(np.ones((201, 201)))}
    found = preview(text, objects)
    assert found.ok and found.skipped == f"not evaluated while typing: {reason}" and found.shape is None


def test_preview_describes_what_it_gives():
    m = preview("A.chol(upper=True)", {"A": A})
    assert m.ok and (m.what, m.shape, m.rows, m.cols) == ("a 2 x 2 matrix", (2, 2), ("a", "b"), ("a", "b"))
    assert preview("A.svd()", {"A": A}).what == "a decomposition: SVD (U, s, V)"
    assert preview("(-A).chol()", {"A": A}).problem == "the matrix is not positive definite: it has no Cholesky factor"
    assert preview("A.det()", {"A": A}).problem.startswith("the expression gives a number, not a matrix")
    assert preview("A.T", {"A": A}, evaluate_it=False).skipped == "not evaluated"
    assert preview("Ax.T", {"A": A}).problem == "no object named 'Ax' (did you mean A?)"


def test_evaluate_pairs_and_names():
    x, y = evaluate("(A, A.T)", {"A": A}, pair=True)
    assert isinstance(x, Matrix) and isinstance(y, Matrix)
    with pytest.raises(ExpressionError, match="should give two matrices"):
        evaluate("A", {"A": A}, pair=True)
    with pytest.raises(ExpressionError, match="gives a list, not a matrix"):
        evaluate("[A]", {"A": A})
    assert expression_names("(X.T @ X).inv() @ np.ones(2)") == {"X", "np"}
    assert expression_names("X +") == set()


@pytest.mark.parametrize("text, message", [
    ("for a in A: pass", "for statements are not allowed"),
    ("A += 1", "without 'name ='"),
    ("from os import path", "imports are not allowed"),
    ("A[0, 0] < 1", "a comparison is not allowed"),
    ("b'x'", "bytes values are not allowed"),
    ("{A: 1}", "a dictionary is not allowed"),
])
def test_statements_and_constructs_are_named(text, message):
    with pytest.raises(ExpressionError, match=message):
        check_expression(text, ["A"])
