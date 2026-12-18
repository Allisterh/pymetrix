"""Matrix expressions (``pymetrix.matrix_expr``): what the checker refuses, what runs, and the live preview.

A matrix step reruns on opening a project without its typed code being trusted, so the expression must compute and do
nothing else. Checked here:

- attributes are read by allowlist: modules other than NumPy's numerical ones, pandas tables, and every name each
  allowed kind of object has but the list leaves out (writing files, running code named in a string, reaching modules,
  changing values in place) are refused, when checked or as the expression runs; a name allowed for one kind of
  object is refused on another;
- only allowed functions and methods are called, NumPy's with numbers only, and no ``out=``;
- a project whose matrix step is refused opens untrusted with the step kept, not run, and nothing that reads it run;
- the documented expressions still give their values, and NumPy's numerical modules still work (``np.linalg``,
  ``np.polynomial.polynomial``), against a hand calculation;
- ``preview``: each reason an expression is not evaluated while typing, a decomposition's description, the shape and
  names of a matrix, and an evaluation's problem;
- ``evaluate(..., pair=True)``, ``expression_names`` and the parse errors for statements.
"""

from __future__ import annotations

import json
import re
import zipfile

import numpy as np
import pytest

from pymetrix import Matrix
from pymetrix.matrix_expr import ExpressionError, NotAllowed, check_expression, evaluate, expression_names, preview

A = Matrix([[2.0, 1.0], [1.0, 3.0]], rows=["a", "b"], cols=["a", "b"])


@pytest.mark.parametrize("text, name", [
    ("Matrix(np.f2py.os.listdir('.'))", "f2py"),
    ("Matrix(np.testing.assert_equal(1, 1))", "testing"),
    ("Matrix(np.polynomial.polyutils.functools.reduce(1, 2))", "polyutils"),
    ("Matrix(np.random.mtrand.rand(2, 2))", "mtrand"),
    ("Matrix(np.lib.npyio.os.getcwd())", "lib"),
    ("Matrix(np.ctypeslib.ctypes.CDLL('x'))", "ctypeslib"),
])
def test_modules_outside_numpys_numerical_ones_are_refused(text, name):
    with pytest.raises(NotAllowed, match=f"not allowed in a matrix expression: {name}"):
        check_expression(text, [])
    with pytest.raises(NotAllowed, match=f"not allowed in a matrix expression: {name}"):
        evaluate(text, {})
    assert f"not allowed in a matrix expression: {name}" in preview(text, {}).problem


@pytest.mark.parametrize("text", [
    "A.to_frame().eval('@np')", "A.to_frame().query('a > 0')", "A.to_frame().apply('to_csv', path_or_buf='f.csv')",
    "A.to_frame().agg('to_c' + 'sv', 'f.csv')", "A.to_frame().aggregate('sum')",
    "A.to_frame().transform('to_pickle', 'f.pkl')", "A.to_frame().to_html('f.html')", "A.to_frame().to_string('f.txt')",
    "A.to_frame().to_latex('f.tex')", "A.to_frame().to_markdown('f.md')", "A.to_frame().to_clipboard()",
])
def test_string_code_and_writers_are_refused(text, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(NotAllowed, match="not allowed in a matrix expression: to_frame"):  # no pandas table is reached
        evaluate(text, {"A": A})
    assert not list(tmp_path.iterdir())  # nothing was written


# names that each allowed kind of object does have but the allowlist leaves out: writing files, running code named in
# a string, reaching modules or Python's internals, changing the values in place, or turning to a table or text
NOT_ON_THE_LIST = {
    "A": ["to_frame", "to_dataset", "table", "to_latex", "plot", "save", "export", "from_frame", "_labels"],
    "Matrix": ["from_frame", "to_frame", "mro", "_labels", "save"],
    "A.values": ["tofile", "dump", "dumps", "tobytes", "ctypes", "base", "data", "flat", "sort", "fill", "put",
                 "itemset", "setflags", "resize", "view", "__array_interface__"],
    "A.values[0, 0]": ["tofile", "dump", "dumps", "tobytes", "base", "data", "flat", "view"],
    "A.svd()": ["count", "index", "_asdict", "_replace", "_make"],
    "np.random.default_rng(1)": ["bit_generator", "shuffle", "spawn", "bytes", "__setstate__"],
    "np": ["save", "savez", "savetxt", "load", "loadtxt", "genfromtxt", "fromfile", "fromregex", "memmap", "DataSource",
           "lib", "f2py", "testing", "ctypeslib", "char", "strings", "rec", "ma", "vectorize", "frompyfunc",
           "apply_along_axis", "piecewise", "fromfunction", "set_printoptions", "seterr", "info", "show_config",
           "copyto", "place", "putmask", "fill_diagonal", "object_", "dtype"],
    "np.linalg": ["linalg", "os"],
    "np.random": ["seed", "mtrand", "bit_generator", "Generator", "set_state", "SeedSequence"],
    "np.polynomial": ["polyutils", "Polynomial", "Chebyshev"],
}


@pytest.mark.parametrize("base, name", [(b, n) for b, names in NOT_ON_THE_LIST.items() for n in names])
def test_names_off_the_allowlist_are_refused_on_each_kind_of_object(base, name):
    from pymetrix import matrix_expr

    text = f"{base}.{name}"
    if name in matrix_expr._ANY_ATTRIBUTE:  # allowed for another kind of object (np.sort, an array's dtype)
        check_expression(text, ["A"])
    else:  # unknown to every allowed kind: refused before it runs
        with pytest.raises(NotAllowed, match="not allowed") as caught:
            check_expression(text, ["A"])
        assert name in str(caught.value)

    with pytest.raises(NotAllowed, match=f"not allowed in a matrix expression: {re.escape(name)}"):
        matrix_expr._attribute(matrix_expr._run(base, {"A": A}), name)  # and as it runs, by what the object is


@pytest.mark.parametrize("text, name", [
    ("A.values.T.sum.sum", "sum (of a _NumPyCall)"),  # a name allowed elsewhere, on an object not allowed
    ("Matrix(fit.T)", "T (of a Fit)"),
    ("Matrix(A.values.sum(fit))", "sum of a Fit"),
    ("Matrix(np.log(fit))", "log of a Fit"),
    ("Matrix(np.array([fit]))", "array of a list"),
    ("Matrix(A.values.astype('O').sum())", "astype giving an array of Python objects"),
    ("Matrix(np.array([1.0], dtype=np.float64).T.mean.T)", "T (of a _NumPyCall)"),
    ("Matrix.identity(2).values.T.real.dtype.T", "T (of a Float64DType"),
    ("Matrix(np.linalg.T)", "T (of numpy.linalg)"),
    ("Matrix(Matrix.inv(A))", "inv (of Matrix)"),
])
def test_names_allowed_for_one_kind_are_refused_on_another_and_numpy_takes_numbers_only(text, name):
    class Fit:
        params = None

        def log(self):
            raise AssertionError("called by NumPy")

    with pytest.raises(NotAllowed, match=f"not allowed in a matrix expression: {re.escape(name)}"):
        evaluate(text, {"A": A, "fit": Fit()})


@pytest.mark.parametrize("text, message", [
    ("fit(1)", "not allowed in a matrix expression: calling fit"),
    ("A.inv()()", "not allowed in a matrix expression: calling the result of an expression"),
    ("[np.log][0](A)", "not allowed in a matrix expression: calling the result of an expression"),
    ("np.log(A.values, out=A.values)", "not allowed in a matrix expression: out="),
])
def test_calls_other_than_allowed_functions_and_methods_are_refused(text, message):
    with pytest.raises(NotAllowed, match=re.escape(message)):
        check_expression(text, ["A", "fit"])


@pytest.mark.parametrize("text", [
    "Matrix(np.add(A.values, 1, A.values))", "Matrix(np.cumsum(A.values, 0, None, A.values))",
    "Matrix(A.values.T.sum(0, None, A.values[0]))", "Matrix(np.clip(A.values, 0, 1, A.values))",
])
def test_numpy_cannot_write_into_a_session_matrix(text):
    B = Matrix(A.values.copy(), A.rows, A.cols)
    with pytest.raises(ValueError, match="read-only"):
        evaluate(text, {"A": B})
    np.testing.assert_array_equal(B.values, A.values)


def test_builtins_keep_their_meaning_beside_an_object_of_the_same_name():
    assert check_expression("Matrix.identity(len(A.rows)) * abs(-2)", ["A", "abs", "Matrix"]) == {"A"}
    assert evaluate("Matrix.identity(len(A.rows)) * abs(-2)", {"A": A, "abs": "not called", "Matrix": None}).values[0, 0] == 2


def _project_with_a_step(tmp_path, original, edited, then=None):
    """A project saved with a matrix step ``M = original`` (and ``then`` after it), its file edited so the step's
    expression reads ``edited``."""
    from pymetrix.commands import DefineMatrix, Session
    from pymetrix.commands.project import save_project

    s = Session()
    s.run(DefineMatrix(original, name="M"))
    if then:
        s.run(DefineMatrix(then, name="N"))
    saved = save_project(s, tmp_path / "plain.pymx")
    with zipfile.ZipFile(saved) as z:
        items = {n: z.read(n) for n in z.namelist()}
    commands = items["commands.json"].decode().replace(original, edited)
    assert commands != items["commands.json"].decode()
    items["commands.json"] = commands.encode()
    path = tmp_path / "edited.pymx"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in items.items():
            z.writestr(name, data)
    return path, commands


@pytest.mark.parametrize("edited, name", [
    ("Matrix.identity(len([np.f2py.os.makedirs(MARKER)]) + 1)", "f2py"),
    ("Matrix.identity(len([np.lib.npyio.os.makedirs(MARKER)]) + 1)", "lib"),
    ("Matrix.identity(2).to_frame().to_csv(MARKER)", "to_frame"),
    ("Matrix(np.savetxt(MARKER, np.eye(2)))", "savetxt"),
    ("Matrix(np.eye(2).tofile(MARKER))", "tofile"),
])
def test_a_project_whose_matrix_step_is_refused_opens_untrusted_with_the_step_not_run(tmp_path, monkeypatch, edited, name):
    from pymetrix.commands.project import load_project, project_code

    monkeypatch.chdir(tmp_path)
    marker = tmp_path / "made_by_the_project"  # written with / so the path needs no escaping in the JSON edited below
    path, commands = _project_with_a_step(tmp_path, "Matrix.identity(2)", edited.replace("MARKER", repr(marker.as_posix())),
                                          then="M.T @ M")
    assert project_code(path).steps == ()  # a matrix step is not typed code: no trust is asked for
    assert "MARKER" not in json.dumps(json.loads(commands))
    session = load_project(path, trust=False)
    assert not marker.exists()
    refused = session.history[0]
    assert not refused.ok and refused.skipped
    assert f"not allowed in a matrix expression: {name}" in refused.error
    assert "M" not in session.objects and "N" not in session.objects  # the step that reads it is not run either
    assert not session.history[1].ok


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


def test_the_documented_expressions_still_evaluate_with_their_values():
    """The expressions the user guide, the help topic and the matrix window's actions show, against hand values."""
    from types import SimpleNamespace

    import pandas as pd

    params = SimpleNamespace(names=["const", "x"], values=np.array([1.0, 2.0]), cov=np.array([[4.0, 1.0], [1.0, 9.0]]))
    var = SimpleNamespace(coefs=np.array([[[0.5, 0.1], [0.0, 0.4]], [[0.2, 0.0], [0.1, 0.1]]]), variables=["gy", "gc"],
                          sigma=pd.DataFrame([[1.0, 0.5], [0.5, 2.0]], index=["gy", "gc"], columns=["gy", "gc"]))
    X = Matrix([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], cols=["const", "x"])
    y = Matrix([[1.0], [3.0], [5.0]], cols=["y"])
    objects = {"A": A, "X": X, "y": y, "fit": SimpleNamespace(params=params), "var": var}

    def run(text):
        return evaluate(text, objects)

    np.testing.assert_allclose(run("(X.T @ X).inv() @ X.T @ y").values, [[1.0], [2.0]], atol=1e-12)  # y = 1 + 2x exactly
    assert run("Matrix.cov(fit)").rows == ("const", "x") and run("Matrix.coef(fit)").values[1, 0] == 2.0
    np.testing.assert_allclose(run("Matrix.var_lag(var, 2)").values, [[0.2, 0.0], [0.1, 0.1]])
    L = run("Matrix.var_sigma(var).chol()").values
    np.testing.assert_allclose(L, [[1.0, 0.0], [0.5, np.sqrt(2.0 - 0.25)]])  # L11 = 1, L21 = 0.5, L22 = sqrt(2 - 0.5^2)
    np.testing.assert_allclose(run("A.chol(upper=True)").values, L_upper := np.linalg.cholesky(A.values).T)
    np.testing.assert_allclose(L_upper.T @ L_upper, A.values)
    np.testing.assert_allclose(run("A.inv()").values, np.array([[3, -1], [-1, 2]]) / 5)  # det 5, adjugate
    np.testing.assert_allclose(run("A.power(2)").values, [[5, 5], [5, 10]])
    np.testing.assert_allclose(run("A.power(-1) @ A").values, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(run("A.pinv() - A.inv()").values, 0, atol=1e-12)
    np.testing.assert_allclose(run("A.kron(Matrix.identity(2))").values, np.kron(A.values, np.eye(2)))
    np.testing.assert_allclose(run("A.T - A").values, 0)  # symmetric
    U, s, V = run("X.svd()")
    np.testing.assert_allclose((U @ s.diag() @ V.T).values, X.values, atol=1e-12)
    values, vectors = run("A.eig()")
    np.testing.assert_allclose(sorted(values.values.ravel()), [(5 - np.sqrt(5)) / 2, (5 + np.sqrt(5)) / 2])  # t^2 - 5t + 5
    Q, R = run("X.qr()")
    np.testing.assert_allclose((Q @ R).values, X.values, atol=1e-12)
    P, L2, U2 = run("A.lu()")
    np.testing.assert_allclose((P @ L2 @ U2).values, A.values, atol=1e-12)
    T, Q2 = run("A.schur()")
    np.testing.assert_allclose((Q2 @ T @ Q2.T).values, A.values, atol=1e-12)
    np.testing.assert_allclose(run("Matrix.lyapunov(A * 0.1, Matrix.identity(['a', 'b']))").values,
                               np.linalg.solve(np.eye(4) - np.kron(A.values * 0.1, A.values * 0.1), np.eye(2).ravel()).reshape(2, 2))
    K = run("Matrix.commutation(A.rows, A.cols)")
    B = Matrix([[1.0, 2.0], [3.0, 4.0]], rows=["a", "b"], cols=["a", "b"])
    np.testing.assert_allclose((K @ B.vec()).values, B.T.vec().values)
    np.testing.assert_allclose(run("Matrix.vcat(Matrix.hcat(A, A.named(cols=['c', 'd'])), "
                                   "Matrix.hcat(A, A.named(cols=['c', 'd'])).named(rows=['c', 'd']))").values,
                               np.block([[A.values, A.values], [A.values, A.values]]))
    np.testing.assert_allclose(run("Matrix.zeros(A.rows, A.cols).set(['a'], ['b'], 7)").values, [[0, 7], [0, 0]])
    np.testing.assert_allclose(run("np.log(A) + Matrix.identity(['a', 'b'])").values, np.log(A.values) + np.eye(2))
    np.testing.assert_allclose(run("A.sum(axis=0)").values, [[3.0, 4.0]])
    w, v = np.linalg.eigh(A.values)
    np.testing.assert_allclose(run("A.expm()").values, v @ np.diag(np.exp(w)) @ v.T, rtol=1e-12)  # by the eigenvectors
    np.testing.assert_allclose(run("A.sqrtm() @ A.sqrtm()").values, A.values, atol=1e-12)
    assert run("Matrix.identity(2) * A.det()").values[0, 0] == pytest.approx(5.0)
    assert run("Matrix.identity(2) * A.norm('fro') ** 2").values[0, 0] == pytest.approx(4 + 1 + 1 + 9)
    np.testing.assert_allclose(run("A.vech()").values.ravel(), [2.0, 1.0, 3.0])
    np.testing.assert_allclose(run("Matrix(np.linalg.solve(A.values, np.ones(2)))").values.ravel(), [2 / 5, 1 / 5])
    np.testing.assert_allclose(run("Matrix(np.kron(np.eye(2), A.values.T).sum(axis=1))").values.ravel(), [3, 4, 3, 4])
    np.testing.assert_allclose(run("Matrix(A.values.astype(float).reshape(4, 1).cumsum())").values.ravel(), [2, 3, 4, 7])
    np.testing.assert_allclose(run("Matrix(np.column_stack([np.ones(3), np.arange(3)]) * np.pi)").values,
                               np.column_stack([np.ones(3), np.arange(3)]) * np.pi)
    assert run("Matrix.identity(len(A.rows)) * max(abs(-3), round(2.6), int(1.9), sum([1, 1]))").values[1, 1] == 3
    assert run("A['a', 'b'] * Matrix.identity(1)").values[0, 0] == 1.0
