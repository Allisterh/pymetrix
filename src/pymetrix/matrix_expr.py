"""Matrix expressions: the code a matrix step records, checked before it runs.

The app's matrix dialogs and the actions of a matrix window record one step each, ``name = <expression>``, in the
package's own syntax::

    b = (X.T @ X).inv() @ X.T @ y
    V = Matrix.cov(fit)
    R = V.chol(upper=True)
    K = A.kron(Matrix.identity(3))

The expression may use ``Matrix``, ``np`` (NumPy), a few harmless built-ins (``abs``, ``min``, ``max``, ``round``,
``len``, ``float``, ``int``, ``range``, ``sum``) and the session's objects by name. Before it runs it is parsed and
checked: it must be one Python expression made of names, attribute access, calls, operators, indexing and literals.
Imports, ``lambda``, comprehensions, assignments, attributes starting with an underscore (``__class__``) and built-ins
other than those are refused with a message saying which.

Attributes are allowed by list, not refused by list: an attribute is read only when it is named for what the object
is, NumPy's numerical modules (``np``, ``np.linalg``, ``np.fft``, ...) with their numerical functions, ``Matrix`` with
the functions that make a matrix, and a matrix, a decomposition, a NumPy array or number, or a random generator with
their numerical attributes and methods. Anything else is refused, ``not allowed in a matrix expression: name``: by the
check when no allowed object has that name, else as the expression runs. Only those functions and methods, ``Matrix``
and the built-ins are called, and NumPy's are given numbers only (matrices, arrays, numbers and text). So a project
holding matrix steps rebuilds them on opening without the trust that typed code needs: the expression can compute, and
nothing else; a step that is refused (``NotAllowed``) is kept, not run, and the project still opens.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import threading
import types
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from ._api import api
from .errors import SpecificationError
from .matrix import LU, QR, QZ, SVD, Eig, Matrix, Schur

__all__ = ["ALLOWED_BUILTINS", "ExpressionError", "ExpressionPreview", "MATRIX_ATTRIBUTES", "MATRIX_EXPRESSION", "NotAllowed",
           "check_expression", "evaluate", "expression_names", "preview"]

MATRIX_EXPRESSION = "pymetrix:matrix.expression"

ALLOWED_BUILTINS: dict[str, Any] = {"abs": abs, "min": min, "max": max, "round": round, "len": len, "float": float,
                                    "int": int, "range": range, "sum": sum}
GIVEN = ("Matrix", "np")  # always there, as in a script (from pymetrix import *; import numpy as np)
_RESERVED = set(GIVEN) | set(ALLOWED_BUILTINS)

_FORBIDDEN_NAMES = {"exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr", "hasattr", "globals",
                    "locals", "vars", "dir", "input", "breakpoint", "exit", "quit", "help", "type", "object", "super",
                    "memoryview", "classmethod", "staticmethod", "property", "print", "__builtins__"}
_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.MatMult, ast.Pow, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd)
_ALLOWED = (ast.Expression, ast.Name, ast.Load, ast.Attribute, ast.Call, ast.keyword, ast.BinOp, ast.UnaryOp,
            ast.Constant, ast.List, ast.Tuple, ast.Subscript, ast.Slice, *_OPERATORS)
_WORDS = {ast.Lambda: "lambda", ast.ListComp: "a comprehension", ast.SetComp: "a comprehension",
          ast.DictComp: "a comprehension", ast.GeneratorExp: "a comprehension", ast.NamedExpr: "an assignment (:=)",
          ast.IfExp: "if ... else", ast.Compare: "a comparison", ast.BoolOp: "and / or", ast.Dict: "a dictionary",
          ast.Set: "a set", ast.Starred: "* unpacking", ast.JoinedStr: "an f-string", ast.Await: "await",
          ast.Yield: "yield", ast.YieldFrom: "yield"}
DECOMPOSITIONS = (SVD, QR, LU, Eig, Schur, QZ)
# What an expression may reach by attribute, by allowlist: anything not named here is refused ("not allowed in a matrix
# expression: name"), when checked if no allowed object has that name, else as the expression runs, by what the object
# is. NumPy's functions are named for each module; the other objects' attributes for each type. A NumPy function (or
# a method of an array or a random generator) is also given numbers only: matrices, arrays of numbers, numbers, text
# and lists or tuples of these, and gives numbers back (not an array of Python objects, whose elements' methods
# NumPy would call by name).
_NUMPY = frozenset("""
    abs absolute add all allclose amax amin angle any arange arccos arccosh arcsin arcsinh arctan arctan2 arctanh argmax
    argmin argsort around array array_equal asarray atleast_1d atleast_2d average block broadcast_to cbrt ceil clip
    column_stack complex128 concatenate conj conjugate corrcoef cos cosh count_nonzero cov cross cumprod cumsum deg2rad
    degrees diag diag_indices diagflat diagonal diff divide dot e einsum empty_like equal exp exp2 expand_dims expm1 eye
    fabs flip fliplr flipud float64 floor floor_divide fmax fmin full full_like geomspace greater greater_equal hstack
    hypot identity imag inf inner int64 isclose iscomplex isfinite isinf isnan isreal kron less less_equal linspace log
    log10 log1p log2 logaddexp logical_and logical_not logical_or logspace matmul max maximum mean median meshgrid min
    minimum mod moveaxis multiply nan nan_to_num nanmax nanmean nanmedian nanmin nanpercentile nanquantile nanstd nansum
    nanvar ndim negative newaxis not_equal ones ones_like outer percentile pi positive power prod ptp quantile rad2deg
    radians ravel real real_if_close reciprocal remainder repeat reshape rint roll rot90 round shape sign sin sinh size
    sort sqrt square squeeze stack std subtract sum swapaxes take tan tanh tensordot tile trace transpose trapezoid tri
    tril tril_indices triu triu_indices true_divide trunc unique vander var vdot vstack where zeros zeros_like
    linalg random fft emath polynomial
""".split())
_LINALG = frozenset("""cholesky cond det eig eigh eigvals eigvalsh inv lstsq matrix_power matrix_rank multi_dot norm pinv qr
    slogdet solve svd tensorinv tensorsolve""".split())
_FFT = frozenset("fft ifft fft2 ifft2 fftn ifftn rfft irfft fftfreq rfftfreq fftshift ifftshift".split())
_EMATH = frozenset("sqrt log log2 log10 logn power arccos arcsin arctanh".split())
_POLYNOMIAL = frozenset("""polyval polyval2d polyvander polyvander2d polyfit polyroots polyfromroots polyder polyint
    polyadd polysub polymul polydiv polypow""".split())
_NUMPY_MODULES: dict[types.ModuleType, frozenset[str]] = {
    np: _NUMPY, np.linalg: _LINALG, np.fft: _FFT, np.emath: _EMATH, np.random: frozenset({"default_rng"}),
    np.polynomial: frozenset({"polynomial"}), np.polynomial.polynomial: _POLYNOMIAL}
_GENERATOR = frozenset("""beta binomial chisquare choice dirichlet exponential f gamma geometric gumbel integers laplace
    logistic lognormal multinomial multivariate_normal negative_binomial normal permutation poisson random
    standard_cauchy standard_exponential standard_gamma standard_normal standard_t triangular uniform weibull""".split())
_ARRAY = frozenset("""T all any argmax argmin argsort astype clip conj conjugate copy cumprod cumsum diagonal dot dtype
    flatten imag item max mean min ndim nonzero prod ptp ravel real repeat reshape round shape size squeeze std sum
    swapaxes take tolist trace transpose var""".split())
_SCALAR = frozenset("real imag conj conjugate item dtype".split())
# Matrix's own: what makes a matrix (Matrix.cov(fit), ...) and, on a matrix, its numbers, names and methods
MATRIX_CLASS_ATTRIBUTES = frozenset("""identity zeros from_dataset coef cov var_lag var_sigma design hcat vcat unvech
    commutation duplication elimination lyapunov sylvester riccati""".split())
MATRIX_ATTRIBUTES = MATRIX_CLASS_ATTRIBUTES | frozenset("""values rows cols title shape T is_complex set log exp sqrt abs
    power named inv pinv solve det trace rank chol eig eigh svd qr lu schur qz expm logm sqrtm norm cond null orth perp
    sum mean outer inner vech kron vec diag""".split())
_TYPES: tuple[tuple[type | tuple[type, ...], frozenset[str]], ...] = (
    (Matrix, MATRIX_ATTRIBUTES),
    *((d, frozenset(d._fields)) for d in DECOMPOSITIONS),
    (np.ndarray, _ARRAY),
    (np.generic, _SCALAR),
    (np.random.Generator, _GENERATOR),
)
_ANY_ATTRIBUTE: frozenset[str] = frozenset().union(*_NUMPY_MODULES.values(), *(names for _, names in _TYPES))
_NUMERIC = (bool, int, float, complex, str, type(None), range, slice, Matrix)
_ATTRIBUTE = "__pymetrix_attribute__"  # the name the guarded attribute access runs under (no expression can write it)


class ExpressionError(SpecificationError):
    """A matrix expression that cannot be run: not an expression, a name that is not there, or a construct that is
    not allowed."""


def _parse(text: str) -> ast.Expression:
    text = text.strip()
    if not text:
        raise ExpressionError("write a matrix expression, such as A.T @ A or Matrix.cov(fit)")
    try:
        return ast.parse(text, mode="eval")
    except SyntaxError as exc:
        try:
            body = ast.parse(text).body
        except SyntaxError:
            body = []
        if any(isinstance(s, (ast.Import, ast.ImportFrom)) for s in body):
            raise ExpressionError("imports are not allowed in a matrix expression: Matrix and np are there already") from None
        if any(isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)) for s in body):
            raise ExpressionError("write the expression only, without 'name =': the name goes in the Name box") from None
        if len(body) > 1:
            raise ExpressionError("one expression only, not several statements") from None
        if body:
            raise ExpressionError(f"{type(body[0]).__name__.lower()} statements are not allowed in a matrix expression") from None
        where = f" at column {exc.offset}" if exc.offset else ""
        raise ExpressionError(f"not a Python expression ({exc.msg}{where})") from None


def expression_names(text: str) -> set[str]:
    """The names an expression reads (objects, Matrix, np, built-ins); empty if it does not parse."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


class NotAllowed(ExpressionError):
    """A matrix expression refused because it reaches something other than numerical work: an attribute or a call
    not on the allowlist. A project step that meets one is kept in the history, not run, and the project still opens."""


def _refuse(what: str) -> NotAllowed:
    return NotAllowed(f"not allowed in a matrix expression: {what}")


def _callee(node: ast.Call, known: set[str]) -> str:
    """Why the thing called is refused (empty when it may be called): a method or function reached by an attribute
    (checked by its name and, as it runs, by what it belongs to), ``Matrix`` or an allowed built-in. Another name is
    refused by the check of names, or here when it is a session object."""
    func = node.func
    if isinstance(func, ast.Attribute):
        return ""
    if isinstance(func, ast.Name):
        return f"calling {func.id}" if func.id in known and func.id not in _RESERVED else ""
    return "calling the result of an expression"


def check_expression(text: str, objects: Iterable[str]) -> set[str]:
    """Check an expression before it runs; returns the session objects it uses. ``objects`` are the names it may
    use besides ``Matrix``, ``np`` and the allowed built-ins (which keep their meaning: an object of the same name
    is not used). Raises ``ExpressionError`` saying what is wrong (``NotAllowed`` for an attribute or a call not on
    the allowlist)."""
    tree = _parse(text)
    known = set(objects)
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg is None:
            raise ExpressionError("** unpacking is not allowed in a matrix expression")
        if not isinstance(node, _ALLOWED):
            word = next((w for cls, w in _WORDS.items() if isinstance(node, cls)), type(node).__name__)
            raise ExpressionError(f"{word} is not allowed in a matrix expression")
    # in the order they end, so the first thing refused is the one written first (np.f2py, not np.f2py.os.listdir)
    for node in sorted(ast.walk(tree), key=lambda n: (getattr(n, "end_lineno", 1 << 30), getattr(n, "end_col_offset", 0))):
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise NotAllowed(f"attributes starting with an underscore are not allowed ({node.attr})")
            if node.attr not in _ANY_ATTRIBUTE:
                raise _refuse(node.attr)
        elif isinstance(node, ast.Call):
            why = _callee(node, known)
            if why:
                raise _refuse(why)
        elif isinstance(node, ast.keyword):
            if node.arg == "out":
                raise _refuse("out= (it writes into an existing array)")
        elif isinstance(node, ast.Name):
            name = node.id
            if name in _FORBIDDEN_NAMES or name.startswith("__"):
                raise NotAllowed(f"{name} is not allowed in a matrix expression")
            if name in _RESERVED:
                continue
            if name in known:
                used.add(name)
            else:
                near = difflib.get_close_matches(name, sorted(known | set(GIVEN)), n=1)
                hint = f" (did you mean {near[0]}?)" if near else ""
                raise ExpressionError(f"no object named {name!r}{hint}")
        elif isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, complex, str, bool, type(None))):
            raise ExpressionError(f"{type(node.value).__name__} values are not allowed in a matrix expression")
    return used


def _allowed_names(obj: Any) -> frozenset[str] | None:
    """The attributes ``obj`` may give, or None when it gives none (it is not one of the allowed modules or types)."""
    if isinstance(obj, types.ModuleType):
        return _NUMPY_MODULES.get(obj)
    if obj is Matrix:
        return MATRIX_CLASS_ATTRIBUTES
    if isinstance(obj, type):
        return None
    if isinstance(obj, np.ndarray) and obj.dtype.kind == "O":
        return None  # an array of Python objects: NumPy calls its elements' methods by name
    return next((names for kind, names in _TYPES if isinstance(obj, kind)), None)


def _numeric(value: Any, depth: int = 0) -> bool:
    """Numbers, text, matrices, arrays of numbers, NumPy's number types, and lists or tuples of these."""
    if isinstance(value, _NUMERIC):
        return True
    if isinstance(value, (np.ndarray, np.generic, np.dtype)):
        return (value.kind if isinstance(value, np.dtype) else value.dtype.kind) != "O"
    if isinstance(value, type):
        return value in (bool, int, float, complex) or (issubclass(value, np.generic) and value is not np.object_)
    if isinstance(value, (list, tuple)) and depth < 32:
        return all(_numeric(v, depth + 1) for v in value)
    return False


def _read_only(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        view = value.view()
        view.flags.writeable = False
        return view
    if type(value) in (list, tuple):
        return type(value)(_read_only(v) for v in value)
    return value


class _NumPyCall:
    """A NumPy function, or a method of an array or a random generator, that takes numbers only and gives numbers."""

    __slots__ = ("function", "name")

    def __init__(self, function: Any, name: str):
        self.function = function
        self.name = name

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        for value in (*args, *kwargs.values()):
            if not _numeric(value):
                raise _refuse(f"{self.name} of a {type(value).__name__} (NumPy's functions take numbers, arrays and matrices)")
        # arrays given read-only, so an output given by position (np.add(a, b, out)) cannot change a session's matrix
        out = self.function(*map(_read_only, args), **{k: _read_only(v) for k, v in kwargs.items()})
        parts = out if isinstance(out, tuple) else (out,)
        if any(isinstance(p, np.ndarray) and p.dtype.kind == "O" for p in parts):
            raise _refuse(f"{self.name} giving an array of Python objects")
        return out


def _attribute(obj: Any, name: str) -> Any:
    """``obj.name`` when the allowlist has it for what ``obj`` is (a NumPy module named in ``_NUMPY_MODULES``, ``Matrix``,
    or an object of a type in ``_TYPES``); NumPy's functions and methods come wrapped to take numbers only."""
    allowed = _allowed_names(obj)
    if name.startswith("_") or allowed is None or name not in allowed:
        of = getattr(obj, "__name__", "") if isinstance(obj, (types.ModuleType, type)) else f"a {type(obj).__name__}"
        raise _refuse(f"{name}" + (f" (of {of})" if of else ""))
    value = getattr(obj, name)
    numpy_side = isinstance(obj, (types.ModuleType, np.ndarray, np.generic, np.random.Generator))
    if numpy_side and callable(value) and not isinstance(value, type):
        return _NumPyCall(value, name)
    return value


class _Guarded(ast.NodeTransformer):
    """Every attribute read ``a.b`` made ``__pymetrix_attribute__(a, 'b')``, so what it reaches is checked as it runs."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        value = self.visit(node.value)
        call = ast.Call(ast.Name(_ATTRIBUTE, ast.Load()), [value, ast.Constant(node.attr)], [])
        return ast.copy_location(call, node)


def _run(text: str, objects: Mapping[str, Any]) -> Any:
    tree = _parse(text)
    used = check_expression(text, objects)
    scope: dict[str, Any] = {"__builtins__": ALLOWED_BUILTINS, "Matrix": Matrix, "np": np}
    scope.update({n: objects[n] for n in used})
    scope[_ATTRIBUTE] = _attribute
    guarded = ast.fix_missing_locations(_Guarded().visit(tree))
    return eval(compile(guarded, "<matrix expression>", "eval"), scope)  # noqa: S307 - checked above: names, calls, operators


def evaluate(text: str, objects: Mapping[str, Any] | None = None, *, pair: bool = False) -> Any:
    """The value of a checked matrix expression: a ``Matrix``, or a decomposition (``A.svd()``, ``A.eig()``, ...).
    ``pair``: a pair of matrices instead (``Matrix.design(...)``: X and y)."""
    value = _run(text, objects or {})
    if pair:
        if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, Matrix) for v in value):
            return value
        raise ExpressionError("the expression should give two matrices")
    if isinstance(value, (Matrix, *DECOMPOSITIONS)):
        return value
    if isinstance(value, np.ndarray):
        raise ExpressionError("the expression gives a NumPy array, not a matrix: wrap it as Matrix(...) to name it")
    what = "a number" if isinstance(value, (int, float, complex, np.number)) else f"a {type(value).__name__}"
    raise ExpressionError(f"the expression gives {what}, not a matrix (a step keeps a matrix or a decomposition)")


PREVIEW_INPUTS = 40_000  # the most numbers the session objects an expression uses may hold for it to be previewed
PREVIEW_CONSTANT = 1_000  # the largest number written in it
PREVIEW_SECONDS = 0.5  # and the longest it may take


@dataclasses.dataclass(frozen=True)
class ExpressionPreview:
    """What ``preview`` found: the problem (empty when none) and, when the expression was evaluated, what it gives
    (``shape`` and the row and column names of a matrix; ``what`` in words), or why it was not evaluated (``skipped``)."""

    problem: str = ""
    what: str = ""
    shape: tuple[int, int] | None = None
    rows: tuple[str, ...] = ()
    cols: tuple[str, ...] = ()
    skipped: str = ""

    @property
    def ok(self) -> bool:
        return not self.problem


def _size(obj: Any) -> int:
    if isinstance(obj, Matrix):
        return int(obj.values.size)
    frame = getattr(obj, "frame", None)
    if frame is not None and hasattr(frame, "shape"):
        return int(np.prod(frame.shape))
    if isinstance(obj, DECOMPOSITIONS):
        return sum(_size(part) for part in obj)
    return int(np.size(obj)) if isinstance(obj, np.ndarray) else 0


def _numbers_only(node: ast.AST) -> bool:
    return not any(isinstance(n, ast.Name) for n in ast.walk(node))


def _too_costly(tree: ast.Expression, used: Iterable[str], objects: Mapping[str, Any]) -> str:
    """Why evaluating a checked expression might be slow or large (empty when it is cheap): large inputs, large
    numbers written in it, or arithmetic on numbers alone (``2**40``, ``1000*1000``)."""
    inputs = sum(_size(objects[n]) for n in used)
    if inputs > PREVIEW_INPUTS:
        return f"the objects it uses hold {inputs:,} numbers"
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
            if abs(node.value) > PREVIEW_CONSTANT:
                return f"it writes a number above {PREVIEW_CONSTANT:,}"
        elif isinstance(node, ast.BinOp) and _numbers_only(node):
            return "it computes with numbers alone"
        elif isinstance(node, (ast.Tuple, ast.List)):
            sizes = [abs(e.value) for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, (int, float))]
            if len(sizes) > 1 and np.prod(sizes) > 1e6:
                return "it may make a large array"
        elif isinstance(node, ast.Attribute) and node.attr in ("kron", "tile", "repeat", "power") and inputs > 2_500:
            return f"{node.attr} of matrices this large"
    return ""


def _describe(value: Any) -> dict[str, Any]:
    if isinstance(value, Matrix):
        r, c = value.shape
        return {"what": f"a {r} x {c} matrix", "shape": (r, c), "rows": tuple(value.rows), "cols": tuple(value.cols)}
    if isinstance(value, DECOMPOSITIONS):
        parts = list(getattr(value, "_fields", ()))
        return {"what": f"a decomposition: {type(value).__name__}" + (f" ({', '.join(parts)})" if parts else "")}
    raise ExpressionError("not a matrix")  # evaluate has refused it already


def preview(text: str, objects: Mapping[str, Any] | None = None, *, evaluate_it: bool = True) -> ExpressionPreview:
    """Check an expression as it is typed (the matrix dialog, a moment after typing stops): the problem
    ``check_expression`` finds (an unknown name with a suggestion, a construct not allowed, a parse error with its
    column), else, when it is cheap (see ``_too_costly``: small inputs, small numbers, at most ``PREVIEW_SECONDS``),
    what it gives: its shape and names, or the problem evaluating it raised. Nothing is changed."""
    objects = dict(objects or {})
    try:
        tree = _parse(text)
        used = check_expression(text, objects)
    except ExpressionError as exc:
        return ExpressionPreview(problem=str(exc))
    if not evaluate_it:
        return ExpressionPreview(skipped="not evaluated")
    reason = _too_costly(tree, used, objects)
    if reason:
        return ExpressionPreview(skipped=f"not evaluated while typing: {reason}")
    out: dict[str, Any] = {}

    def work() -> None:
        try:
            out["value"] = evaluate(text, {n: objects[n] for n in used})
        except Exception as exc:  # noqa: BLE001 - shown as the expression's problem, as the step would report it
            out["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(PREVIEW_SECONDS)
    if thread.is_alive():
        return ExpressionPreview(skipped=f"not evaluated while typing: it takes over {PREVIEW_SECONDS:g} s")
    if "error" in out:
        exc = out["error"]
        from .errors import PyMetrixError

        return ExpressionPreview(problem=str(exc) if isinstance(exc, PyMetrixError) else f"{type(exc).__name__}: {exc}")
    return ExpressionPreview(**_describe(out["value"]))


@api(MATRIX_EXPRESSION)
def _matrix_expression(expression: str, inputs: Mapping[str, Any] | None = None) -> Any:
    """A matrix computed from an expression (``b = (X.T @ X).inv() @ X.T @ y``): what the matrix dialogs and a matrix
    window's actions record. ``inputs`` are the session objects it uses, by name; its code is the expression itself."""
    return evaluate(expression, dict(inputs or {}))
