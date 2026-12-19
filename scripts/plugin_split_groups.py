"""The measurements behind docs/design/plugin-split.md: the core's size, its third-party imports and each candidate group.

    python scripts/plugin_split_groups.py            # Markdown tables on stdout
    python scripts/plugin_split_groups.py --json out.json

Built on ``scripts/dependency_map.py`` (the same parse of every module's imports: eager at module level, lazy inside
a function, ``TYPE_CHECKING`` ignored). For each group in ``GROUPS``:

- **modules, lines:** the modules matched by the group's patterns, and their lines (``source.count("\\n")``);
- **extra dependencies:** third-party packages beyond the base stack (NumPy, pandas, SciPy) and the standard library,
  imported or named to ``pymetrix.adapters`` (``require("sklearn.tree")``, ``Adapter("lightgbm")``), which loads them
  on first use;
- **into the group:** core modules outside it that import it, eager or lazy, and the names ``pymetrix/__init__.py``
  re-exports from it (each would need a lazy stub);
- **calls named elsewhere:** ``@api`` call IDs defined in the group that modules outside it name as strings (a dialog's
  ``make_call("pymetrix:...")``): coupling that imports do not show;
- **group uses:** core modules outside the group that it imports, each an interface the core would have to keep;
- **tests:** files under ``tests/`` that import the group, directly or through a name ``pymetrix`` re-exports.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from fnmatch import fnmatch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dependency_map import ROOT, imports, modules  # noqa: E402

BASE = {"numpy", "pandas", "scipy"}
STDLIB = set(sys.stdlib_module_names) | {"__future__"}

# the candidate groups: patterns on dotted module names (fnmatch); "pymetrix." is added in front
GROUPS: dict[str, tuple[str, ...]] = {
    "A. Seasonal adjustment (what is left in the core)": ("seasonal", "jdemetra", "commands.seasonal"),
    "B. Macro modelling": ("models", "models.*", "sweeps", "commands.occbin", "commands.perturbation", "commands.policy",
                           "commands.sweeps", "commands.model_irf", "commands.model_source", "commands.model_tools", "commands.model_dsge",
                           "commands.sensitivity", "commands.contributions", "ui.model_editor_qt"),
    "C. Advanced VARs": ("bvar_sv", "bvar_hierarchical", "tvpvar", "ms_var", "ms_var_bands", "ms_var_em", "favar",
                         "quantile_var", "varma", "panelvar", "identification_extra", "proxy", "vecm_restrictions",
                         "zerosign", "commands.var_extra"),
    "D. Causal inference": ("treatment", "staggered", "synthdid", "spatial", "commands.treatment"),
    "E. Mixed frequency and nowcasting": ("midas", "nowcast", "nowcast_*", "aggregation", "disaggregation", "reconciliation", "mfbvar",
                                          "release_calendar", "vintages", "tcodes", "commands.midas", "commands.nowcast",
                                          "commands.nowcast_*", "commands.component_bridges", "commands.disaggregation"),
    "F. The desktop app": ("ui", "ui.*"),
    "G. Surveillance (heatmaps, clusters)": ("heatmap", "clusters", "commands.surveillance"),
    "H. GETS and indicator saturation": ("gets", "interventions", "commands.model_selection"),
    "I. Specification sensitivity": ("sensitivity", "commands.specification"),
    "J. Microeconometrics": ("_micro", "_choice", "clogit", "clogit_effects", "nested_logit", "mixed_logit", "iia",
                             "choice_margins", "survival", "parametric_survival", "dml", "causal_forest", "shiftshare",
                             "interactive_fe", "ml_conformal", "ml_explain", "commands.micro", "commands.learners"),
    "K. Machine-learning back ends": ("ext.sklearn", "ext.boosting", "adapters.sklearn", "adapters.lgbm", "adapters.xgb"),
}

_API = re.compile(r"""@api\(\s*["']([a-z_]+:[A-Za-z0-9_.]+)["']""")
_CALL_ID = re.compile(r"""["'](pymetrix:[A-Za-z0-9_.]+)["']""")
_BY_NAME = re.compile(r"""\b(?:require|Adapter)\(\s*["']([A-Za-z_][A-Za-z0-9_]*)""")  # pymetrix.adapters loads these by name


def _in(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch(name, "pymetrix." + p) for p in patterns)


def _reexports(init: Path) -> dict[str, str]:
    """Names ``pymetrix/__init__.py`` imports at module level -> the module they come from."""
    found = {}
    for node in ast.parse(init.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            module = "pymetrix" + (f".{node.module}" if node.module else "")
            for alias in node.names:
                found[alias.asname or alias.name] = module if node.module else f"pymetrix.{alias.name}"
    return found


def _test_imports(path: Path, reexports: dict[str, str], known: set[str]) -> set[str]:
    out = set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("pymetrix") and not node.level:
            if node.module == "pymetrix":
                out |= {reexports[a.name] for a in node.names if a.name in reexports}
                out |= {f"pymetrix.{a.name}" for a in node.names if f"pymetrix.{a.name}" in known}
            else:
                target = node.module
                while target and target not in known:
                    target = target.rsplit(".", 1)[0] if "." in target else ""
                if target:
                    out.add(target)
                out |= {f"{node.module}.{a.name}" for a in node.names if f"{node.module}.{a.name}" in known}
        elif isinstance(node, ast.Import):
            out |= {a.name for a in node.names if a.name in known}
    return out


def measure() -> dict:
    paths = modules()
    deps = {name: imports(name, path, paths) for name, path in sorted(paths.items())}
    sources = {name: path.read_text(encoding="utf-8") for name, path in paths.items()}
    reexports = _reexports(paths["pymetrix"])
    known = set(paths)
    tests = {p: _test_imports(p, reexports, known) for p in sorted((ROOT / "tests").rglob("test_*.py"))}

    third: dict[str, list[int]] = {}
    for d in deps.values():
        for pkg, lazy in d["ext"].items():
            if pkg in STDLIB or pkg.startswith("pymetrix"):
                continue
            n = third.setdefault(pkg, [0, 0])
            n[0] += 1
            n[1] += 0 if lazy else 1
    core = {"modules": len(deps), "lines": sum(d["lines"] for d in deps.values()),
            "bytes": sum(p.stat().st_size for p in paths.values()),
            "third_party": dict(sorted(third.items(), key=lambda kv: -kv[1][0]))}

    groups = {}
    for title, patterns in GROUPS.items():
        members = [m for m in deps if _in(m, patterns)]
        ids = {i for m in members for i in _API.findall(sources[m])}
        extra: dict[str, bool] = {}
        uses: dict[str, bool] = {}
        for m in members:
            for pkg, lazy in deps[m]["ext"].items():
                if pkg not in STDLIB and pkg not in BASE:
                    extra[pkg] = extra.get(pkg, True) and lazy
            for pkg in _BY_NAME.findall(sources[m]):
                if pkg not in STDLIB and pkg not in BASE and pkg not in extra:
                    extra[pkg] = True
            for target, lazy in deps[m]["int"].items():
                if target not in members and target != "pymetrix":
                    uses[target] = uses.get(target, True) and lazy
        into = {}
        for m, d in deps.items():
            if m in members:
                continue
            hit = {t: lazy for t, lazy in d["int"].items() if t in members}
            if hit:
                into[m] = {"eager": sorted(t for t, lazy in hit.items() if not lazy),
                           "lazy": sorted(t for t, lazy in hit.items() if lazy)}
        named = {}
        for m, src in sources.items():
            if m not in members:
                found = sorted(set(_CALL_ID.findall(src)) & ids)
                if found:
                    named[m] = found
        groups[title] = {
            "modules": len(members), "lines": sum(deps[m]["lines"] for m in members), "members": members,
            "extra": {k: ("lazy" if v else "eager") for k, v in sorted(extra.items())},
            "into": into,
            "reexports": sorted(n for n, mod in reexports.items() if mod in members),
            "calls_named_elsewhere": named,
            "uses": {k: ("lazy" if v else "eager") for k, v in sorted(uses.items())},
            "tests": sorted(str(p.relative_to(ROOT)) for p, hit in tests.items() if hit & set(members)),
        }
        groups[title]["test_lines"] = sum((ROOT / t).read_text(encoding="utf-8").count("\n") for t in groups[title]["tests"])
    return {"core": core, "groups": groups}


def _short(name: str) -> str:
    return name.removeprefix("pymetrix.") or "pymetrix"


def report(result: dict) -> str:
    core = result["core"]
    lines = ["## Core", "", f"{core['modules']} modules, {core['lines']:,} lines, {core['bytes'] / 1e6:.1f} MB", "",
             "| Library | Modules | Eager |", "|---|---|---|"]
    lines += [f"| {k} | {n} | {e} |" for k, (n, e) in core["third_party"].items()]
    for title, g in result["groups"].items():
        lines += ["", f"## {title}", "", f"{g['modules']} modules, {g['lines']:,} lines",
                  f"- members: {', '.join(_short(m) for m in g['members'])}",
                  f"- extra dependencies: {', '.join(f'{k} ({v})' for k, v in g['extra'].items()) or 'none'}",
                  f"- pymetrix re-exports: {len(g['reexports'])}",
                  f"- into the group: {len(g['into'])} modules "
                  f"({sum(1 for v in g['into'].values() if v['eager'])} with an eager import)"]
        for m, v in sorted(g["into"].items()):
            lines.append(f"  - {_short(m)}: eager {', '.join(map(_short, v['eager'])) or '-'}; "
                         f"lazy {', '.join(map(_short, v['lazy'])) or '-'}")
        lines.append(f"- calls named as strings elsewhere: {len(g['calls_named_elsewhere'])} modules")
        for m, ids in sorted(g["calls_named_elsewhere"].items()):
            lines.append(f"  - {_short(m)}: {len(ids)}")
        lines.append(f"- group uses: {len(g['uses'])} core modules: {', '.join(map(_short, g['uses']))}")
        lines.append(f"- test files: {len(g['tests'])} ({g['test_lines']:,} lines)")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    result = measure()
    if argv[:1] == ["--json"] and len(argv) == 2:
        Path(argv[1]).write_text(json.dumps(result, indent=1), encoding="utf-8")
    elif argv:
        print(__doc__)
        return 2
    else:
        print(report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
