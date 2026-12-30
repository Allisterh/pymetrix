"""docs/features.md's Maturity column follows the classes' and functions' own ``maturity`` (the single record of a
feature's tier; a function's is given by ``@maturity``, pymetrix._maturity): a row that names classes or functions
carrying a tier, by their API names or their dialogs' menu paths, is never more mature than the least mature of them.
It may be less mature when it covers more than they do (the restrictions of `OLS`, the complementary log-log family of
the Equation dialog). Rows that name none (results, settings without a tier) keep the column's own word.

When this fails, the class's or function's ``maturity`` is the record: change the row (or split it, when it joins
features of different tiers), or change the class or function if its tier is what is wrong."""

from __future__ import annotations

import importlib
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("experimental", "beta", "stable")  # least mature first
PLUGINS = ("pymetrix_finance", "pymetrix_fiscal", "pymetrix_text", "pymetrix_official_stats", "pymetrix_macro",
           "pymetrix_eviews", "pymetrix_r", "pymetrix_seasonal", "pymetrix_ha", "pymetrix_labbook", "pymetrix_guide",
           "pymetrix_assistant", "pymetrix_timeseriesdesk", "pymetrix_mixedfreq")


def rows() -> list[tuple[str, str, str]]:
    """(feature, API / dialog, maturity) of every row of the tables (a pipe inside code is written ``\\|``)."""
    out = []
    for line in (ROOT / "docs" / "features.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith(("| ---", "| Feature ")):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) == 4:
            out.append((cells[0], cells[1], cells[2]))
    return out


def _key(parts: list[str]) -> tuple[str, str]:
    return parts[0].strip(), parts[-1].strip()


@pytest.fixture(scope="module")
def tiers_named():
    """A function: a row's API cell -> {what it names: that class's tier}, for the names that carry one."""
    missing = [p for p in PLUGINS if importlib.util.find_spec(p) is None]
    if missing:
        pytest.skip(f"the rows name what {', '.join(missing)} add")
    import pymetrix
    from pymetrix.commands import COMMANDS
    from pymetrix.help import HELP_GROUPS, _load_all
    from pymetrix.plugins import registry

    _load_all()
    modules = [pymetrix, *(importlib.import_module(p) for p in PLUGINS)]
    registered = {}
    for group in HELP_GROUPS:
        for entry in registry(group).entries():
            registered.setdefault(entry.obj.__name__, entry.obj)
    # by the top menu and the entry's own label: the app files entries into submenus (Data → Statistics → ...) that
    # the commands' own paths (Data/Descriptive statistics...) do not name
    menus = {_key(info.menu.replace("...", "…").split("/")): info.cls for info in COMMANDS.values() if info.menu}

    def tier(obj) -> str:  # a class's own maturity, or a function's from @maturity (pymetrix._maturity)
        from pymetrix._maturity import tier_of

        return tier_of(obj)

    def resolve(code: str):
        head = re.match(r"[A-Za-z_][\w.]*", code)
        if head is None:
            return None
        parts = head.group(0).split(".")
        for module in modules:
            obj = module
            for part in parts:
                obj = getattr(obj, part, None)
                if obj is None:
                    break
            if obj is not None:
                return obj
        return registered.get(parts[0]) if len(parts) == 1 else None

    def named(api: str) -> dict[str, str]:
        out = {}
        for code in re.findall(r"`([^`]+)`", api):
            if tier(resolve(code)):
                out[code] = tier(resolve(code))
        for path in re.findall(r"((?:[A-Z][\w ()&,'-]*? → )+[^→`;|]*?…)", re.sub(r"`[^`]*`", "", api)):
            cls = menus.get(_key(path.strip().split(" → ")))
            if cls is not None and tier(cls):
                out[path.strip()] = tier(cls)
        return out

    return named


def test_the_table_has_its_rows():
    found = rows()
    assert len(found) >= 200
    assert {m for _, _, m in found} <= {*TIERS, "not started"}


def test_no_row_is_more_mature_than_the_classes_it_names(tiers_named):
    wrong = []
    checked = 0
    for feature, api, maturity in rows():
        named = tiers_named(api)
        if not named or maturity == "not started":
            continue
        checked += 1
        most = min(named.values(), key=TIERS.index)
        if TIERS.index(maturity) > TIERS.index(most):
            wrong.append(f"{feature[:60]}: {maturity}, but {named} make it {most} at most")
    assert checked >= 40
    assert not wrong, "docs/features.md disagrees with the classes' maturity:\n" + "\n".join(wrong)
