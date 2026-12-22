"""Independent numeric checks. Use Python 3.10+ with no third-party dependencies."""
import csv
import sys
from pathlib import Path
from math import isclose, isfinite

REF = Path(__file__).resolve().parent / "reference"
RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else REF

def load(directory, name):
    with (directory / (name + ".csv")).open() as file:
        rows = list(csv.DictReader(file))
    expected = list(range(2006 if name == "history" else 2026, 2026 if name == "history" else 2031))
    if [int(r[""]) for r in rows] != expected:
        raise ValueError(f"Bad period axis in {name}")
    return [{key: float(v) for key, v in r.items() if key} for r in rows]

def check(a,b,tag):
    if not (isfinite(a) and isfinite(b) and isclose(a,b,abs_tol=1e-7,rel_tol=0)):
        raise AssertionError((tag,a,b))

def audit(r, prev, tag):
    # Recompute identities from levels without the solver or stored residuals.
    q = dict(gdp=r["cons"]+r["inv"]+r["gov"]+r["exports"]-r["imports"],
             revenue=.19*r["gdp"], deficit=r["gov"]+r["transfers"]-r["revenue"],
             bank=r["deficit"]-r["foreign"]-r["nonbank"], debt=prev["debt"]+r["deficit"],
             current=r["exports"]-r["imports"]+r["income"],
             reserves=prev["reserves"]+r["current"]+r["foreign"]+r["capital"],
             claims=prev["claims"]+r["bank"], money=r["claims"]+r["credit"]+r["reserves"],
             growth=100*(r["gdp"]/r["deflator"]*prev["deflator"]/prev["gdp"]-1),
             debt_pct=100*r["debt"]/r["gdp"], cover=12*r["reserves"]/r["imports"])
    for k,v in q.items():
        check(r[k],v,(tag,k))

opening = load(REF,"history")[-1]
for scenario in ("baseline","stress"):
    prev = opening
    actual = load(RUN,scenario+"_forecast")
    inputs = load(REF,scenario+"_inputs")
    expected = load(REF,scenario+"_forecast")
    for year,(row,raw,target) in enumerate(zip(actual,inputs,expected,strict=True),2026):
        for k,v in target.items():
            check(row[k],v,(scenario,year,k))
        for k in ("gov","exports"):
            check(row[k],raw[k],(year,k))
        audit(row,prev,(scenario,year))
        prev = row
    print(scenario, "passed")

# Independent expected values for a proposed closure. If a client provides a
# substitution_forecast.csv, check its results against the same expectations.
path = RUN / "substitution_forecast.csv"
provided = load(RUN,"substitution_forecast") if path.exists() else None
prev = opening
total = 0
for i,r in enumerate(load(REF,"stress_forecast")):
    gap = max(0,r["bank"]-3)
    check(gap,[3.5683773111,1.3141440416,0,0,0][i],("gap",2026+i))
    total += gap
    new = dict(r,bank=r["bank"]-gap, nonbank=r["nonbank"]+gap,
               claims=r["claims"]-total, money=r["money"]-total)
    if provided is not None:
        for k,v in new.items():
            check(provided[i][k],v,("substitution",2026+i,k))
    audit(new,prev,("substitution",2026+i))
    prev = new
print("Substitution", "file verified" if provided else "reference arithmetic only",
      "• cumulative change in money",round(-total,9))
