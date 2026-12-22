"""Run beside a copy of reference/forecast.py. Explicit policy decision for the test."""
from forecast import history, preliminary, project, SHOCK, OUT
h = history()
raw, _ = preliminary(h)
x, stress, _ = project(h, raw, SHOCK)
x["nonbank"] += (stress.bank - 3).clip(lower=0)
# x already contains the stress changes. Do not apply the shock twice.
_, sub, _ = project(h, x, [0]*5)
sub.to_csv(OUT/"substitution_forecast.csv")
