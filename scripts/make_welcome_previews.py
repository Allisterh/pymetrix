"""Draw the Start window tour's previews (src/pymetrix/ui/welcome_previews/*.png) from the demos and example data.

    python scripts/make_welcome_previews.py           # every preview
    python scripts/make_welcome_previews.py forecast  # one, by slide id

Each preview is 900 by 420 pixels on a transparent background, drawn in mid-tone colours that read on a light and a
dark window alike (the app's palette shows through), then reduced to a palette of colours so each file stays small.
They are illustrative, labelled "Preview" in the app, and may drift a little from the live output; any text in them
is the demo's own (the forecast's judgement reason, the demos' names, the consumption demo's steps, their sample
left out to fit the line). The models
preview is a drawn diagram of the policy demo's steps, so the pymetrix-macro plugin is not needed to draw it.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from pymetrix.welcome import ASSETS, PREVIEW_SIZE, slide  # noqa: E402

INK = "#7d7d7d"  # text and axes: about 4:1 on white and on a near-black window
LINE = "#3d86c6"  # observed, and the main series
ACCENT = "#e07b28"  # forecast and highlights
BAND = "#3d86c6"
NEG = "#9b7fd0"
FILL = (0.5, 0.5, 0.5, 0.14)  # a neutral, see-through panel
EDGE = (0.5, 0.5, 0.5, 0.55)
DPI = 100

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "savefig.transparent": True})


def figure():
    fig = plt.figure(figsize=(PREVIEW_SIZE[0] / DPI, PREVIEW_SIZE[1] / DPI), dpi=DPI)
    return fig


def axes(fig, rect=(0.09, 0.14, 0.88, 0.66)):
    ax = fig.add_axes(rect)
    ax.patch.set_alpha(0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=EDGE, linewidth=0.6, alpha=0.5)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return ax


def heading(fig, title, sub=""):
    fig.text(0.03, 0.93, title, fontsize=21, fontweight="bold", va="center")
    if sub:
        fig.text(0.03, 0.855, sub, fontsize=14, va="center")


def save(fig, name):
    """The figure as a small palette PNG at ``name`` in the package's welcome_previews folder."""
    from PIL import Image

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, transparent=True)
    plt.close(fig)
    buffer.seek(0)
    image = Image.open(buffer).convert("RGBA")
    assert image.size == PREVIEW_SIZE, image.size
    small = image.quantize(colors=64, method=Image.Quantize.FASTOCTREE)
    path = ASSETS / name
    small.save(path, optimize=True)
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size // 1024} KB")


def forecast():
    from pymetrix import demo

    s = demo("forecast_round")
    rnd = s.objects["forecast_round"]
    actual = s.objects["data"].frame["gy"].loc[:rnd.data_end].tail(12)
    future = rnd.paths["gy"]
    se = rnd.paths["gy_se"].to_numpy()
    adjusted = [a for a in rnd.adjustments if a["variable"] == "gy"]
    changes = ", ".join(f"{a['change']:+.1f}" for a in adjusted)  # the demo's: -1.0 in 2027Q1, +0.5 in 2027Q2
    when = f"{adjusted[0]['period']}–{adjusted[-1]['period'][-2:]}" if len(adjusted) > 1 else adjusted[0]["period"]
    reason = f"an illustrative harsh winter ({changes} points)"
    x = np.arange(len(actual))
    p = np.arange(x[-1], len(actual) + len(future))
    y = np.r_[actual.iloc[-1], future.to_numpy()]
    fig = figure()
    heading(fig, "US GDP growth, % a year", f"Quarterly VAR · FRED data through {actual.index[-1]}")
    ax = axes(fig, (0.09, 0.27, 0.88, 0.53))
    for width, alpha in ((1.645, 0.16), (1.04, 0.22), (0.52, 0.30)):
        d = np.r_[0, se * width]
        ax.fill_between(p, y - d, y + d, color=BAND, alpha=alpha, linewidth=0)
    ax.plot(x, actual.to_numpy(), linewidth=2.6, color=LINE)
    ax.plot(p, y, linewidth=2.8, color=ACCENT)
    ax.axvline(x[-1], color=INK, linewidth=1, linestyle=(0, (3, 3)))
    labels = [str(q) for q in actual.index] + [str(q) for q in future.index]
    ticks = [i for i, q in enumerate(labels) if q.endswith("Q1")]
    ax.set_xticks(ticks, [f"’{labels[i][2:4]}" for i in ticks])
    ax.locator_params(axis="y", nbins=4)
    ax.set_xlim(-0.4, len(labels) - 0.6)
    box = FancyBboxPatch((0.03, 0.035), 0.94, 0.1, boxstyle="round,pad=0,rounding_size=0.015", transform=fig.transFigure,
                         facecolor=FILL, edgecolor=EDGE, linewidth=1)
    fig.patches.append(box)
    fig.text(0.05, 0.085, "Judgement", fontsize=14, fontweight="bold", va="center")
    fig.text(0.19, 0.085, f"gy, {when}: {reason}", fontsize=14, va="center")
    save(fig, slide("forecast").asset)


def data():
    from pymetrix import Dataset

    frame = Dataset.example("sample_macro").frame[["y", "c", "i"]].tail(6)
    fig = figure()
    heading(fig, "sample_macro", "Quarterly example data · the last six quarters")
    columns = ["Period", "y (output)", "c (consumption)", "i (investment)"]
    xs = [0.05, 0.30, 0.54, 0.78]
    top, step = 0.72, 0.105
    fig.patches.append(FancyBboxPatch((0.03, top - step * 6.6), 0.94, step * 7.4, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor=(0, 0, 0, 0), edgecolor=EDGE, linewidth=1))
    for x, name in zip(xs, columns):
        fig.text(x, top, name, fontsize=15, fontweight="bold", va="center")
    for r, (period, row) in enumerate(frame.iterrows(), 1):
        yy = top - step * r
        if r % 2:
            fig.patches.append(FancyBboxPatch((0.035, yy - step / 2), 0.93, step, boxstyle="square,pad=0",
                                              transform=fig.transFigure, facecolor=FILL, edgecolor="none"))
        fig.text(xs[0], yy, str(period), fontsize=15, va="center", color=ACCENT)
        for x, value in zip(xs[1:], row):
            fig.text(x, yy, f"{float(value):,.2f}", fontsize=15, va="center")
    save(fig, slide("data").asset)


def estimation():
    from pymetrix import demo

    s = demo("consumption")
    resid = s.objects["static"].resid
    fig = figure()
    dw = s.objects["static"].stats["durbin_watson"]
    heading(fig, "static: c ~ y", f"Residuals · OLS on US data, 1960-2019 · Durbin-Watson {dw:.2f}")
    for k, tab in enumerate(("Summary", "Graph", "Diagnostics")):
        x = 0.55 + k * 0.145
        chosen = tab == "Diagnostics"
        fig.patches.append(FancyBboxPatch((x, 0.885), 0.135, 0.09, boxstyle="round,pad=0,rounding_size=0.01",
                                          transform=fig.transFigure, facecolor=FILL if chosen else (0, 0, 0, 0),
                                          edgecolor=ACCENT if chosen else EDGE, linewidth=1.6 if chosen else 1))
        fig.text(x + 0.0675, 0.93, tab, fontsize=14, ha="center", va="center", fontweight="bold" if chosen else "normal")
    ax = axes(fig, (0.09, 0.14, 0.88, 0.64))
    xs = np.arange(len(resid))
    ax.axhline(0, color=INK, linewidth=1)
    ax.plot(xs, resid.to_numpy(), color=LINE, linewidth=2)
    ticks = [i for i, q in enumerate(resid.index) if str(q).endswith("Q1") and int(str(q)[:4]) % 5 == 0]
    ax.set_xticks(ticks, [str(resid.index[i])[:4] for i in ticks])
    ax.locator_params(axis="y", nbins=4)
    save(fig, slide("estimation").asset)


def nowcasting():
    from pymetrix import Dataset, DynamicFactor

    quarterly = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    blocks = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"],
              "pmi": ["Global", "Soft"], "gy": ["Global", "Real"]}
    dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks).fit(
        quarterly, monthly.as_of("2025-02-15"))
    later = dfm.update(quarterly, monthly.as_of("2025-04-15"))
    news = later.news(dfm, "gy").by_series
    if hasattr(news, "columns"):
        numeric = news.select_dtypes(include="number")
        column = next((c for c in numeric if "impact" in str(c).lower()), numeric.columns[-1])
        news = numeric[column]
    names = {"gr": "Retail sales", "gip": "Industrial production", "gemp": "Employment", "pmi": "PMI"}
    items = [(names.get(str(k), str(k)), float(v)) for k, v in news.items()]
    fig = figure()
    heading(fig, "GDP growth nowcast: news", "What moved the estimate, 15 February to 15 April 2025")
    ax = axes(fig, (0.33, 0.16, 0.62, 0.62))
    ax.grid(False)
    values = [v for _, v in items]
    ax.barh([n for n, _ in items], values, color=[ACCENT if v > 0 else NEG for v in values], height=0.55)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, linewidth=1)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Percentage points")
    save(fig, slide("nowcasting").asset)


def _boxes(fig, steps, top=0.70, height=0.105, gap=0.03, arrows=True, split=0.42):
    for k, (title, detail) in enumerate(steps):
        y = top - k * (height + gap)
        fig.patches.append(FancyBboxPatch((0.06, y - height), 0.88, height, boxstyle="round,pad=0,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor=FILL, edgecolor=EDGE, linewidth=1))
        fig.text(0.085, y - height / 2, title, fontsize=15, fontweight="bold", va="center")
        fig.text(split, y - height / 2, detail, fontsize=14, va="center")
        if k and arrows:
            fig.patches.append(FancyArrowPatch((0.03, y + gap + height / 2), (0.05, y - height / 2), transform=fig.transFigure,
                                               connectionstyle="arc3,rad=0.6", arrowstyle="-|>", mutation_scale=12,
                                               color=ACCENT, linewidth=1.4))


def models():
    fig = figure()
    heading(fig, "policy_and_nonlinear", "Monetary policy at the zero lower bound, step by step")
    _boxes(fig, [("Load data", "federal funds rate and PCE inflation, 2006-2016"),
                 ("Occasionally binding", "a 2008-09-sized shock: 3 quarters at 0%"),
                 ("Optimal policy", "commitment and discretion"),
                 ("Best simple rule", "phi_pi and phi_y"),
                 ("Parameter sweep", "the shock's persistence, rho_d = 0.8 to 0.95")])
    save(fig, slide("models").asset)


def reproducibility():
    from pymetrix import demo

    steps = ("static = ", "serial_correlation = ", "dynamic = ")  # three of its steps: two fits and a test between
    code = [line.replace("span=(None, '2019Q4'), ", "") for line in demo("consumption").script().splitlines()
            if line.startswith(steps)]
    fig = figure()
    heading(fig, "History → Python", "The consumption demo's steps, as File → Export → Script saves them")
    fig.patches.append(FancyBboxPatch((0.03, 0.30), 0.94, 0.47, boxstyle="round,pad=0,rounding_size=0.015",
                                      transform=fig.transFigure, facecolor=FILL, edgecolor=EDGE, linewidth=1))
    for k, line in enumerate(code[:3]):
        fig.text(0.05, 0.69 - k * 0.13, line, fontsize=14, family="DejaVu Sans Mono", va="center")
    for k, (label, x) in enumerate((("Save project (.pymx)", 0.03), ("Export script (.py)", 0.36), ("Make a report", 0.69))):
        fig.patches.append(FancyBboxPatch((x, 0.07), 0.28, 0.13, boxstyle="round,pad=0,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor=(0, 0, 0, 0), edgecolor=ACCENT, linewidth=1.6))
        fig.text(x + 0.14, 0.135, label, fontsize=14, ha="center", va="center", fontweight="bold")
    save(fig, slide("reproducibility").asset)


MAKERS = {"forecast": forecast, "data": data, "estimation": estimation, "nowcasting": nowcasting, "models": models,
          "reproducibility": reproducibility}  # the Demos task has no preview: its list of demos is its card

if __name__ == "__main__":
    for name in sys.argv[1:] or MAKERS:
        MAKERS[name]()
