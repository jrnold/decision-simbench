"""Data, labels, and figure helpers shared by the SimBench posts.

Each post runs `from _common import *` in its setup chunk. Paths are relative to the repo root,
so the posts render from any working directory.

Each chart is shown as a PNG, followed by its Vega-Lite spec in an inert
`<script type="application/vnd.vegalite+json">` tag. A page that loads Vega can swap the PNG for
the interactive chart; anywhere else the PNG is all there is.
"""

import json
import math
from pathlib import Path

import altair as vl
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

__all__ = [
    "ALL_SETUPS",
    "BASES",
    "BEST",
    "BLUE",
    "COST_RUN",
    "DECISION",
    "GENERATIVE",
    "GREY",
    "GROUP_EXTRA",
    "INDEX_TITLE",
    "INK",
    "KIND_COLOR",
    "LIGHT",
    "LOWER",
    "NAMES",
    "REFERENCE",
    "REF_LINE",
    "RESULTS",
    "ROW",
    "SETUPS",
    "SH",
    "SURVEYS",
    "TYPES",
    "WIDTH",
    "FuncFormatter",
    "H",
    "Line2D",
    "Markdown",
    "S",
    "alt",
    "altb",
    "and_list",
    "bench",
    "brier",
    "ci_text",
    "closer",
    "cost",
    "costs",
    "dot_chart",
    "finish",
    "interval",
    "kind",
    "label_color",
    "num",
    "of_haiku",
    "pairs",
    "pd",
    "peak",
    "plt",
    "range_chart",
    "range_of",
    "ref_rules",
    "row_label",
    "rows_frame",
    "share_gain",
    "simbench_path",
    "ticks",
    "usd",
    "use_figure_dir",
    "vl",
    "x_enc",
    "y_axis",
]

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = Path(__file__).parent / "assets"
STYLE = [ASSETS / "plot-style-light.mplstyle", ASSETS / "plot-style-size-web.mplstyle"]


def simbench_path(rel):
    """A path inside the repo, such as `data/processed/suite/rows.jsonl.gz`."""
    return ROOT / rel


NAMES = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    # The main comparisons use the share-sentence setups, so they carry the plain model name.
    "decider-v1.2-share": "Perplexity Decider v1.2",
    "drex-v2.0-share": "Nace.AI Drex v2.0",
    "clef-share": "Clef",
    "decider-flash-v1.2-share": "Perplexity Decider Flash v1.2",
    "jev-1.14-share": "Jev 1.14",
    "gpt-6-luna-decisions-share": "GPT-6 Luna Decisions",
    "decider-v1.2": "Perplexity Decider v1.2, question only",
    "drex-v2.0": "Nace.AI Drex v2.0, question only",
    "clef": "Clef, question only",
    "decider-flash-v1.2": "Perplexity Decider Flash v1.2, question only",
    "jev-1.14": "Jev 1.14, question only",
    "gpt-6-luna-decisions": "GPT-6 Luna Decisions, question only",
    "qwen3.8-27b": "Qwen3.8-27B, base of Decider",
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B, base of Drex",
    "human": "Human answers",
}
GENERATIVE = {"claude-sonnet-5-5", "claude-haiku-5-5"}
# Open generative models that two decision models are fine-tuned from, each mapped to that decision
# model. They get SimBench's verbalized prompt, like Claude, with reasoning turned off.
BASES = {"qwen3.8-27b": "decider-v1.2", "qwen3.6-35b-a3b": "drex-v2.0"}
REFERENCE = GENERATIVE | set(BASES)
DECISION = [
    "decider-v1.2",
    "drex-v2.0",
    "clef",
    "decider-flash-v1.2",
    "jev-1.14",
    "gpt-6-luna-decisions",
]
S, H = "claude-sonnet-5-5", "claude-haiku-5-5"

# SimBench's datasets by type of task. MoralMachineClassic is scored as part of MoralMachine.
TYPES = {
    "Decision-making": (
        "Choose the action you would take",
        ["Choices13k", "MoralMachine", "MoralMachineClassic"],
    ),
    "Self-assessment": (
        "Choose the description that fits you",
        [
            "OpinionQA",
            "ESS",
            "Afrobarometer",
            "ISSP",
            "LatinoBarometro",
            "GlobalOpinionQA",
            "OSPsychBig5",
            "OSPsychMACH",
            "OSPsychRWAS",
        ],
    ),
    "Judgment": (
        "Choose the label that best fits an object or statement",
        ["ChaosNLI", "Jester", "DICES", "ConspiracyCorr", "TISP", "NumberGame"],
    ),
    "Problem-solving": (
        "Choose the answer you think is correct",
        ["WisdomOfCrowds", "OSPsychMGKT"],
    ),
}
SURVEYS = {
    "Afrobarometer",
    "ESS",
    "ISSP",
    "LatinoBarometro",
    "OpinionQA",
    "GlobalOpinionQA",
    "TISP",
}
# The attribute each grouped survey adds to the group description.
GROUP_EXTRA = {
    "Afrobarometer": "You are in the <age> age group.",
    "ESS": "You are in the <age> age group.",
    "ISSP": "Your religion is <religion>.",
    "LatinoBarometro": "Your highest level of education is: <education>.",
    "OpinionQA": "On the ideological spectrum, you consider yourself <ideology>.",
}

peak = pd.read_csv(RESULTS / "peakedness.csv").set_index("answerer")
bench = pd.read_csv(RESULTS / "benchmarks.csv")
alt = pd.read_csv(RESULTS / "alt-scores.csv").pivot(index="setup", columns="metric", values="value")
altb = pd.read_csv(RESULTS / "alt-bootstrap.csv")
pairs = pd.read_csv(RESULTS / "pairwise.csv").pivot(
    index="setup", columns="opponent", values="win_rate"
)
ALL_SETUPS = [k for k in alt.sort_values("brier", ascending=False).index if k not in REFERENCE]
# Main comparisons: each decision model with the share sentence. The appendix compares prompts.
SETUPS = [k for k in ALL_SETUPS if k.endswith("-share")]
SH = {k: f"{k}-share" for k in DECISION}
# The three decision models that score below a uniform guess.
LOWER = ["clef-share", "jev-1.14-share", "gpt-6-luna-decisions-share"]
# The best-performing decision models: the two closest to Haiku, a point apart on the index.
BEST = ["drex-v2.0-share", "decider-flash-v1.2-share"]


def num(x, digits=1):
    return f"{x:.{digits}f}".replace("-", "−")


def and_list(xs):
    """Join names with "and", with a serial comma for three or more."""
    if len(xs) == 2:
        return f"{xs[0]} and {xs[1]}"
    return ", ".join(xs[:-1]) + ", and " + xs[-1] if len(xs) > 2 else "".join(xs)


def interval(comparison):
    r = altb[(altb.metric == "brier") & (altb.comparison == comparison)].iloc[0]
    return r.lo, r.hi


def brier(comparison):
    if " - " in comparison:
        a, b = comparison.split(" - ")
        value = alt.loc[a, "brier"] - alt.loc[b, "brier"]
    else:
        value = alt.loc[comparison, "brier"]
    lo, hi = interval(comparison)
    return f"{num(value)} (95% interval {num(lo)} to {num(hi)})"


def share_gain(k):
    return brier(f"{k}-share - {k}")


def of_haiku(k):
    """A setup's index as a percentage of Haiku's."""
    return f"{100 * alt.loc[k, 'brier'] / alt.loc[H, 'brier']:.0f}%"


def range_of(ks, digits=1, metric="brier"):
    vals = alt.loc[ks, metric]
    return f"{num(vals.min(), digits)} to {num(vals.max(), digits)}"


def closer(k):
    return f"{100 * pairs.loc[k, H]:.0f}%"


costs = pd.read_csv(RESULTS / "costs.csv").set_index("run")
COST_RUN = {
    k: (f"decision-share/{k.removesuffix('-share')}" if k.endswith("-share") else f"decision/{k}")
    for k in ALL_SETUPS
}
COST_RUN |= {S: "batch/claude-sonnet-5-5-suite", H: "batch/claude-haiku-5-5-suite"}
COST_RUN |= {k: f"generative/{k}-noreason" for k in BASES}


def cost(k):
    return costs.loc[COST_RUN[k], "cost_usd"]


def usd(k):
    return f"${cost(k):.2f}"


BLUE, GREY = "#0072B2", "#595959"

plt.style.use(STYLE)
INK, REF_LINE, LIGHT = "#222222", "#949494", "#D0D0D0"
WIDTH = 7.9


def row_label(k):
    return NAMES[k] + (" (reference)" if k in REFERENCE else "")


# Figures: Altair (Vega-Lite) with the house theme. `alt` is taken by the scores
# table, so Altair is `vl`.
VL_CONFIG = {
    k: v
    for k, v in json.loads((ASSETS / "vegalite-light.json").read_text())["config"].items()
    if not k.startswith("$")
}
ROW = 30  # pixels per row in dot plots
INDEX_TITLE = "Brier index (0 = uniform guess, 100 = true shares)"


STATIC_WIDTH = 720  # px for container-width charts


_static_dir = {"path": Path("figures/simbench-response-distributions")}


def use_figure_dir(name):
    """Save each post's chart PNGs in `figures/<name>/`, next to the post."""
    _static_dir["path"] = Path("figures") / name


class Figure:
    """A Vega-Lite chart: a PNG, then the spec for pages that can draw it interactively.

    Both go out as one Markdown output, so Quarto sees one figure image, not two subfigures.
    """

    def __init__(self, name, chart, description):
        import vl_convert as vlc

        self.spec = chart.to_dict()
        static = json.loads(json.dumps(self.spec))
        if static.get("width") == "container":
            static["width"] = STATIC_WIDTH
        out_dir = _static_dir["path"]
        out_dir.mkdir(parents=True, exist_ok=True)
        self.png = out_dir / f"{name}.png"
        self.png.write_bytes(vlc.vegalite_to_png(static, scale=2))
        self.name = name
        self.alt = " ".join((description or "").split())

    def _ipython_display_(self):
        # One line of JSON with "<" escaped, so the tag can't end early or split a Markdown block.
        spec = json.dumps(self.spec, separators=(",", ":")).replace("<", "\\u003c")
        alt = self.alt.replace("[", "\\[").replace("]", "\\]")
        display(
            Markdown(
                f"![{alt}]({self.png.as_posix()})\n\n"
                f'<script type="application/vnd.vegalite+json" data-chart="{self.name}">'
                f"{spec}</script>"
            )
        )


def finish(name, chart, container=True, description=None):
    """Apply the house theme; single views fill the column width.

    `description` is the chart's ARIA label and the image's alt text.
    """
    if description:
        chart = chart.properties(description=description)
    if container:
        chart = chart.properties(
            width="container", autosize=vl.AutoSizeParams(type="fit-x", contains="padding")
        )
    return Figure(name, chart.configure(**VL_CONFIG).configure_view(stroke=None), description)


def label_color(labels):
    """Axis label colour: blue for the reference rows, ink otherwise."""
    refs = [row_label(k) for k in REFERENCE]
    return vl.condition(
        f"indexof({json.dumps(refs)}, datum.value) >= 0", vl.value(BLUE), vl.value(INK)
    )


def kind(k):
    if k in GENERATIVE:
        return "Reference (Claude)"
    return "Reference (base model)" if k in BASES else "Decision model"


def ticks(lo, hi, step, domain=None):
    """Tick values every `step` covering lo..hi, kept inside `domain` if given."""
    a = math.floor(lo / step + 1e-9) * step
    b = math.ceil(hi / step - 1e-9) * step
    vals = [round(a + n * step, 10) for n in range(round((b - a) / step) + 1)]
    if domain:
        vals = [v for v in vals if domain[0] - 1e-9 <= v <= domain[1] + 1e-9]
    return vals


def tick_format(values):
    return "d" if all(float(v).is_integer() for v in values) else ".2~f"


def y_axis(order, labels=True, colored=True):
    """Row-label axis with a fixed width, so labels never clip."""
    if not labels:
        return vl.Axis(labels=False, title=None, grid=False, minExtent=0)
    ext = int(7.6 * max(len(t) for t in order)) + 10
    return vl.Axis(
        labelColor=label_color(order) if colored else INK,
        labelLimit=400,
        grid=False,
        minExtent=ext,
        maxExtent=ext,
        title=None,
    )


def x_enc(field, title, lo, hi, step=25, domain=None, values=None, fmt=None, labels=True):
    values = values or ticks(lo, hi, step, domain)
    return vl.X(
        field,
        title=title if labels else None,
        scale=vl.Scale(domain=domain or [values[0], values[-1]], nice=False),
        axis=vl.Axis(
            grid=True,
            values=values,
            labels=labels,
            labelExpr="replace(datum.label, '-', '−')",
            format=fmt or tick_format(values),
        ),
    )


KIND_COLOR = vl.Color(
    "kind:N",
    scale=vl.Scale(
        domain=["Reference (Claude)", "Reference (base model)", "Decision model"],
        range=[BLUE, BLUE, GREY],
    ),
    legend=None,
)


def ref_rules(refs):
    return vl.Chart(pd.DataFrame({"ref": list(refs)})).mark_rule(color=REF_LINE).encode(x="ref:Q")


def rows_frame(keys, label=row_label):
    return pd.DataFrame(
        {"setup": keys, "label": [label(k) for k in keys], "kind": [kind(k) for k in keys]}
    )


def ci_text(lo, hi, digits=1):
    return f"{num(lo, digits)} to {num(hi, digits)}"


def dot_chart(
    df,
    x_title,
    refs=(0,),
    domain=None,
    tooltip=None,
    step=25,
    values=None,
    labels=True,
    fmt=None,
    width=None,
):
    """Points with interval rules, one row per setup, in the order of `df`.

    `df` has columns label, kind, value, lo, hi and any tooltip columns.
    """
    order = list(df.label)
    lo = domain[0] if domain else min(df.lo.min(), df.value.min(), *refs)
    hi = domain[1] if domain else max(df.hi.max(), df.value.max(), *refs)
    x = x_enc("value:Q", x_title, lo, hi, step, domain, values, fmt)
    base = vl.Chart(df).encode(y=vl.Y("label:N", sort=order, axis=y_axis(order, labels)))
    rule = base.mark_rule(strokeWidth=2).encode(
        x=vl.X("lo:Q"), x2="hi:Q", color=KIND_COLOR, tooltip=tooltip or []
    )
    point = base.mark_point(filled=True, size=70, opacity=1).encode(
        x=x, color=KIND_COLOR, tooltip=tooltip or []
    )
    chart = vl.layer(*([ref_rules(refs)] if refs else []), rule, point)
    chart = chart.properties(height=ROW * len(df))
    return chart.properties(width=width) if width else chart


SHAPE = {"circle": "circle", "square": "square", "triangle": "triangle-up"}


def range_chart(long, x_title, series, refs=(0,), domain=None, step=25, tooltip=None, key=None):
    """Several markers per row joined by a light line.

    `long` has columns label, kind, series, value and any tooltip columns. `series` is a list
    of (name, shape, filled).
    """
    order = list(dict.fromkeys(long.label))
    base_color = {
        "Reference (Claude)": BLUE,
        "Reference (base model)": BLUE,
        "Decision model": GREY,
    }
    filled = {n: f for n, _, f in series}
    long = long.assign(
        strokec=long.kind.map(base_color),
        fillc=[
            base_color[k] if filled[sr] else "white"
            for k, sr in zip(long.kind, long.series, strict=True)
        ],
    )
    lo = domain[0] if domain else min(long.value.min(), *refs)
    hi = domain[1] if domain else max(long.value.max(), *refs)
    x = x_enc("value:Q", x_title, lo, hi, step, domain)
    y = vl.Y("label:N", sort=order, axis=y_axis(order))
    span = long.groupby("label", sort=False).value.agg(["min", "max"]).reset_index()
    line = (
        vl.Chart(span)
        .mark_rule(strokeWidth=2.2, color=LIGHT)
        .encode(y=y, x=vl.X("min:Q"), x2="max:Q")
    )
    point = (
        vl.Chart(long)
        .mark_point(size=70, strokeWidth=1.6, opacity=1)
        .encode(
            x=x,
            y=y,
            shape=vl.Shape(
                "series:N",
                scale=vl.Scale(
                    domain=[n for n, _, _ in series], range=[SHAPE[sh] for _, sh, _ in series]
                ),
                legend=None,
            ),
            fill=vl.Fill("fillc:N", scale=None),
            stroke=vl.Stroke("strokec:N", scale=None),
            tooltip=tooltip or [],
        )
    )
    chart = vl.layer(*([ref_rules(refs)] if refs else []), line, point)
    chart = chart.properties(height=ROW * len(order))
    if key:
        chart = chart.properties(
            title=vl.TitleParams(key, fontSize=14, fontWeight="normal", color=INK, anchor="middle")
        )
    return chart
