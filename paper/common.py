"""Shared parts of the paper's figures and tables: loading the results, statistics, style, saving.

Nothing is trained here. Everything comes from the finished runs in results/session_*.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import stdtr, stdtrit

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from src import experiments, splits  # noqa: E402

SESSIONS = ("session_A", "session_B", "session_C", "session_custom")

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load():
    """One row per planned run of every experiment, with its settings, labels and scores."""
    folders = [REPO / "results" / name for name in SESSIONS]
    results = pd.concat([pd.read_csv(folder / "runs.csv") for folder in folders])
    results = results.drop(columns="experiment").set_index("run_id")
    choices = {"learning_rate": json.loads(
        (folders[0] / "chosen_settings.json").read_text())["learning_rate"],
        "rounds": experiments.DEFAULT_ROUNDS}
    for folder in folders:
        path = folder / "chosen_tuning.json"
        if path.exists():
            choices.update(json.loads(path.read_text()))
    random_splits = pd.read_csv(folders[0] / "random_splits.csv").to_dict("records")
    rows = []
    for name in experiments.EXPERIMENTS:
        for run in experiments.runs_for(name, choices, random_splits):
            rows.append({"experiment": name, "part": run.part, "category": run.category,
                         "run_id": run.run_id})
    runs = pd.DataFrame(rows)
    missing = set(runs.run_id) - set(results.index)
    if missing:
        raise SystemExit(f"{len(missing)} runs are missing from results/.")
    runs = runs.join(results, on="run_id")
    used = set(runs.run_id)
    curves = pd.concat([pd.read_csv(folder / "curves.csv") for folder in folders])
    curves = curves[curves.run_id.isin(used)]
    return runs, curves, choices, random_splits


RUNS, CURVES, CHOICES, RANDOM_SPLITS = load()


def load_matrices(run_ids):
    """Test confusion matrices of the last three checks, added up, per run."""
    wanted, found = set(run_ids), {}
    for name in SESSIONS:
        with np.load(REPO / "results" / name / "confusion.npz") as stored:
            for run_id in wanted & set(stored.files):
                found[run_id] = stored[run_id][3:].sum(axis=0).astype(float)
    return found


TAIL, HEAD, ALL = "test_tail_f1", "test_head_recall", "test_overall_accuracy"
EARLY = "early_test_tail_f1"
MEASURES = {TAIL: "Tail F1", EARLY: "Tail F1, early", HEAD: "Head recall", ALL: "Overall accuracy"}
SCENARIOS = ("Strong Focus", "Distributed Tails", "Tail on Large", "Proportional")
KINDS = ("One epoch", "8 fixed steps")


def scores(experiment, scenario, beta, measure=TAIL, part=None, category=None):
    """Scores per seed of one condition."""
    rows = RUNS[(RUNS.experiment == experiment) & (RUNS.scenario == scenario)
                & (RUNS.beta == beta)]
    if part is not None:
        rows = rows[rows.part == part]
    if category is not None:
        rows = rows[rows.category == category]
    series = rows.set_index("seed")[measure].sort_index()
    if series.empty or not series.index.is_unique:
        raise ValueError(f"Not one run per seed: {experiment}, {scenario}, {beta}, {part}, "
                         f"{category}: {len(series)} runs")
    return series


def gains(experiment, scenario, measure=TAIL, part=None, category=None):
    """Uniform minus weighted, per seed."""
    return (scores(experiment, scenario, 0.0, measure, part, category)
            - scores(experiment, scenario, 1.0, measure, part, category))


def split_gains():
    """One row per random split of E2: change in tail share, and gains averaged over 3 repeats."""
    rows = RUNS[RUNS.experiment == "E2"]
    table = rows.pivot_table(index=["category", "seed"], columns="beta",
                             values=[TAIL, EARLY, "tail_share_percent"])
    groups = {f"split {int(row['split'])}": row["group"] for row in RANDOM_SPLITS}
    result = []
    for name, part in table.groupby("category"):
        gain = part[TAIL][0.0] - part[TAIL][1.0]
        early = part[EARLY][0.0] - part[EARLY][1.0]
        share = part["tail_share_percent"].mean()
        result.append({"split": int(name.split()[1]), "group": groups[name],
                       "share_weighted": share[1.0], "share_uniform": share[0.0],
                       "change": share[0.0] / share[1.0], "gain": gain.mean(),
                       "lowest": gain.min(), "highest": gain.max(), "early_gain": early.mean()})
    return pd.DataFrame(result)


def curve(run_ids, measure="tail_f1"):
    """Validation scores: rounds x runs."""
    rows = CURVES[CURVES.run_id.isin(set(run_ids))]
    return rows.pivot_table(index="round", columns="run_id", values=measure)


def curves_of(experiment, scenario, beta, part=None, category=None, measure="tail_f1"):
    """Validation scores: rounds x seeds."""
    rows = RUNS[(RUNS.experiment == experiment) & (RUNS.scenario == scenario)
                & (RUNS.beta == beta)]
    if part is not None:
        rows = rows[rows.part == part]
    if category is not None:
        rows = rows[rows.category == category]
    return curve(rows.run_id, measure).rename(columns=rows.set_index("run_id").seed)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def interval(values):
    """Average and half the width of its 95% confidence interval."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    return values.mean(), stdtrit(n - 1, 0.975) * values.std(ddof=1) / np.sqrt(n)


def interval_rows(table):
    """The same for every row of a table (rounds x seeds)."""
    n = table.shape[1]
    return table.mean(axis=1), stdtrit(n - 1, 0.975) * table.std(axis=1, ddof=1) / np.sqrt(n)


def p_value(differences):
    """Two-sided paired t-test."""
    values = np.asarray(differences, dtype=float)
    t = values.mean() / (values.std(ddof=1) / np.sqrt(len(values)))
    return 2 * stdtr(len(values) - 1, -abs(t))


def holm(p_values):
    """Holm's correction for testing many differences at once."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty(len(p))
    result[order] = np.minimum(corrected, 1)
    return result


def swap_parts(part, scenarios_used, measure=TAIL):
    """E5: the gain per seed, and its two parts (class influence, averaging itself)."""
    version = {name: sum(scores("E5", scenario, beta, measure, part, name)
                         for scenario in scenarios_used) / len(scenarios_used)
               for name, (beta, _) in experiments.E5_VERSIONS.items()}
    a, b, c, d = (version[name] for name in "ABCD")
    return b - a, ((c - a) + (b - d)) / 2, ((b - c) + (d - a)) / 2


def extra_gain(steps, rounds):
    """E6 part B: Strong Focus gain minus Distributed Tails gain, per seed."""
    category = f"{steps} step{'s' if steps > 1 else ''} x {rounds} rounds"
    return (gains("E6", "Strong Focus", part="B", category=category)
            - gains("E6", "Distributed Tails", part="B", category=category))


STEPS_AND_ROUNDS = ((1, 3200), (2, 1600), (4, 800), (8, 400), (16, 200))

# ---------------------------------------------------------------------------
# Style. Blue is always weighted averaging and orange is always uniform averaging.
# ---------------------------------------------------------------------------

INK, GREY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WEIGHTED, UNIFORM = "#257de0", "#f47230"
GAIN = "#6a4ce2"                # a gain in the main scenario
AVERAGING = {1.0: ("Weighted averaging", WEIGHTED, "o"), 0.0: ("Uniform averaging", UNIFORM, "s")}
SCENARIO_STYLE = {
    "Strong Focus": ("#6a4ce2", "o"), "Distributed Tails": ("#00b894", "s"),
    "Tail on Large": ("#f2a600", "^"), "Proportional": ("#ec4647", "D"),
}
ONE_COLUMN, TWO_COLUMNS = 3.5, 7.2       # inches, the usual widths in a journal

plt.rcParams.update({
    "figure.facecolor": "white", "savefig.facecolor": "white", "font.size": 8.5,
    "font.family": "DejaVu Sans", "text.color": INK, "axes.titlesize": 9,
    "axes.titlelocation": "left", "axes.labelcolor": INK, "axes.labelsize": 8.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "xtick.color": GREY, "ytick.color": GREY,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "grid.color": GRID, "grid.linewidth": 0.7,
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "legend.frameon": False,
    "legend.fontsize": 8, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
})

FIGURES, TABLES = {}, {}         # name -> information for the gallery


def save_figure(fig, name, title, caption, group, pick=""):
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=300)
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    FIGURES[name] = {"title": title, "caption": caption, "group": group, "pick": pick}


def dot(axis, x, y, color, marker="o", size=6, **more):
    """A marker with a white ring, so that it stays readable on top of lines."""
    return axis.plot(x, y, marker=marker, color=color, markersize=size, markeredgecolor="white",
                     markeredgewidth=0.8, linestyle="none", zorder=4, **more)


def whisker(axis, x, low, high, color, vertical=True, width=1.4):
    if vertical:
        axis.plot([x, x], [low, high], color=color, linewidth=width, zorder=3,
                  solid_capstyle="butt")
    else:
        axis.plot([low, high], [x, x], color=color, linewidth=width, zorder=3,
                  solid_capstyle="butt")


def band(axis, table, color, label=None, style="-"):
    """Average line with its 95% confidence band."""
    average, half = interval_rows(table)
    axis.plot(average.index, average, color=color, label=label, linestyle=style)
    axis.fill_between(average.index, average - half, average + half, color=color, alpha=0.15,
                      linewidth=0)


def zero_line(axis, vertical=False):
    (axis.axvline if vertical else axis.axhline)(0, color=GREY, linewidth=1, zorder=1)


def legend_below(fig, axis, columns=4):
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), loc="outside lower center", ncols=columns)
