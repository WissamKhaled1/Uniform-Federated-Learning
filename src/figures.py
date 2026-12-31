"""All tables and figures: those of the data cell and those of the results cell.

Every figure is saved as PNG in figures/ and every table as CSV in tables/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from src import experiments, scoring
from src.splits import LOWERS_TO, RAISES_FROM

QUICK_TEXT = "QUICK TEST: numbers mean nothing"
INK, GREY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#dc3c3d"

# A scenario keeps its colour and its marker in every figure.
SCENARIO_STYLE = {
    "Strong Focus": (BLUE, "o"),
    "Distributed Tails": (ORANGE, "s"),
    "Tail on Large": (AQUA, "^"),
    "Proportional": (YELLOW, "D"),
}
VERSION_STYLE = {
    "A": (BLUE, "A: weighted"),
    "B": (ORANGE, "B: uniform"),
    "C": (AQUA, "C: weighted, influence of uniform"),
    "D": (YELLOW, "D: uniform, influence of weighted"),
}
AVERAGING_NAMES = {1.0: "Weighted averaging", 0.0: "Uniform averaging"}
BLUE_SCALE = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", BLUE, "#0e3d7e"])
RED_TO_BLUE = LinearSegmentedColormap.from_list("red_to_blue", [RED, "#efefef", BLUE])
GAIN_AXIS = "Gain in tail F1 (points)\nabove 0: uniform wins"

STYLE = {
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.labelcolor": GREY, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "xtick.color": GREY,
    "ytick.color": GREY, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "lines.markersize": 7, "legend.frameon": False,
}


def plot_style():
    return plt.rc_context(STYLE)


# ---------------------------------------------------------------------------
# Pictures of the data cell
# ---------------------------------------------------------------------------

def show_sample_images(data, per_class=3, max_classes=10):
    """A few training images of the first classes."""
    n_shown = min(data.n_classes, max_classes)
    with plot_style():
        fig, axes = plt.subplots(per_class, n_shown, figsize=(1.35 * n_shown, 1.4 * per_class),
                                 layout="constrained", squeeze=False)
        for column in range(n_shown):
            for row in range(per_class):
                image = data.images[data.candidates[column][row]]
                axes[row, column].imshow(image, cmap="gray" if image.ndim == 2 else None)
                axes[row, column].set_axis_off()
            axes[0, column].set_title(data.class_names[column], fontsize=8, loc="center")
        extra = ""
        if n_shown < data.n_classes:
            extra = f" (first {n_shown} of {data.n_classes} classes)"
        fig.suptitle(f"{data.name}: sample training images{extra}")
        plt.show()
        plt.close(fig)


def show_class_counts(data, split):
    """Training images per class, for one example seed."""
    counts, tails = split["table"].sum(axis=0), set(split["tails"])
    is_tail = np.array([c in tails for c in range(data.n_classes)])
    places = np.arange(data.n_classes)
    with plot_style():
        fig, axis = plt.subplots(figsize=(10, 3.2), layout="constrained")
        axis.bar(places[~is_tail], counts[~is_tail], width=0.6, color=BLUE, label="Head classes")
        axis.bar(places[is_tail], counts[is_tail], width=0.6, color=ORANGE, label="Tail classes")
        axis.set_ylabel("Training images")
        axis.grid(axis="y")
        if data.n_classes <= 47:
            axis.set_xticks(places, data.class_names, rotation=45 if data.n_classes <= 10 else 0,
                            ha="right" if data.n_classes <= 10 else "center")
        else:
            axis.set_xlabel("Class number")
        fig.legend(loc="outside upper right", ncols=2)
        fig.suptitle(f"{data.name}: images per class, example seed", x=0.01, ha="left")
        plt.show()
        plt.close(fig)
    print(f"Held out from training: {len(data.validation_ids):,} validation images and "
          f"{len(data.test_ids):,} test images.")


def show_client_grids(data, example_splits):
    """Who holds which classes: one grid per scenario, with the client sizes on the left."""
    n = len(example_splits)
    columns = min(n, 3)
    rows = -(-n // columns)
    with plot_style():
        fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.9 * rows),
                                 layout="constrained", squeeze=False)
        for axis in axes.flat[n:]:
            axis.set_axis_off()
        picture = None
        for axis, (scenario, split) in zip(axes.flat, example_splits.items()):
            table = split["table"]
            order = np.concatenate([split["tails"], split["heads"]])
            percent = 100 * table[:, order] / table.sum(axis=0)[order]
            picture = axis.imshow(percent, cmap=BLUE_SCALE, vmin=0, vmax=100, aspect="auto",
                                  interpolation="nearest")
            axis.axvline(len(split["tails"]) - 0.5, color=INK, linewidth=1)
            axis.set_title(scenario)
            if len(table) <= 13:
                axis.set_yticks(range(len(table)), [f"Client {k} ({size} images)" for k, size
                                                    in enumerate(split["sizes"])], fontsize=7)
            axis.set_xticks([(len(split["tails"]) - 1) / 2,
                             len(split["tails"]) + (len(split["heads"]) - 1) / 2],
                            ["tail classes", "head classes"])
        fig.colorbar(picture, ax=axes, label="% of the class held by the client", shrink=0.7)
        fig.suptitle(f"{data.name}: which client holds which classes", x=0.01, ha="left")
        plt.show()
        plt.close(fig)


# ---------------------------------------------------------------------------
# Saving and showing results
# ---------------------------------------------------------------------------

class Output:
    """Saves and shows tables and figures, and marks everything of a quick test."""

    def __init__(self, folder, quick, results, homes, curves):
        self.figures, self.tables = Path(folder) / "figures", Path(folder) / "tables"
        self.figures.mkdir(exist_ok=True)
        self.tables.mkdir(exist_ok=True)
        self.quick, self.results, self.homes = quick, results, homes
        self.curves = curves          # run ID -> {round: validation scores}

    def missing_text(self, runs):
        """Say which runs a figure still misses, and which session makes them."""
        missing = {run.run_id for run in runs if run.run_id not in self.results}
        if not missing:
            return ""
        counts = {}
        for run_id in missing:
            home = self.homes.get(run_id, "?")
            counts[home] = counts.get(home, 0) + 1
        session_of = {name: letter for letter, names in experiments.SESSIONS.items()
                      for name in names}
        parts = [f"{counts[name]} of {name} (session {session_of.get(name, '?')})"
                 for name in experiments.EXPERIMENTS if name in counts]
        return "Runs missing from this figure: " + ", ".join(parts)

    def figure(self, fig, name, title, runs):
        note = self.missing_text(runs)
        if name.split("_")[0] not in ("E2", "E5", "E6", "verdicts"):
            title += " (supporting evidence)"       # only P1, P2 and P3 are formal tests
        fig.suptitle(f"{QUICK_TEXT}\n{title}" if self.quick else title, x=0.01, ha="left",
                     color=RED if self.quick else INK)
        if note:
            fig.supxlabel(note, fontsize=8, color=RED)
        fig.savefig(self.figures / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.show()
        plt.close(fig)

    def table(self, table, name, title, shown=None):
        """Save the whole table, and show it (or only the rows in 'shown')."""
        if table.empty:
            return
        saved = table.copy()
        if self.quick:
            saved.insert(0, "warning", QUICK_TEXT)
        saved.to_csv(self.tables / f"{name}.csv", index=False)
        shown = table if shown is None else shown
        if self.quick:
            title = f"{QUICK_TEXT}. {title}"
        # Leave out columns that are empty for this experiment.
        filled = [c for c in shown.columns if not shown[c].isin(["", None]).all()]
        text = shown[filled].rename(columns=lambda c: str(c).replace("_", " ").capitalize())
        text = text.to_html(index=False, na_rep="", float_format=lambda value: f"{value:.1f}")
        display(HTML(f"<h4>{title}</h4>{text}"))


# ---------------------------------------------------------------------------
# Building blocks for figures
# ---------------------------------------------------------------------------

def tail_gains(gains, measure="Tail F1", **wanted):
    """The rows of the gain table about tail F1, for example with scenario='Strong Focus'."""
    if gains.empty:
        return gains
    rows = gains[gains["measure"] == measure]
    for column, value in wanted.items():
        rows = rows[rows[column] == value]
    return rows


def interval_sizes(rows):
    """Lengths of the error bars below and above each average. 0 without an interval."""
    low = pd.to_numeric(rows["low"]).fillna(rows["gain"])
    high = pd.to_numeric(rows["high"]).fillna(rows["gain"])
    return np.array([rows["gain"] - low, high - rows["gain"]], dtype=float)


def empty_note(axis):
    axis.text(0.5, 0.5, "No finished runs yet", transform=axis.transAxes, ha="center", color=GREY)


def gain_lines(axis, gains, scenarios, x_of, **wanted):
    """One line of gains per scenario, with 95% intervals."""
    drawn = False
    for scenario in scenarios:
        rows = tail_gains(gains, scenario=scenario, **wanted)
        if rows.empty:
            continue
        x = np.array([x_of(category) for category in rows["category"]], dtype=float)
        order = np.argsort(x)
        color, marker = SCENARIO_STYLE[scenario]
        axis.errorbar(x[order], rows["gain"].to_numpy(dtype=float)[order],
                      yerr=interval_sizes(rows)[:, order], color=color, marker=marker,
                      elinewidth=1, capsize=3, markeredgecolor="white", label=scenario)
        drawn = True
    if not drawn:
        empty_note(axis)
    axis.axhline(0, color=GREY, linewidth=1)
    axis.grid(axis="y")


def number_ticks(axis, values, names=None):
    """Put axis marks at exactly these values, also on a logarithmic axis."""
    axis.set_xticks(values, names or [f"{value:g}" for value in values])
    axis.minorticks_off()


def one_legend(fig, axes, columns=4):
    """One legend for the whole figure, without repeats."""
    entries = {}
    for axis in np.atleast_1d(axes).flat:
        for handle, name in zip(*axis.get_legend_handles_labels()):
            entries.setdefault(name, handle)
    if entries:
        fig.legend(entries.values(), entries.keys(), loc="outside lower center", ncols=columns)


# ---------------------------------------------------------------------------
# One figure per experiment
# ---------------------------------------------------------------------------

def figure_e1(runs, gains, output, random_splits):
    """Tail F1 against beta, one line per scenario, with the pooled model as a dashed line."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    pooled = scoring.average_of([run for run in runs if run.settings["scenario"] == "Pooled"],
                                output.results, "test_tail_f1")
    for axis, part in zip(axes, experiments.LOCAL_KINDS):
        for scenario, (color, marker) in SCENARIO_STYLE.items():
            points = {}
            for beta in (-1.0, -0.5, 0.0, 0.5, 1.0):
                chosen = [run for run in runs if run.part == part and
                          run.settings["scenario"] == scenario and run.settings["beta"] == beta]
                average = scoring.average_of(chosen, output.results, "test_tail_f1")
                if average is not None:
                    points[beta] = average
            axis.plot(list(points), list(points.values()), color=color, marker=marker,
                      markeredgecolor="white", label=scenario)
        if pooled is not None:
            axis.axhline(pooled, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)),
                         label=f"Pooled model ({pooled:.1f}%)")
        axis.set_title(part)
        axis.set_xlabel("Beta   (-1: small clients count most, 0: uniform, 1: weighted)")
        number_ticks(axis, (-1, -0.5, 0, 0.5, 1))
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    one_legend(fig, axes, columns=5)
    output.figure(fig, "E1_beta", "E1: tail F1 for every way of weighting the clients", runs)
    output.table(scoring.pooled_table(runs, output.results), "E1_against_pooled_model",
                 "E1: tail F1 compared with the pooled model")
    for part in experiments.LOCAL_KINDS:
        curves_extra("E1", [run for run in runs if run.part == part], output, part)


def figure_e2(runs, gains, output, random_splits):
    """The central figure: gain against the change in tail share, one dot per split.

    Every dot is the average over the repeats of that split.
    """
    split_info = {f"split {int(row['split'])}": row for row in random_splits}
    rows = tail_gains(gains)
    fig, axis = plt.subplots(figsize=(7.5, 5), layout="constrained")
    axis.axvspan(LOWERS_TO, RAISES_FROM, color="#f3f3f3", zorder=0)
    axis.axhline(0, color=GREY, linewidth=1)
    axis.axvline(1, color=GREY, linewidth=1)
    not_counted = "Change too small, not counted"
    groups = {"Tail share predicts the winner": (BLUE, "o", [], []),
              "Tail share does not predict the winner": (ORANGE, "X", [], []),
              not_counted: ("#9c9c9c", "s", [], [])}
    for category, gain in zip(rows.get("category", []), rows.get("gain", [])):
        change = float(split_info[category]["change"])
        if split_info[category]["group"] == "in between":
            name = not_counted
        elif np.sign(gain) == np.sign(change - 1):
            name = "Tail share predicts the winner"
        else:
            name = "Tail share does not predict the winner"
        groups[name][2].append(change)
        groups[name][3].append(gain)
    for name, (color, marker, x, y) in groups.items():
        axis.scatter(x, y, s=60, color=color, marker=marker, edgecolors="white", linewidths=1,
                     label=f"{name} ({len(x)})", zorder=3)
    axis.set_xscale("log")
    changes = [float(row["change"]) for row in random_splits]
    marks = [m for m in (0.1, 0.2, 0.3, 0.5, 0.8, 1, 1.5, 2, 3, 5, 10)
             if min(changes) / 1.5 <= m <= max(changes) * 1.5]
    number_ticks(axis, marks)
    axis.set_xlabel("Tail share under uniform divided by tail share under weighted\n"
                    "right of 1: uniform gives the tail classes more influence")
    axis.set_ylabel(GAIN_AXIS)
    axis.grid(axis="y")
    one_legend(fig, axis, columns=1)
    output.figure(fig, "E2_tail_share", "E2: does the change in tail share predict the winner?",
                  runs)


def figure_e3(runs, gains, output, random_splits):
    """Grid of gains: size ratio by focus."""
    ratios, focuses = experiments.E3_RATIOS, experiments.E3_FOCUSES
    found = {row["category"]: row for _, row in tail_gains(gains).iterrows()}
    grid = np.full((len(focuses), len(ratios)), np.nan)
    fig, axis = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for i, focus in enumerate(focuses):
        for j, ratio in enumerate(ratios):
            row = found.get(f"ratio {ratio}, focus {focus:.0%}")
            if row is not None:
                grid[i, j] = row["gain"]
    largest = max(np.nanmax(np.abs(grid)) if np.isfinite(grid).any() else 0, 1)
    picture = axis.imshow(grid, cmap=RED_TO_BLUE, norm=TwoSlopeNorm(0, -largest, largest),
                          aspect="auto", origin="lower")
    for (i, j), gain in np.ndenumerate(grid):
        text = "missing"
        if np.isfinite(gain):
            label = found[f"ratio {ratios[j]}, focus {focuses[i]:.0%}"]["label"]
            text = f"{gain:+.1f}\n{label}"
        axis.text(j, i, text, ha="center", va="center", fontsize=9,
                  color="white" if np.isfinite(gain) and abs(gain) > 0.85 * largest else INK)
    axis.set_xticks(range(len(ratios)), [f"{ratio}" for ratio in ratios])
    axis.set_yticks(range(len(focuses)), [f"{focus:.0%}" for focus in focuses])
    axis.set_xlabel("Size ratio (images of a large client / images of a small client)")
    axis.set_ylabel("Focus (part of each tail class\nheld by the small clients)")
    fig.colorbar(picture, ax=axis, label="Gain in tail F1 (points)")
    output.figure(fig, "E3_size_ratio_and_focus",
                  "E3: gain of uniform (blue) or weighted (red) averaging", runs)


def figure_e4(runs, gains, output, random_splits):
    """Gain against the global imbalance, one line per scenario."""
    fig, axis = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    gain_lines(axis, gains, ("Strong Focus", "Tail on Large", "Proportional"),
               lambda category: int(category.split(":")[0]))
    axis.set_xscale("log")
    number_ticks(axis, (10, 20, 50, 100), list(experiments.E4_LEVELS))
    axis.set_xlabel("Images per head class : images per tail class")
    axis.set_ylabel(GAIN_AXIS)
    one_legend(fig, axis)
    output.figure(fig, "E4_imbalance", "E4: gain of uniform averaging and global imbalance", runs)
    output.table(scoring.pooled_table(runs, output.results), "E4_against_pooled_model",
                 "E4: tail F1 compared with the pooled model")


def figure_e5(runs, gains, output, random_splits):
    """Bars for versions A, B, C and D, per scenario."""
    scenarios = ("Strong Focus", "Distributed Tails", "Tail on Large")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for axis, part in zip(axes, experiments.LOCAL_KINDS):
        for place, (version, (color, name)) in enumerate(VERSION_STYLE.items()):
            for number, scenario in enumerate(scenarios):
                chosen = [run for run in runs if run.part == part and run.category == version
                          and run.settings["scenario"] == scenario]
                average = scoring.average_of(chosen, output.results, "test_tail_f1")
                x = number + (place - 1.5) * 0.2
                if average is None:
                    axis.text(x, 0, "missing", rotation=90, ha="center", va="bottom", color=GREY)
                    continue
                axis.bar(x, average, width=0.17, color=color, label=name)
                axis.text(x, average, f"{average:.0f}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(range(len(scenarios)), scenarios)
        axis.set_title(f"{part} ({'main test' if part == '8 fixed steps' else 'check'})")
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    one_legend(fig, axes, columns=4)
    output.figure(fig, "E5_swap", "E5: what happens when the class influence is swapped", runs)
    output.table(scoring.swap_table(runs, output.results), "E5_differences",
                 "E5: differences in tail F1 between the versions")


def figure_e6(runs, gains, output, random_splits):
    """Gain against the amount of local training, for versions A, B and C."""
    titles = {"A": "A: same number of rounds (200)", "B": "B: 3,200 steps in total (used for P3)",
              "C": "C: epochs, 200 rounds"}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True, layout="constrained")
    for axis, (part, title) in zip(axes, titles.items()):
        gain_lines(axis, gains, ("Strong Focus", "Distributed Tails"),
                   lambda category: int(category.split()[0]), part=part)
        axis.set_title(title)
        if part == "C":
            axis.set_xlabel("Local epochs per round")
            number_ticks(axis, (1, 2, 3))
        else:
            axis.set_xlabel("Local steps per round")
            axis.set_xscale("log", base=2)
            number_ticks(axis, (1, 2, 4, 8, 16))
    axes[0].set_ylabel(GAIN_AXIS)
    one_legend(fig, axes)
    output.figure(fig, "E6_local_training", "E6: gain of uniform averaging and local training",
                  runs)


def figure_bars(name, file_name, title, extra=None):
    """Make a function that draws bars of gain with intervals, one panel per scenario."""

    def draw(runs, gains, output, random_splits):
        planned = [run for run in runs if scoring.is_plain_comparison(run)]
        categories = list(dict.fromkeys(run.category for run in planned))
        scenarios = list(dict.fromkeys(run.settings["scenario"] for run in planned))
        fig, axes = plt.subplots(1, len(scenarios), sharex=True, sharey=True, squeeze=False,
                                 figsize=(4.6 * len(scenarios), 1.9 + 0.45 * len(categories)),
                                 layout="constrained")
        for axis, scenario in zip(axes[0], scenarios):
            rows = tail_gains(gains, scenario=scenario)
            if rows.empty:
                empty_note(axis)
            else:
                places = [categories.index(category) for category in rows["category"]]
                axis.barh(places, rows["gain"], height=0.5, color=SCENARIO_STYLE[scenario][0],
                          xerr=interval_sizes(rows),
                          error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
                early = tail_gains(gains, measure=scoring.EARLY_TAIL_F1, scenario=scenario)
                axis.scatter(early["gain"], [categories.index(c) for c in early["category"]],
                             marker="D", s=36, facecolor="white", edgecolor=INK, zorder=3,
                             label="Gain after a quarter of the rounds")
            axis.axvline(0, color=GREY, linewidth=1)
            axis.set_title(scenario)
            axis.set_xlabel("Gain in tail F1 (points)\nright of 0: uniform wins")
            axis.grid(axis="x")
        axes[0, 0].set_yticks(range(len(categories)), categories)
        axes[0, 0].set_ylim(len(categories) - 0.4, -0.6)
        one_legend(fig, axes)
        output.figure(fig, file_name, f"{name}: {title}", runs)
        if extra:
            extra(name, runs, output)

    return draw


def pooled_extra(name, runs, output):
    output.table(scoring.pooled_table(runs, output.results), f"{name}_against_pooled_model",
                 f"{name}: tail F1 compared with the pooled model")


def curves_extra(name, runs, output, part=""):
    """Tail F1 during training: one thin line per seed and a thick line for the average."""
    scenarios = list(dict.fromkeys(run.settings["scenario"] for run in runs))
    width = 5 if len(scenarios) <= 2 else 3.6
    fig, axes = plt.subplots(1, len(scenarios), figsize=(width * len(scenarios), 4.2),
                             sharey=True, layout="constrained", squeeze=False)
    for axis, scenario in zip(axes[0], scenarios):
        drawn = False
        for beta, version in ((1.0, "A"), (0.0, "B")):
            color, label = VERSION_STYLE[version][0], AVERAGING_NAMES[beta]
            curves = [output.curves[run.run_id] for run in runs
                      if run.settings["scenario"] == scenario and run.settings["beta"] == beta
                      and run.run_id in output.results and run.run_id in output.curves]
            if not curves:
                continue
            lines = pd.DataFrame([{number: check["tail_f1"] for number, check in curve.items()}
                                  for curve in curves]).sort_index(axis=1).astype(float)
            for _, line in lines.iterrows():
                axis.plot(lines.columns, line, color=color, linewidth=0.8, alpha=0.4)
            axis.plot(lines.columns, lines.mean(), color=color, label=label)
            drawn = True
        if not drawn:
            empty_note(axis)
        axis.set_title(scenario)
        axis.set_xlabel("Round")
        axis.grid(axis="y")
    axes[0, 0].set_ylabel("Validation tail F1 (%)")
    one_legend(fig, axes)
    file_name, title = f"{name}_curves", f"{name}: tail F1 during training"
    if part:
        file_name, title = f"{file_name}_{part.replace(' ', '_')}", f"{title}, {part.lower()}"
    output.figure(fig, file_name, title, runs)


FIGURES = {
    "E1": figure_e1, "E2": figure_e2, "E3": figure_e3, "E4": figure_e4, "E5": figure_e5,
    "E6": figure_e6,
    "E7": figure_bars("E7", "E7_algorithms", "gain of uniform averaging per algorithm"),
    "E8": figure_bars("E8", "E8_participation", "gain of uniform averaging and participation"),
    "E9": figure_bars("E9", "E9_number_of_clients",
                      "gain of uniform averaging and number of clients"),
    "E10": figure_bars("E10", "E10_datasets", "gain of uniform averaging per dataset",
                       extra=pooled_extra),
    "E11": figure_bars("E11", "E11_small_cnn", "gain of uniform averaging with a small CNN",
                       extra=curves_extra),
}


# ---------------------------------------------------------------------------
# Tables of the trial runs, and the predictions
# ---------------------------------------------------------------------------

def show_trial(experiment, runs, output):
    """Validation accuracy of the trial runs. Test scores do not exist for them."""
    averages = {}
    for run in runs:
        if experiment == "E7 tuning":
            key = (run.part, experiments.beta_name(run.settings["beta"]), run.category)
        else:
            key = (run.category,)
        averages.setdefault(key, []).append(run)
    names = ["algorithm", "averaging", "value"] if experiment == "E7 tuning" else ["value"]
    rows = []
    for key, group in averages.items():
        average = scoring.average_of(group, output.results, "val_overall_accuracy")
        rows.append({**dict(zip(names, key)), "validation_overall_accuracy": average,
                     "finished_runs": sum(run.run_id in output.results for run in group),
                     "planned_runs": len(group)})
    output.table(pd.DataFrame(rows), f"{experiment.replace(' ', '_')}_choices",
                 f"{experiment}: validation images only")


def show_predictions(runs_by_experiment, output, random_splits):
    """The verdict on each prediction whose experiment is part of this session."""
    verdicts = []
    if "E2" in runs_by_experiment:
        verdicts.append(scoring.test_p1(runs_by_experiment["E2"], output.results, random_splits))
    if "E5" in runs_by_experiment:
        verdicts.append(scoring.test_p2(runs_by_experiment["E5"], output.results))
    if "E6" in runs_by_experiment:
        verdicts.append(scoring.test_p3(runs_by_experiment["E6"], output.results))
    if not verdicts:
        print("This session has no experiment that tests a prediction.")
        return
    output.table(pd.DataFrame(verdicts), "predictions", "The three predictions")
    draw_verdict_page(verdicts, output)
    print("Only P1, P2 and P3 are formal tests. Everything else is supporting evidence.")


def draw_verdict_page(verdicts, output):
    """One page with a block of text per prediction."""
    fig, axes = plt.subplots(len(verdicts), 1, figsize=(9, 1.9 * len(verdicts) + 0.6),
                             layout="constrained", squeeze=False)
    for axis, item in zip(axes[:, 0], verdicts):
        axis.set_axis_off()
        axis.set(xlim=(0, 1), ylim=(0, 1))
        axis.text(0, 0.95, f"{item['prediction']}   {item['verdict']}", fontsize=13,
                  fontweight="bold", va="top")
        axis.text(0, 0.68, wrapped(f"Prediction: {item['claim']}."), color=GREY, va="top")
        axis.text(0, 0.32, wrapped(f"Result: {item['details']}"), va="top")
    output.figure(fig, "verdicts", "Verdicts on the three predictions", runs=[])


def wrapped(text, width=105):
    """Break a long text into lines."""
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            lines.append(line)
            line = ""
        line = f"{line} {word}".strip()
    return "\n".join([*lines, line])


# ---------------------------------------------------------------------------
# Everything together
# ---------------------------------------------------------------------------

def show_everything(runs_by_experiment, results, random_splits, folder, quick, homes, curves):
    """Make all tables and figures. A problem in one of them does not stop the others."""
    output = Output(folder, quick, results, homes, curves)
    with plot_style():
        for experiment, runs in runs_by_experiment.items():
            display(HTML(f"<h3>{experiment}: {experiments.EXPERIMENTS[experiment]}</h3>"))
            try:
                show_experiment(experiment, runs, output, random_splits)
            except Exception as error:
                plt.close("all")
                print(f"The figure or table of {experiment} failed: {type(error).__name__}: "
                      f"{error}. The results are saved. Please tell the coding agent.")
        show_predictions(runs_by_experiment, output, random_splits)
    n_diverged = sum(str(row.get("diverged")) == "True" for row in results.values())
    if n_diverged:
        print(f"Note: in {n_diverged} runs the training broke down (its numbers became infinite). "
              "They are marked in the column 'diverged' of runs.csv.")


def show_experiment(experiment, runs, output, random_splits):
    if experiment in experiments.TRIAL_EXPERIMENTS:
        show_trial(experiment, runs, output)
        return
    gains = scoring.gain_table(runs, output.results)
    FIGURES[experiment](runs, gains, output, random_splits)
    # The 40 splits of E2 would fill the page, so only their final tail F1 is shown.
    shown = tail_gains(gains) if experiment == "E2" else None
    output.table(gains, f"{experiment}_gains",
                 f"{experiment}: uniform against weighted averaging, in percentage points "
                 "(supporting evidence)", shown)
