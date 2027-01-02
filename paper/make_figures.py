"""Draws every figure for the paper as PNG (300 dpi) and PDF.

The figures have no title inside, because a paper puts that in the caption. Suggested captions
are in the gallery.
"""

import sys

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.patches import Patch

from common import (ALL, AVERAGING, EARLY, FIGURES, GAIN, GREY, HEAD, HERE, INK, KINDS,
                    ONE_COLUMN, RUNS, SCENARIO_STYLE, SCENARIOS, STEPS_AND_ROUNDS, TAIL,
                    TWO_COLUMNS, UNIFORM, WEIGHTED, band, CHOICES, curves_of, dot, experiments,
                    extra_gain, gains, interval, interval_rows, legend_below, load_matrices, plt,
                    save_figure, scores, split_gains, splits, swap_parts, whisker, zero_line)
from make_tables import METHODS, number

BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", WEIGHTED, "#0e3d7e"])
GAINS = LinearSegmentedColormap.from_list("gains", [WEIGHTED, "#f4f4f4", UNIFORM])
SETTING = "EuroSAT, size ratio 8, focus 80%, imbalance 15:1, 400 rounds"
BARS = "Bars show 95% confidence intervals"
GAIN_TEXT = "Gain in tail F1 (points)"
DATASETS = ("EuroSAT", "CIFAR-10", "CIFAR-100", "EMNIST Balanced")
LIGHT = "#b9aef2"                # a light step of the gain colour
SHORT = {"Strong Focus": "Strong\nFocus", "Distributed Tails": "Distributed\nTails",
         "Tail on Large": "Tail on\nLarge", "Proportional": "Propor-\ntional"}


def where_is(name):
    return ({"experiment": "E1", "part": "One epoch"} if name == "EuroSAT"
            else {"experiment": "E10", "category": name})


def pooled_scores(name):
    return (scores("E1", "Pooled", 1.0) if name == "EuroSAT"
            else scores("E10", "Pooled", 1.0, category=name))


def gain_rows(axis, rows):
    """Gains as dots with intervals, one row each, and the final gain as a number at the right.

    rows: list of (name, final gains per seed, early gains per seed or None)."""
    for place, (_, final, early) in enumerate(rows):
        y = len(rows) - 1 - place
        both = early is not None
        for values, color, marker, shift in ((early, LIGHT, "D", -0.15), (final, GAIN, "o", 0.15)):
            if values is None:
                continue
            at = y + (shift if both else 0)
            average, half = interval(values)
            whisker(axis, at, average - half, average + half, color, vertical=False)
            dot(axis, average, at, color, marker)
        axis.text(1.02, y, number(np.mean(final), True), transform=axis.get_yaxis_transform(),
                  va="center", fontsize=8)
    axis.set_yticks(range(len(rows)), [row[0] for row in rows][::-1])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.grid(axis="x")
    zero_line(axis, vertical=True)


def final_and_early_legend(fig, early_text="after a quarter of the rounds"):
    handles = [plt.Line2D([], [], color=GAIN, marker="o",
                          label="At the end of training (number at the right)"),
               plt.Line2D([], [], color=LIGHT, marker="D", label=early_text.capitalize())]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)


def averaging_legend(fig, extra=(), columns=3):
    handles = [plt.Line2D([], [], color=color, marker=marker, label=name)
               for name, color, marker in AVERAGING.values()]
    fig.legend(handles=[*handles, *extra], loc="outside lower center", ncols=columns)


POOLED_LINE = plt.Line2D([], [], color=GREY, linestyle=(0, (5, 3)), linewidth=1.4,
                         label="All data in one place")


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def figure_client_weights():
    settings = experiments.make_settings(CHOICES, "Strong Focus", 11, 1.0)
    images = splits.make_table(settings)[0].sum(axis=1)
    fig, axis = plt.subplots(figsize=(TWO_COLUMNS, 1.7))
    for place, beta in ((1, 1.0), (0, 0.0)):
        weights = 100 * images.astype(float) ** beta / (images.astype(float) ** beta).sum()
        left = 0
        for client, weight in enumerate(weights):
            large = client < 8
            axis.barh(place, weight, left=left, height=0.55, edgecolor="white", linewidth=1.2,
                      color="#9a9a9a" if large else GAIN)
            left += weight
        for middle, part, color in ((weights[:8].sum() / 2, weights[:8].sum(), INK),
                                    (100 - weights[8:].sum() / 2, weights[8:].sum(), GAIN)):
            axis.text(middle, place + 0.33, f"{part:.0f}% together", ha="center", va="bottom",
                      color=INK)
    axis.set_yticks([1, 0], ["Weighted averaging", "Uniform averaging"])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_ylim(-0.4, 1.65)
    axis.set_xlim(0, 103)
    axis.set_xlabel("Weight of each client in the average (%)")
    fig.legend(handles=[Patch(color="#9a9a9a", label="8 large clients (about 928 images each)"),
                        Patch(color=GAIN, label="5 small clients (about 116 images each)")],
               loc="outside lower center", ncols=2)
    save_figure(fig, "F00_client_weights", "How much say each client gets",
                "Every block is one client. Weighted averaging gives almost all the say to the "
                "large clients. Uniform averaging gives every client the same say. Default setting "
                "with size ratio 8.", "Setup", "Main paper")


def figure_scenarios():
    fig, axes = plt.subplots(1, 4, figsize=(TWO_COLUMNS, 2.75), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        settings = experiments.make_settings(CHOICES, scenario, 11, 1.0)
        table, heads, tails = splits.make_table(settings)
        table = table[:, [*heads, *tails]]
        image = axis.imshow(100 * table / table.sum(axis=0), cmap=BLUES, aspect="auto",
                            norm=PowerNorm(0.5, 0, 80))
        axis.axhline(7.5, color=INK, linewidth=1)
        axis.axvline(4.5, color=INK, linewidth=1)
        axis.set_xticks([2, 7], ["Head\nclasses", "Tail\nclasses"])
        axis.tick_params(length=0, labelcolor=INK)
        axis.set_title(scenario)
        axis.spines[:].set_visible(False)
    axes[0].set_yticks([3.5, 10], ["8 large\nclients", "5 small\nclients"])
    fig.colorbar(image, ax=axes, label="Part of the class's images (%)", shrink=0.9, pad=0.01,
                 ticks=[0, 5, 12.5, 25, 40, 60, 80], format="{x:g}")
    save_figure(fig, "F01_scenarios", "Who holds which images in the four scenarios",
                "Every row is a client and every column a class. The colour shows which part of a "
                "class's images the client holds. Large clients hold 8 times more images than "
                "small ones. In Strong Focus each small client holds 80% of one tail class; in "
                "Distributed Tails every small client holds 16% of all tail classes. The colour "
                "steps are finer for small values. EuroSAT, seed 11.",
                "Setup", "Main paper")


def figure_tail_share():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.3), sharey=True, sharex=True)
    for axis, kind in zip(axes, KINDS):
        for place, scenario in enumerate(SCENARIOS[::-1]):
            rows = RUNS[(RUNS.experiment == "E1") & (RUNS.part == kind)
                        & (RUNS.scenario == scenario)]
            share = {beta: rows[rows.beta == beta].tail_share_percent.mean() for beta in AVERAGING}
            axis.plot([share[1.0], share[0.0]], [place, place], color="#cfcfcf", linewidth=2.5)
            for beta, (_, color, marker) in AVERAGING.items():
                dot(axis, share[beta], place, color, marker, 7)
            axis.annotate(f"× {share[0.0] / share[1.0]:.1f}", (max(share.values()), place),
                          xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set_yticks(range(4), SCENARIOS[::-1])
        axis.tick_params(axis="y", length=0, labelcolor=INK)
        axis.set_ylim(-0.5, 3.5)
        axis.set_xlim(0, 32)
        axis.set_title(kind)
        axis.set_xlabel("Tail share (%)")
        axis.grid(axis="x")
    averaging_legend(fig)
    save_figure(fig, "F02_tail_share", "How uniform averaging changes the tail share",
                "Tail share is the part of the combined training influence that belongs to the "
                "tail classes. The number shows how many times larger it is with uniform "
                f"averaging. {SETTING}.", "Setup", "Main paper")


# ---------------------------------------------------------------------------
# Main result
# ---------------------------------------------------------------------------

def figure_main_scores():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.9), sharey=True)
    pooled = scores("E1", "Pooled", 1.0).mean()
    for axis, kind in zip(axes, KINDS):
        axis.axhline(pooled, color=GREY, linewidth=1.4, linestyle=(0, (5, 3)), zorder=1)
        for place, scenario in enumerate(SCENARIOS):
            for beta, (_, color, marker) in AVERAGING.items():
                average, half = interval(scores("E1", scenario, beta, part=kind))
                x = place + (-0.13 if beta else 0.13)
                whisker(axis, x, average - half, average + half, color)
                dot(axis, x, average, color, marker, 7)
        axis.set_xticks(range(4), [SHORT[name] for name in SCENARIOS])
        axis.tick_params(axis="x", length=0, labelcolor=INK)
        axis.set_title(kind)
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    averaging_legend(fig, [POOLED_LINE])
    save_figure(fig, "F03_main_scores", "Tail F1 in the four scenarios",
                f"{SETTING}, 10 seeds. {BARS} of each average; they are wide because every seed "
                "has other tail classes. The comparison within each seed is much more precise "
                "(see the gains).", "Main result")


def figure_main_gains():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.5), sharey=True, sharex=True)
    for axis, kind in zip(axes, KINDS):
        gain_rows(axis, [(scenario, gains("E1", scenario, part=kind),
                          gains("E1", scenario, EARLY, kind)) for scenario in SCENARIOS])
        axis.set_title(kind)
        axis.set_xlabel(f"{GAIN_TEXT}\nright of 0: uniform wins")
    final_and_early_legend(fig, "after 100 of 400 rounds")
    save_figure(fig, "F04_main_gains", "Gain of uniform averaging in the four scenarios",
                f"Uniform minus weighted averaging, compared within each of 10 seeds. {BARS}. "
                f"{SETTING}.", "Main result", "Main paper")


def figure_all_scores_gain():
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMNS, 2.4), sharey=True)
    for axis, (measure, name) in zip(axes, ((TAIL, "Tail F1"), (HEAD, "Head recall"),
                                            (ALL, "Overall accuracy"))):
        gain_rows(axis, [(scenario, gains("E1", scenario, measure, "One epoch"), None)
                         for scenario in SCENARIOS])
        axis.set_title(name)
        axis.set_xlim(-1.2, 5.6)
        axis.set_xlabel("Uniform minus weighted\n(points)")
    fig.get_layout_engine().set(wspace=0.08)
    save_figure(fig, "F05_benefit_and_cost", "What uniform averaging gains and what it costs",
                f"The tail classes gain up to 3.7 points, the head classes lose at most 0.3. "
                f"{SETTING}, one epoch, 10 seeds. {BARS}.", "Main result", "Main paper")


def beta_figure(name, title, measure, label, caption, pick=""):
    betas = (1.0, 0.5, 0.0, -0.5, -1.0)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.9), sharey=True)
    for axis, kind in zip(axes, KINDS):
        for scenario, (color, marker) in SCENARIO_STYLE.items():
            averages = [scores("E1", scenario, beta, measure, kind).mean() for beta in betas]
            axis.plot(range(5), averages, color=color)
            dot(axis, range(5), averages, color, marker, 6.5)
            axis.plot([], [], color=color, marker=marker, label=scenario)
        if measure == TAIL:
            axis.axhline(scores("E1", "Pooled", 1.0).mean(), color=GREY, linewidth=1.4,
                         linestyle=(0, (5, 3)), zorder=1, label="All data in one place")
        axis.set_xticks(range(5), ["1\nweighted", "0.5", "0\nuniform", "−0.5", "−1"])
        axis.set_xlabel("β: weight = (number of images)$^β$")
        axis.set_title(kind)
        axis.grid(axis="y")
    axes[0].set_ylabel(label)
    legend_below(fig, axes[0], 5)
    save_figure(fig, name, title, caption, "Main result", pick)


def figure_beta():
    beta_figure("F06_beta_tail_f1", "Tail F1 for five ways to weight the clients", TAIL,
                "Test tail F1 (%)",
                "Giving small clients more say (to the right) helps when they hold the tail "
                "classes and hurts when the large clients hold them. Averages over 10 seeds. "
                f"{SETTING}.", "Main paper")
    beta_figure("F07_beta_head_recall", "Head recall for five ways to weight the clients", HEAD,
                "Test head recall (%)",
                "The cost for the head classes stays below 1 point for all weights. Averages over "
                f"10 seeds. {SETTING}.")


def figure_curves(kind, name, pick):
    fig, axes = plt.subplots(1, 4, figsize=(TWO_COLUMNS, 2.35), sharey=True, sharex=True)
    pooled = curves_of("E1", "Pooled", 1.0).mean(axis=1)
    for axis, scenario in zip(axes, SCENARIOS):
        axis.plot(pooled.index, pooled, color=GREY, linewidth=1.3, linestyle=(0, (5, 3)))
        for beta, (_, color, _) in AVERAGING.items():
            band(axis, curves_of("E1", scenario, beta, kind), color)
        axis.set_title(scenario)
        axis.set_xticks([0, 200, 400])
        axis.set_xlabel("Round")
        axis.set_ylim(20, 92)
        axis.grid(axis="y")
    axes[0].set_ylabel("Validation tail F1 (%)")
    lines = [plt.Line2D([], [], color=color, label=text) for text, color, _ in AVERAGING.values()]
    fig.legend(handles=[*lines, POOLED_LINE], loc="outside lower center", ncols=3)
    save_figure(fig, name, f"Tail F1 during training, {kind.lower()}",
                "Averages over 10 seeds with 95% confidence bands. In Strong Focus and "
                "Distributed Tails, weighted averaging needs many more rounds to learn the tail "
                f"classes. {SETTING}.", "Main result", pick)


def figure_gain_curves():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.8), sharey=True)
    for axis, kind in zip(axes, KINDS):
        for scenario, (color, _) in SCENARIO_STYLE.items():
            band(axis, curves_of("E1", scenario, 0.0, kind) - curves_of("E1", scenario, 1.0, kind),
                 color, scenario)
        zero_line(axis)
        axis.set_title(kind)
        axis.set_xlabel("Round")
        axis.grid(axis="y")
    axes[0].set_ylabel(f"{GAIN_TEXT}\nabove 0: uniform wins")
    legend_below(fig, axes[0])
    save_figure(fig, "F10_gain_during_training", "Gain of uniform averaging during training",
                "The gain is largest early in training and shrinks as weighted averaging catches "
                "up. Validation scores, averages over 10 seeds with 95% confidence bands. "
                f"{SETTING}.", "Main result", "Main paper")


def figure_seeds():
    fig, axes = plt.subplots(1, 4, figsize=(TWO_COLUMNS, 2.5), sharey=True)
    for axis, scenario in zip(axes, SCENARIOS):
        weighted, uniform = (scores("E1", scenario, beta, part="One epoch")
                             for beta in (1.0, 0.0))
        for seed in weighted.index:
            axis.plot([0, 1], [weighted[seed], uniform[seed]], color="#cfcfcf", linewidth=1.2)
        dot(axis, [0] * len(weighted), weighted, WEIGHTED, "o", 6)
        dot(axis, [1] * len(uniform), uniform, UNIFORM, "s", 6)
        wins = int((uniform > weighted).sum())
        axis.set_title(scenario)
        axis.set_xticks([0, 1], ["Weighted", "Uniform"])
        axis.tick_params(axis="x", length=0, labelcolor=INK)
        axis.set_xlabel(f"uniform wins {wins} of {len(weighted)}")
        axis.set_xlim(-0.35, 1.35)
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    save_figure(fig, "F11_seed_by_seed", "The comparison seed by seed",
                f"Every line is one seed, with its own tail classes. {SETTING}, one epoch.",
                "Main result")


# ---------------------------------------------------------------------------
# Tail share
# ---------------------------------------------------------------------------

def scatter_of_splits(axis, table, column):
    axis.axvspan(0.8, 1.5, color="#f3f3f3", zorder=0, linewidth=0)
    zero_line(axis)
    axis.axvline(1, color=GREY, linewidth=1, zorder=1)
    counted = table.group != "in between"
    right = (table[column] > 0) == (table.change > 1)
    for chosen, color, marker, text in (
            (counted & right, GAIN, "o", "Winner predicted"),
            (counted & ~right, "#ec4647", "X", "Winner not predicted"),
            (~counted, "#9a9a9a", "s", "Small change, not counted")):
        dot(axis, table.change[chosen], table[column][chosen], color, marker, 6.5,
            label=f"{text} ({chosen.sum()})")
    slope, start = np.polyfit(np.log(table.change), table[column], 1)
    ends = np.array([table.change.min(), table.change.max()])
    axis.plot(ends, start + slope * np.log(ends), color=INK, linewidth=1.2, zorder=2)
    correlation = np.corrcoef(np.log(table.change), table[column])[0, 1]
    axis.text(0.03, 0.96, f"correlation {correlation:.2f}", transform=axis.transAxes, va="top")
    axis.set_xscale("log")
    axis.set_xticks([0.6, 0.8, 1, 1.5, 2, 3], ["0.6", "0.8", "1", "1.5", "2", "3"])
    axis.minorticks_off()
    axis.set_xlabel("Tail share with uniform ÷ tail share with weighted")
    axis.grid(axis="y")


def figure_splits():
    table = split_gains()
    fig, axis = plt.subplots(figsize=(4.6, 3.3))
    scatter_of_splits(axis, table, "gain")
    axis.set_ylabel(f"{GAIN_TEXT}\nabove 0: uniform wins")
    axis.legend(loc="lower right", fontsize=7.5)
    save_figure(fig, "F12_tail_share_predicts", "The change in tail share predicts the winner",
                "Every dot is one random split of EuroSAT, averaged over three seeds. The line is a "
                "straight-line fit on the logarithm of the change. 8 fixed steps, 400 rounds.",
                "Tail share", "Main paper")

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 3.2))
    for axis, column, text in zip(axes, ("early_gain", "gain"),
                                  ("After 100 rounds", "After 400 rounds")):
        scatter_of_splits(axis, table, column)
        axis.set_title(text)
        axis.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel(GAIN_TEXT)
    save_figure(fig, "F13_tail_share_early_and_final",
                "Tail share predicts the winner early and late in training",
                "Same 40 random splits at two moments. The gains are larger early in training. "
                "The vertical axes differ. EuroSAT, 8 fixed steps.", "Tail share")

    ordered = table.sort_values("gain").reset_index(drop=True)
    names = {"raises": ("Uniform raises the tail share", UNIFORM),
             "lowers": ("Uniform lowers the tail share", WEIGHTED),
             "in between": ("Small change", "#9a9a9a")}
    fig, axis = plt.subplots(figsize=(TWO_COLUMNS, 2.7))
    for group, (text, color) in names.items():
        part = ordered[ordered.group == group]
        axis.vlines(part.index, part.lowest, part.highest, color=color, alpha=0.35, linewidth=3)
        dot(axis, part.index, part.gain, color, "o", 6, label=text)
    zero_line(axis)
    axis.set_xticks([])
    axis.set_xlabel("40 random splits, sorted by gain")
    axis.set_ylabel(GAIN_TEXT)
    axis.grid(axis="y")
    axis.legend(loc="upper left")
    save_figure(fig, "F14_splits_sorted", "The 40 random splits sorted by gain",
                "Dots are averages over three seeds, thick lines run from the lowest to the "
                "highest seed. EuroSAT, 8 fixed steps, 400 rounds.", "Tail share")


def figure_methods():
    rows = []
    for name, betas in METHODS:
        for beta in betas:
            in_e1 = name == "FedAvg" and beta not in (0.0, 1.0)
            where = ({"experiment": "E1", "part": "One epoch"} if in_e1
                     else {"experiment": "E7", "category": name})
            share = scores(scenario="Strong Focus", beta=beta, measure="tail_share_percent",
                           **where)
            for measure, moment in ((EARLY, 0), (TAIL, 1)):
                values = scores(scenario="Strong Focus", beta=beta, measure=measure, **where)
                rows.append((name, beta, moment, share.loc[:18].mean(), values.loc[:18].mean()))
    table = pd.DataFrame(rows, columns=["method", "beta", "moment", "share", "score"])
    style = {"FedAvg": (GAIN, "o"), "FedDisco": ("#00b894", "s"), "FedNova": ("#f2a600", "^")}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 3.2), sharey=True)
    places = {("FedAvg", 1.0): (6, -4, "left"), ("FedDisco", 1.0): (-6, 4, "right"),
              ("FedAvg", 0.5): (6, -9, "left"), ("FedDisco", 0.0): (-6, 4, "right"),
              ("FedNova", 1.0): (0, 9, "center"), ("FedAvg", 0.0): (6, -9, "left"),
              ("FedAvg", -0.5): (0, 8, "center"), ("FedNova", 0.0): (0, -14, "center"),
              ("FedAvg", -1.0): (0, 8, "center")}
    for axis, moment, text in zip(axes, (0, 1), ("After 100 rounds", "After 400 rounds")):
        part = table[table.moment == moment]
        for name, (color, marker) in style.items():
            own = part[part.method == name]
            dot(axis, own.share, own.score, color, marker, 7.5, label=name)
        for row in part.itertuples():
            x, y, side = places[row.method, row.beta]
            axis.annotate(f"β = {row.beta:g}".replace("-", "−"), (row.share, row.score),
                          xytext=(x, y), textcoords="offset points", ha=side, fontsize=7,
                          color=GREY)
        rank = part.share.rank().corr(part.score.rank())
        axis.text(0.97, 0.05, f"rank correlation {rank:.2f}", transform=axis.transAxes, ha="right")
        axis.set_xscale("log")
        axis.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
        axis.minorticks_off()
        axis.set_xlim(1.6, 40)
        axis.set_ylim(74, 90)
        axis.set_title(text)
        axis.set_xlabel("Tail share (%)")
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    legend_below(fig, axes[0], 3)
    save_figure(fig, "F15_tail_share_ranks_methods",
                "Tail share also explains the differences between methods",
                "Nine ways to combine the clients, all in Strong Focus. β = 1 starts from weights "
                "by number of images and β = 0 from equal weights. The higher the tail share, the "
                f"higher the tail F1. Averages over 8 seeds. {SETTING}, one epoch.",
                "Tail share", "Main paper")


def figure_all_settings():
    """Every weighted/uniform pair with frozen features on EuroSAT and 400 rounds."""
    rows = []
    plain = RUNS[(RUNS.algorithm == "FedAvg") & (RUNS.class_influence == "own")
                 & (RUNS.dataset == "EuroSAT") & (RUNS.model != "Small CNN")
                 & (RUNS["rounds"] == 400) & RUNS.beta.isin([0.0, 1.0])
                 & (RUNS.scored_on == "test") & (RUNS.scenario != "Pooled")
                 & RUNS.experiment.isin(["E1", "E3", "E4", "E8", "E9"])
                 & (RUNS.images_per_tail == 100)
                 # The default setting is also part of E3, E8 and E9; it counts once, from E1.
                 & ~RUNS.category.isin(["ratio 8, focus 80%", "All 13 clients",
                                        "8 large, 5 small"])]
    for (_, _, _, scenario), part in plain.groupby(["experiment", "part", "category",
                                                    "scenario"]):
        pair = part.pivot_table(index="seed", columns="beta",
                                values=[TAIL, "tail_share_percent"])
        share = pair["tail_share_percent"].mean()
        rows.append((scenario, share[0.0] / share[1.0], (pair[TAIL][0.0] - pair[TAIL][1.0]).mean()))
    table = pd.DataFrame(rows, columns=["scenario", "change", "gain"])
    random = split_gains()
    fig, axis = plt.subplots(figsize=(4.8, 3.8))
    dot(axis, random.change, random.gain, "#b5b5b5", "o", 5, label="Random splits")
    for scenario, (color, marker) in SCENARIO_STYLE.items():
        part = table[table.scenario == scenario]
        dot(axis, part.change, part.gain, color, marker, 7, label=scenario)
    zero_line(axis)
    axis.axvline(1, color=GREY, linewidth=1, zorder=1)
    axis.set_xscale("log")
    axis.set_xticks([0.6, 1, 2, 3, 4, 6], ["0.6", "1", "2", "3", "4", "6"])
    axis.minorticks_off()
    axis.set_xlabel("Tail share with uniform ÷ tail share with weighted")
    axis.set_ylabel(GAIN_TEXT)
    axis.grid(axis="y")
    legend_below(fig, axis, 3)
    save_figure(fig, "F16_all_settings", "Change in tail share and gain over all settings",
                f"{len(table)} settings of E1, E3, E8 and E9 and the 40 random splits, all with "
                "EuroSAT, imbalance 15:1 and 400 rounds. Every dot is an average over seeds. "
                "The direction agrees almost everywhere; the size of the gain also depends on the "
                "setting.", "Tail share")


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def figure_size_and_focus():
    ratios, focuses = experiments.E3_RATIOS, experiments.E3_FOCUSES[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.8), sharey=True)
    for axis, measure, text in zip(axes, (EARLY, TAIL), ("After 100 rounds", "After 400 rounds")):
        grid = np.array([[gains("E3", "Strong Focus", measure,
                                category=f"ratio {ratio}, focus {focus:.0%}").mean()
                          for ratio in ratios] for focus in focuses])
        axis.imshow(grid, cmap=GAINS, norm=TwoSlopeNorm(0, -20, 20), aspect="auto")
        for (row, column), value in np.ndenumerate(grid):
            axis.text(column, row, f"{value:+.1f}", ha="center", va="center", color=INK)
        axis.set_xticks(range(3), ratios)
        axis.set_yticks(range(4), [f"{focus:.0%}" for focus in focuses])
        axis.tick_params(length=0, labelcolor=INK)
        axis.spines[:].set_visible(False)
        axis.set_xticks([0.5, 1.5], minor=True)
        axis.set_yticks([0.5, 1.5, 2.5], minor=True)
        axis.grid(which="minor", color="white", linewidth=2)
        axis.tick_params(which="minor", length=0)
        axis.set_title(text)
        axis.set_xlabel("Size ratio (large ÷ small client)")
    axes[0].set_ylabel("Tail images held\nby small clients")
    save_figure(fig, "F17_size_and_focus_map",
                "The gain grows with unequal sizes and with specialization",
                "Gain of uniform averaging in tail F1 (points) in Strong Focus. Both maps use the "
                "same colour scale. EuroSAT, 15:1, one epoch, 8 seeds.", "Conditions",
                "Main paper")

    shades = {2: "#b9aef2", 4: "#8f7bea", 8: "#4a2fc0"}
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.8))
    for axis, measure, text in zip(axes, (EARLY, TAIL), ("After 100 rounds", "After 400 rounds")):
        for ratio, marker in zip(ratios, "^so"):
            pairs = [interval(gains("E3", "Strong Focus", measure,
                                    category=f"ratio {ratio}, focus {focus:.0%}"))
                     for focus in experiments.E3_FOCUSES]
            x = [100 * focus for focus in experiments.E3_FOCUSES]
            axis.plot(x, [average for average, _ in pairs], color=shades[ratio])
            for place, (average, half) in zip(x, pairs):
                whisker(axis, place, average - half, average + half, shades[ratio])
            dot(axis, x, [average for average, _ in pairs], shades[ratio], marker, 6.5)
            axis.plot([], [], color=shades[ratio], marker=marker, label=f"Size ratio {ratio}")
        zero_line(axis)
        axis.set_title(text)
        axis.set_xticks([30, 60, 80, 100])
        axis.set_xlabel("Tail images held by small clients (%)")
        axis.grid(axis="y")
    axes[0].set_ylabel(GAIN_TEXT)
    legend_below(fig, axes[0], 3)
    save_figure(fig, "F18_size_and_focus_lines", "Gain against specialization and client size",
                f"The same results as lines. {BARS}. The vertical axes differ. Strong Focus, "
                "EuroSAT, 15:1, one epoch, 8 seeds.", "Conditions")


def figure_imbalance():
    levels = list(experiments.E4_LEVELS)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.9))
    axis = axes[0]
    pooled = [scores("E4", "Pooled", 1.0, category=level).mean() for level in levels]
    axis.plot(range(4), pooled, color=GREY, linewidth=1.4, linestyle=(0, (5, 3)), zorder=5)
    for beta, (_, color, marker) in AVERAGING.items():
        values = [scores("E4", "Strong Focus", beta, category=level).mean() for level in levels]
        axis.plot(range(4), values, color=color)
        dot(axis, range(4), values, color, marker, 7)
        axis.annotate(f"{values[-1]:.0f}", (3, values[-1]), xytext=(8, 0),
                      textcoords="offset points", va="center")
    axis.set_ylabel("Test tail F1 (%)")
    axis.set_title("Scores")
    axis = axes[1]
    for measure, color, marker in ((EARLY, LIGHT, "D"), (TAIL, GAIN, "o")):
        pairs = [interval(gains("E4", "Strong Focus", measure, category=level))
                 for level in levels]
        axis.plot(range(4), [average for average, _ in pairs], color=color)
        for place, (average, half) in enumerate(pairs):
            whisker(axis, place, average - half, average + half, color)
        dot(axis, range(4), [average for average, _ in pairs], color, marker, 6.5)
        axis.annotate("after 100 rounds" if measure == EARLY else "after 400 rounds",
                      (1.5, np.mean([pairs[1][0], pairs[2][0]])), xytext=(4, -12),
                      textcoords="offset points", fontsize=7.5, color=GREY)
    zero_line(axis)
    axis.set_ylabel(GAIN_TEXT)
    axis.set_title("Gain of uniform averaging")
    for axis in axes:
        axis.set_xticks(range(4), levels)
        axis.set_xlabel("Imbalance (head ÷ tail images)")
        axis.grid(axis="y")
        axis.set_xlim(-0.25, 3.35)
    averaging_legend(fig, [POOLED_LINE])
    save_figure(fig, "F19_imbalance", "The rarer the tail classes, the larger the gain",
                "Uniform averaging stays as good as training on all data in one place, also at "
                f"100:1. {BARS}. Strong Focus, EuroSAT, size ratio 8, focus 80%, one epoch, 400 "
                "rounds, 8 seeds.", "Conditions", "Main paper")


def figure_clients():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.8), sharex=True)
    gain_rows(axes[0], [(name, gains("E8", "Strong Focus", category=name),
                         gains("E8", "Strong Focus", EARLY, category=name))
                        for name in experiments.E8_PARTICIPATION])
    axes[0].set_title("Clients in each round")
    gain_rows(axes[1], [(name, gains("E9", "Strong Focus", category=name),
                         gains("E9", "Strong Focus", EARLY, category=name))
                        for name in ("8 large, 5 small", "32 large, 20 small",
                                     "5 large, 8 small")])
    axes[1].set_title("Number of clients")
    for axis in axes:
        axis.set_xlabel(GAIN_TEXT)
    fig.get_layout_engine().set(wspace=0.1)
    final_and_early_legend(fig, "after 100 of 400 rounds")
    save_figure(fig, "F20_participation_and_clients",
                "The gain with fewer clients per round and with more clients",
                "At the end of training, the gain is largest when small clients are rarely picked "
                "(four times less often than large ones). Strong Focus. Left: one "
                f"epoch. Right: 8 fixed steps. {BARS}. {SETTING}, 8 seeds.", "Conditions",
                "Appendix")


# ---------------------------------------------------------------------------
# Cause
# ---------------------------------------------------------------------------

INFLUENCE, ITSELF = "#6a4ce2", "#f2a600"


def figure_swap_parts():
    groups = (("Both scenarios", ("Strong Focus", "Distributed Tails")),
              ("Strong Focus", ("Strong Focus",)), ("Distributed Tails", ("Distributed Tails",)))
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.4), sharex=True, sharey=True)
    for axis, kind in zip(axes, ("8 fixed steps", "One epoch")):
        for place, (_, used) in enumerate(groups[::-1]):
            gain, influence, averaging = swap_parts(kind, used)
            axis.barh(place, influence.mean(), height=0.5, color=INFLUENCE)
            axis.barh(place, averaging.mean(), height=0.5, left=influence.mean(), color=ITSELF,
                      edgecolor="white", linewidth=1.5)
            average, half = interval(gain)
            axis.plot([average - half, average + half], [place, place], color=INK, linewidth=1.2)
            axis.text(influence.mean() / 2, place, f"{influence.mean() / average:.0%}",
                      ha="center", va="center", color="white")
            axis.annotate(f"{average:.1f}", (average + half, place), xytext=(4, 0),
                          textcoords="offset points", va="center")
        axis.set_yticks(range(3), [name for name, _ in groups[::-1]])
        axis.tick_params(axis="y", length=0, labelcolor=INK)
        axis.set_xlim(0, 7.6)
        axis.set_title(f"{kind} ({'main test' if kind == '8 fixed steps' else 'check'})")
        axis.set_xlabel(GAIN_TEXT)
        axis.grid(axis="x")
    fig.legend(handles=[Patch(color=INFLUENCE, label="From the change in class influence"),
                        Patch(color=ITSELF, label="From averaging itself")],
               loc="outside lower center", ncols=2)
    save_figure(fig, "F21_cause_of_the_gain", "Most of the gain comes from class influence",
                "The swap experiment splits the gain of uniform averaging into two parts. The "
                "percentage is the part from class influence. Black lines show the 95% confidence "
                "interval of the whole gain. EuroSAT, size ratio 8, focus 80%, 15:1, 400 rounds, "
                "learning rate 0.1, 10 seeds.", "Cause", "Main paper")


VERSIONS = (("A", "Weighted", WEIGHTED, "o"), ("C", "Weighted,\ninfluence of uniform", WEIGHTED, "s"),
            ("D", "Uniform,\ninfluence of weighted", UNIFORM, "o"), ("B", "Uniform", UNIFORM, "s"))


def figure_swap_versions():
    scenarios = ("Strong Focus", "Distributed Tails", "Tail on Large")
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMNS, 2.7), sharey=True, sharex=True)
    for axis, scenario in zip(axes, scenarios):
        base = scores("E5", scenario, 1.0, part="8 fixed steps", category="A")
        for place, (version, _, color, _) in enumerate(VERSIONS[::-1]):
            beta = experiments.E5_VERSIONS[version][0]
            values = scores("E5", scenario, beta, part="8 fixed steps", category=version) - base
            average, half = (0.0, 0.0) if version == "A" else interval(values)
            whisker(axis, place, average - half, average + half, color, vertical=False)
            dot(axis, average, place, color, "o", 7)
            if version != "A":
                axis.annotate(number(average, True), (average, place),
                              xytext=(0, 6), textcoords="offset points", ha="center",
                              fontsize=7.5, bbox={"color": "white", "pad": 0.5})
        zero_line(axis, vertical=True)
        axis.set_yticks(range(4), [text for _, text, _, _ in VERSIONS[::-1]])
        axis.tick_params(axis="y", length=0, labelcolor=INK)
        axis.set_ylim(-0.5, 3.6)
        axis.set_xlim(-1.7, 7.2)
        axis.set_title(scenario)
        axis.set_xlabel("Tail F1 compared with\nweighted averaging (points)")
        axis.grid(axis="x")
    save_figure(fig, "F22_swap_versions", "What happens when the class influence is swapped",
                "Weighted averaging with the class influence of uniform averaging comes close to "
                "uniform averaging. Uniform averaging with the class influence of weighted averaging "
                f"loses more than half of its gain. {BARS}. EuroSAT, 8 fixed steps, size "
                "ratio 8, focus 80%, 15:1, 400 rounds, learning rate 0.1, 10 seeds.", "Cause",
                "Main paper")


def figure_swap_seeds():
    _, influence, averaging = swap_parts("8 fixed steps", ("Strong Focus", "Distributed Tails"))
    fig, axis = plt.subplots(figsize=(ONE_COLUMN, 2.7))
    for seed in influence.index:
        axis.plot([0, 1], [influence[seed], averaging[seed]], color="#cfcfcf", linewidth=1.2)
    dot(axis, [0] * 10, influence, INFLUENCE, "o", 6.5)
    dot(axis, [1] * 10, averaging, ITSELF, "s", 6.5)
    axis.set_xticks([0, 1], ["Class\ninfluence", "Averaging\nitself"])
    axis.tick_params(axis="x", length=0, labelcolor=INK)
    axis.set_xlim(-0.4, 1.4)
    axis.set_ylim(0, None)
    axis.set_ylabel("Part of the gain (points)")
    axis.grid(axis="y")
    larger = int((influence > averaging).sum())
    save_figure(fig, "F23_swap_seed_by_seed", "The two parts of the gain, seed by seed",
                f"Class influence is the larger part in {larger} of {len(influence)} seeds. Average "
                "of Strong Focus and Distributed Tails, 8 fixed steps, EuroSAT, learning rate 0.1.",
                "Cause")


def figure_local_training():
    panels = (("A", "Same number of rounds (200)",
               [(f"{n} step{'s' * (n > 1)} x 200 rounds", str(n)) for n in (1, 2, 4, 8, 16)],
               "Local steps per round"),
              ("B", "Same total training (3,200 steps)",
               [(f"{n} step{'s' * (n > 1)} x {r} rounds", str(n)) for n, r in STEPS_AND_ROUNDS],
               "Local steps per round"),
              ("C", "Epochs, 200 rounds",
               [(f"{n} epoch{'s' * (n > 1)} x 200 rounds", str(n)) for n in (1, 2, 3)],
               "Local epochs per round"))
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMNS, 2.7), sharey=True)
    for axis, (part, title, names, label) in zip(axes, panels):
        for scenario, shift in (("Strong Focus", -0.05), ("Distributed Tails", 0.05)):
            color, marker = SCENARIO_STYLE[scenario]
            pairs = [interval(gains("E6", scenario, part=part, category=name))
                     for name, _ in names]
            x = np.arange(len(names)) + shift
            axis.plot(x, [average for average, _ in pairs], color=color)
            for place, (average, half) in zip(x, pairs):
                whisker(axis, place, average - half, average + half, color)
            dot(axis, x, [average for average, _ in pairs], color, marker, 6.5)
            axis.plot([], [], color=color, marker=marker, label=scenario)
        axis.set_xticks(range(len(names)), [text for _, text in names])
        axis.set_xlabel(label)
        axis.set_title(title)
        axis.set_ylim(0, None)
        axis.grid(axis="y")
    axes[0].set_ylabel(GAIN_TEXT)
    legend_below(fig, axes[0], 2)
    save_figure(fig, "F24_local_training", "Gain against the amount of local training",
                f"Tail F1, final score. {BARS}. EuroSAT, size ratio 8, focus 80%, 15:1, 10 seeds.",
                "Cause", "Appendix")


def figure_specialization():
    extra = pd.DataFrame({steps: extra_gain(steps, rounds) for steps, rounds in STEPS_AND_ROUNDS})
    x = np.log2(extra.columns.to_numpy(float))
    fits = np.array([np.polyfit(x, row, 1) for row in extra.to_numpy()])
    fig, axis = plt.subplots(figsize=(ONE_COLUMN, 2.8))
    for row in extra.to_numpy():
        axis.plot(x, row, color="#dcdcdc", linewidth=1)
    axis.plot(x, fits[:, 1].mean() + fits[:, 0].mean() * x, color=INK, linewidth=1.3,
              linestyle=(0, (5, 3)))
    average, half = interval_rows(extra.T)
    for place, middle, width in zip(x, average, half):
        whisker(axis, place, middle - width, middle + width, GAIN)
    dot(axis, x, average, GAIN, "o", 7)
    zero_line(axis)
    axis.set_xticks(x, extra.columns)
    axis.set_xlabel("Local steps per round")
    axis.set_ylabel("Extra gain of specialization (points)")
    axis.grid(axis="y")
    save_figure(fig, "F25_specialization", "Specialization matters more with more local steps",
                "Gain in Strong Focus minus gain in Distributed Tails, where the tail share is the "
                "same. Grey lines are the 10 seeds, the dashed line is the average straight-line "
                f"fit, which rises by {4 * fits[:, 0].mean():.2f} points. {BARS}. The total is "
                "always 3,200 steps. EuroSAT, size ratio 8, focus 80%, 15:1.", "Cause",
                "Main paper")


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------

def figure_algorithms():
    names = experiments.E7_ALGORITHMS
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.9), sharex=True, sharey=True)
    for axis, scenario in zip(axes, ("Strong Focus", "Tail on Large")):
        for place, name in enumerate(names[::-1]):
            values = {beta: scores("E7", scenario, beta, category=name).mean()
                      for beta in AVERAGING}
            axis.plot(list(values.values()), [place, place], color="#cfcfcf", linewidth=2.5)
            for beta, (_, color, marker) in AVERAGING.items():
                dot(axis, values[beta], place, color, marker, 7)
            change = values[0.0] - values[1.0]
            axis.annotate(number(change, True), (max(values.values()), place),
                          xytext=(7, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set_yticks(range(len(names)), names[::-1])
        axis.tick_params(axis="y", length=0, labelcolor=INK)
        axis.set_xlim(80, 90.5)
        axis.set_ylim(-0.5, len(names) - 0.5)
        axis.set_title(scenario)
        axis.set_xlabel("Test tail F1 (%)")
        axis.grid(axis="x")
    averaging_legend(fig)
    save_figure(fig, "F26_algorithms", "Six algorithms with weighted and with uniform averaging",
                "Uniform averaging improves five of the six algorithms in Strong Focus; for FedLC "
                f"the change is not clear. Averages over 8 seeds. {SETTING}, one epoch.",
                "Algorithms", "Main paper")

    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 3.1), sharey=True)
    for axis, scenario in zip(axes, ("Strong Focus", "Tail on Large")):
        gain_rows(axis, [(name, gains("E7", scenario, category=name),
                          gains("E7", scenario, EARLY, category=name)) for name in names])
        axis.set_title(scenario)
        axis.set_xlabel(GAIN_TEXT)
        axis.set_xlim(-2.2, 11.5)
    final_and_early_legend(fig, "after 100 of 400 rounds")
    save_figure(fig, "F27_algorithm_gains", "Gain of uniform averaging per algorithm",
                f"{BARS}. {SETTING}, one epoch, 8 seeds.", "Algorithms", "Appendix")


def figure_three_scores():
    names = experiments.E7_ALGORITHMS
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COLUMNS, 2.8), sharey=True)
    for axis, (measure, title) in zip(axes, ((TAIL, "Tail F1"), (HEAD, "Head recall"),
                                             (ALL, "Overall accuracy"))):
        for place, name in enumerate(names[::-1]):
            values = {beta: scores("E7", "Strong Focus", beta, measure, category=name).mean()
                      for beta in AVERAGING}
            axis.plot(list(values.values()), [place, place], color="#cfcfcf", linewidth=2.5)
            for beta, (_, color, marker) in AVERAGING.items():
                dot(axis, values[beta], place, color, marker, 7)
        axis.set_yticks(range(len(names)), names[::-1])
        axis.tick_params(axis="y", length=0, labelcolor=INK)
        axis.set_ylim(-0.5, len(names) - 0.5)
        axis.set_title(title)
        axis.set_xlabel("Test score (%)")
        axis.grid(axis="x")
    averaging_legend(fig)
    save_figure(fig, "F28_algorithm_all_scores", "Three scores of the six algorithms",
                "FedLC has the highest overall accuracy, but it loses about 5 points of head "
                "recall. For the other methods, uniform averaging raises tail F1 and overall "
                "accuracy and costs almost no head recall. The horizontal axes differ. Strong "
                f"Focus, averages over 8 seeds. {SETTING}, one epoch.", "Algorithms", "Main paper")


def figure_tuning():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.6))
    for axis, (name, values) in zip(axes, experiments.TUNING_VALUES.items()):
        for beta, (_, color, marker) in AVERAGING.items():
            averages = {float(value): score for value, score in
                        CHOICES[f"{name} scores, beta {beta:g}"].items()}
            points = [(value, averages[value]) for value in values if averages[value] > 75]
            axis.plot(*zip(*points), color=color)
            dot(axis, *zip(*points), color, marker, 6)
            best = CHOICES[name][f"beta {beta:g}"]
            axis.plot(best, averages[best], marker="o", markersize=12, markerfacecolor="none",
                      markeredgecolor=INK, markeredgewidth=1)
        axis.margins(y=0.12)
        axis.set_xscale("log")
        axis.set_xticks(values, [f"{value:g}" for value in values])
        axis.minorticks_off()
        axis.set_xlim(values[0] / 1.5, values[-1] * 1.5)
        axis.set_title(name)
        axis.set_xlabel("Server learning rate" if name == "FedAdam" else "Strength")
        axis.grid(axis="y")
    axes[0].set_ylabel("Validation accuracy (%)")
    averaging_legend(fig)
    save_figure(fig, "F29_tuning", "Tuning of FedAdam and FedLC",
                "Circles mark the chosen values. FedAdam at 0.3 was unstable (54 to 61%) and is "
                "left out. Average of Strong Focus and Tail on Large over two trial seeds.",
                "Algorithms", "Appendix")


# ---------------------------------------------------------------------------
# Generality
# ---------------------------------------------------------------------------

def figure_datasets():
    fig, axis = plt.subplots(figsize=(5.4, 3.0))
    for place, name in enumerate(DATASETS):
        pooled = pooled_scores(name).mean()
        axis.plot([place - 0.22, place + 0.22], [pooled, pooled], color=GREY, linewidth=1.5,
                  linestyle=(0, (4, 2)))
        points = {beta: scores(scenario="Strong Focus", beta=beta, **where_is(name)).mean()
                  for beta in AVERAGING}
        for beta, (_, color, marker) in AVERAGING.items():
            dot(axis, place, points[beta], color, marker, 8)
        axis.annotate(f"+{points[0.0] - points[1.0]:.1f}", 
                      (place + 0.27, np.mean(list(points.values()))), va="center")
    axis.set_xticks(range(4), DATASETS)
    axis.tick_params(axis="x", length=0, labelcolor=INK)
    axis.set_xlim(-0.5, 3.6)
    axis.set_ylabel("Test tail F1 (%)")
    axis.grid(axis="y")
    averaging_legend(fig, [POOLED_LINE])
    save_figure(fig, "F30_datasets", "Uniform averaging removes the damage on four datasets",
                "With uniform averaging, tail F1 stays within about 1 point of training on all "
                "data in one place. Numbers show the gain over weighted averaging. Strong Focus, "
                "size ratio 8, focus 80%, one epoch, 400 rounds, 10 seeds for EuroSAT and 8 for "
                "the others.", "Generality", "Main paper")

    fig, axis = plt.subplots(figsize=(5.4, 2.6))
    for place, name in enumerate(DATASETS[::-1]):
        pooled = pooled_scores(name)
        for beta, (_, color, marker) in AVERAGING.items():
            average, half = interval(scores(scenario="Strong Focus", beta=beta, **where_is(name))
                                     - pooled)
            whisker(axis, place, average - half, average + half, color, vertical=False)
            dot(axis, average, place, color, marker, 7)
    zero_line(axis, vertical=True)
    axis.set_yticks(range(4), DATASETS[::-1])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_ylim(-0.5, 3.5)
    axis.set_xlabel("Tail F1 compared with training on all data in one place (points)")
    axis.grid(axis="x")
    averaging_legend(fig)
    save_figure(fig, "F31_distance_to_pooled", "Distance to training on all data in one place",
                f"Strong Focus. {BARS}. Size ratio 8, focus 80%, one epoch, 400 rounds, 10 seeds "
                "for EuroSAT and 8 for the others.", "Generality")

    fig, axes = plt.subplots(1, 4, figsize=(TWO_COLUMNS, 2.35), sharex=True)
    for axis, name in zip(axes, DATASETS):
        where = where_is(name)
        pooled = (curves_of("E1", "Pooled", 1.0) if name == "EuroSAT"
                  else curves_of("E10", "Pooled", 1.0, category=name)).mean(axis=1)
        axis.plot(pooled.index, pooled, color=GREY, linewidth=1.3, linestyle=(0, (5, 3)))
        for beta, (_, color, _) in AVERAGING.items():
            band(axis, curves_of(scenario="Strong Focus", beta=beta, **where), color)
        axis.set_title(name)
        axis.set_xticks([0, 200, 400])
        axis.set_xlabel("Round")
        axis.set_ylim(0, None)
        axis.grid(axis="y")
    axes[0].set_ylabel("Validation tail F1 (%)")
    lines = [plt.Line2D([], [], color=color, label=text) for text, color, _ in AVERAGING.values()]
    fig.legend(handles=[*lines, POOLED_LINE], loc="outside lower center", ncols=3)
    save_figure(fig, "F32_dataset_curves", "Tail F1 during training on four datasets",
                "Averages over seeds with 95% confidence bands. The vertical axes differ. Strong "
                "Focus, size ratio 8, focus 80%, one epoch.", "Generality", "Appendix")


def figure_small_cnn():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.8), sharey=True)
    for axis, scenario in zip(axes, ("Strong Focus", "Tail on Large")):
        for beta, (name, color, _) in AVERAGING.items():
            table = curves_of("E11", scenario, beta)
            axis.plot(table.index, table, color=color, linewidth=0.8, alpha=0.4)
            axis.plot(table.index, table.mean(axis=1), color=color, linewidth=2.2, label=name)
        axis.set_title(scenario)
        axis.set_xlabel("Round")
        axis.grid(axis="y")
    axes[0].set_ylabel("Validation tail F1 (%)")
    legend_below(fig, axes[0], 2)
    save_figure(fig, "F33_small_cnn_curves", "A small network trained from scratch",
                "Thin lines are the 4 seeds, thick lines their averages. Uniform averaging wins "
                "clearly when small clients hold the tail classes, and loses when large clients "
                "hold them. Scores were still rising at round 400. EuroSAT at 32 × 32 pixels, size "
                "ratio 8, focus 80%, 15:1, 8 fixed steps.", "Generality", "Main paper")

    fig, axes = plt.subplots(1, 2, figsize=(ONE_COLUMN + 0.6, 2.6), sharey=True)
    for axis, scenario in zip(axes, ("Strong Focus", "Tail on Large")):
        weighted, uniform = (scores("E11", scenario, beta) for beta in (1.0, 0.0))
        for seed in weighted.index:
            axis.plot([0, 1], [weighted[seed], uniform[seed]], color="#cfcfcf", linewidth=1.2)
        dot(axis, [0] * 4, weighted, WEIGHTED, "o", 7)
        dot(axis, [1] * 4, uniform, UNIFORM, "s", 7)
        axis.set_xticks([0, 1], ["Weighted", "Uniform"])
        axis.tick_params(axis="x", length=0, labelcolor=INK)
        axis.set_xlim(-0.4, 1.4)
        axis.set_ylim(0, 80)
        axis.set_title(scenario)
        axis.set_xlabel(f"{(uniform - weighted).mean():+.1f} points".replace("-", "−"))
        axis.grid(axis="y")
    axes[0].set_ylabel("Test tail F1 (%)")
    save_figure(fig, "F34_small_cnn_seeds", "The small network, seed by seed",
                "Every line is one of 4 seeds, after 400 rounds. Same setting as the curves.",
                "Generality")


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------

def figure_overview():
    def pair(**where):
        return (gains(scenario="Strong Focus", **where),
                gains(scenario="Strong Focus", measure=EARLY, **where))
    rows = [("Default: one epoch", *pair(experiment="E1", part="One epoch")),
            ("Default: 8 fixed steps", *pair(experiment="E1", part="8 fixed steps")),
            ("Size ratio 2", *pair(experiment="E3", category="ratio 2, focus 80%")),
            ("Size ratio 4", *pair(experiment="E3", category="ratio 4, focus 80%")),
            ("Focus 30%", *pair(experiment="E3", category="ratio 8, focus 30%")),
            ("Focus 100%", *pair(experiment="E3", category="ratio 8, focus 100%")),
            ("Imbalance 50:1", *pair(experiment="E4", category="50:1")),
            ("Imbalance 100:1", *pair(experiment="E4", category="100:1")),
            ("3 clients per round", *pair(experiment="E8", category="3 per round")),
            ("52 clients", *pair(experiment="E9", category="32 large, 20 small")),
            ("CIFAR-10", *pair(experiment="E10", category="CIFAR-10")),
            ("CIFAR-100", *pair(experiment="E10", category="CIFAR-100")),
            ("EMNIST Balanced", *pair(experiment="E10", category="EMNIST Balanced")),
            ("Small CNN from scratch", *pair(experiment="E11"))]
    fig, axis = plt.subplots(figsize=(5.8, 5.2))
    gain_rows(axis, rows)
    axis.set_xlabel(f"{GAIN_TEXT}, right of 0: uniform wins")
    final_and_early_legend(fig)
    save_figure(fig, "F35_overview", "Gain of uniform averaging in all conditions",
                f"Strong Focus. Each row changes one thing in the default setting ({SETTING}). "
                f"{BARS}. 4 seeds for the small CNN, 8 or 10 for the rest.", "Overview",
                "Main paper")


def figure_learning_rate():
    trial = RUNS[(RUNS.experiment == "E0") & (RUNS.scenario == "Strong Focus")]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 2.6), sharey=True)
    for axis, kind in zip(axes, KINDS):
        for beta, (_, color, marker) in AVERAGING.items():
            rows = trial[(trial.part == kind) & (trial.beta == beta) & (trial.learning_rate < 1)]
            values = rows.groupby("learning_rate").val_tail_f1.mean()
            axis.plot(values.index, values, color=color)
            dot(axis, values.index, values, color, marker, 7)
        axis.set_xscale("log")
        axis.set_xticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"])
        axis.minorticks_off()
        axis.set_title(kind)
        axis.set_xlabel("Learning rate")
        axis.grid(axis="y")
    axes[0].set_ylabel("Validation tail F1 (%)")
    averaging_legend(fig)
    save_figure(fig, "F36_learning_rate", "Weighted averaging depends more on the learning rate",
                "The gain is larger at lower learning rates, where weighted averaging learns the "
                "tail classes slowly. At a rate of 1 training broke down for both methods. The "
                "study uses 0.3, the best rate on validation images. Strong Focus, trial runs with "
                f"2 seeds. {SETTING}.", "Overview", "Appendix")


def test_heads_and_tails(row):
    return [list(part) for part in splits.head_and_tail_classes(row.dataset, row.seed)]


def figure_mistakes():
    rows = RUNS[(RUNS.experiment == "E1") & (RUNS.part == "One epoch")
                & (RUNS.scenario == "Strong Focus") & RUNS.beta.isin([0.0, 1.0])]
    hundred = RUNS[(RUNS.experiment == "E4") & (RUNS.category == "100:1")
                   & (RUNS.scenario == "Strong Focus")]
    matrices = load_matrices([*rows.run_id, *hundred.run_id])
    parts = []
    for level, group in (("15:1", rows), ("100:1", hundred)):
        for row in group.itertuples():
            heads, tails = test_heads_and_tails(row)
            matrix = matrices[row.run_id]
            matrix = 100 * matrix / matrix.sum(axis=1, keepdims=True)
            correct = np.diag(matrix)[tails].mean()
            to_head = matrix[np.ix_(tails, heads)].sum(axis=1).mean()
            parts.append((level, row.beta, correct, to_head, 100 - correct - to_head))
    table = pd.DataFrame(parts, columns=["level", "beta", "correct", "head", "tail"])
    table = table.groupby(["level", "beta"]).mean()
    colors = {"correct": "#00b894", "head": "#9a9a9a", "tail": "#dcdcdc"}
    names = {"correct": "Recognized correctly", "head": "Mistaken for a common class",
             "tail": "Mistaken for another rare class"}
    order = [("15:1", 1.0), ("15:1", 0.0), ("100:1", 1.0), ("100:1", 0.0)]
    fig, axis = plt.subplots(figsize=(5.6, 2.5))
    for place, key in zip((3.3, 2.5, 1.0, 0.2), order):
        left = 0
        for name, color in colors.items():
            value = table.loc[key, name]
            axis.barh(place, value, left=left, height=0.6, color=color, edgecolor="white",
                      linewidth=1.5)
            if value > 6:
                axis.text(left + value / 2, place, f"{value:.0f}%", ha="center", va="center")
            left += value
    axis.set_yticks((3.3, 2.5, 1.0, 0.2), [f"{level}, {'weighted' if beta else 'uniform'}"
                                           for level, beta in order])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_xlim(0, 100)
    axis.set_xlabel("Test images of the tail classes (%)")
    fig.legend(handles=[Patch(color=colors[name], label=text) for name, text in names.items()],
               loc="outside lower center", ncols=3, fontsize=7.5)
    save_figure(fig, "F37_mistakes", "What happens to images of rare classes",
                "With weighted averaging, more rare images are mistaken for common classes. Strong "
                "Focus at two levels of imbalance, EuroSAT, size ratio 8, focus 80%, one epoch, 400 "
                "rounds, 10 seeds (15:1) and 8 seeds (100:1).", "Overview", "Main paper")


CLASS_NAMES = ("Annual crop", "Forest", "Herbaceous veg.", "Highway", "Industrial", "Pasture",
               "Permanent crop", "Residential", "River", "Sea or lake")     # alphabetical folders


def figure_classes():
    rows = RUNS[(RUNS.experiment == "E1") & (RUNS.part == "One epoch")
                & (RUNS.scenario == "Strong Focus") & RUNS.beta.isin([0.0, 1.0])]
    matrices = load_matrices(rows.run_id)
    found = []
    for row in rows.itertuples():
        matrix = matrices[row.run_id]
        f1 = 200 * np.diag(matrix) / (matrix.sum(axis=0) + matrix.sum(axis=1))
        _, tails = test_heads_and_tails(row)
        found += [(CLASS_NAMES[c], row.seed, row.beta, f1[c]) for c in tails]
    table = pd.DataFrame(found, columns=["name", "seed", "beta", "f1"])
    means = table.pivot_table(index="name", columns="beta", values="f1")
    counts = table[table.beta == 0.0].groupby("name").size()
    means = means.loc[(means[0.0] - means[1.0]).sort_values().index]
    fig, axis = plt.subplots(figsize=(5.2, 3.3))
    for place, name in enumerate(means.index):
        axis.plot(means.loc[name], [place, place], color="#cfcfcf", linewidth=2.5)
        for beta, (_, color, marker) in AVERAGING.items():
            dot(axis, means.loc[name, beta], place, color, marker, 7)
        axis.annotate(f"{means.loc[name, 0.0] - means.loc[name, 1.0]:+.1f}",
                      (means.loc[name].max(), place), xytext=(7, 0), textcoords="offset points",
                      va="center", fontsize=7.5)
    axis.set_yticks(range(len(means)), [f"{name} ({counts[name]})" for name in means.index])
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.set_ylim(-0.6, len(means) - 0.4)
    axis.set_xlabel("Test F1 when the class is rare (%)")
    axis.grid(axis="x")
    averaging_legend(fig)
    save_figure(fig, "F38_classes", "Which classes gain",
                "F1 of each EuroSAT class, averaged over the seeds in which it is a tail class "
                f"(number in brackets). Strong Focus, one epoch. {SETTING}.", "Overview",
                "Appendix")


STEPS = (figure_client_weights, figure_scenarios, figure_tail_share, figure_main_scores, figure_main_gains,
         figure_all_scores_gain, figure_beta,
         lambda: figure_curves("One epoch", "F08_curves_one_epoch", "Main paper"),
         lambda: figure_curves("8 fixed steps", "F09_curves_8_steps", "Appendix"),
         figure_gain_curves, figure_seeds, figure_splits, figure_methods, figure_all_settings,
         figure_size_and_focus, figure_imbalance, figure_clients, figure_swap_parts,
         figure_swap_versions, figure_swap_seeds, figure_local_training, figure_specialization,
         figure_algorithms, figure_three_scores, figure_tuning, figure_datasets, figure_small_cnn,
         figure_overview, figure_learning_rate, figure_mistakes, figure_classes)


def make_all():
    for step in STEPS:
        step()


if __name__ == "__main__":
    make_all()
    print(f"{len(FIGURES)} figures written to {HERE / 'figures'}")
    sys.exit(0)
