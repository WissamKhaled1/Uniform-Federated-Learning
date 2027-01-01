"""Scores, gains, intervals, labels, the choices made by trial runs, and the predictions.

All scores are percentages, so a difference of 1 means one percentage point.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.splits import LOWERS_TO, RAISES_FROM, split_of_seed

SCORES = ("tail_f1", "head_recall", "overall_accuracy", "tail_recall")
# "Early" is the score after a quarter of the rounds. It shows what happens when clients cannot
# communicate often.
EARLY_TAIL_F1 = "Tail F1 after a quarter of the rounds"
MEASURES = {
    "test_tail_f1": "Tail F1",
    "early_test_tail_f1": EARLY_TAIL_F1,
    "test_head_recall": "Head recall",
    "test_overall_accuracy": "Overall accuracy",
}

# Below this average tail recall (in %), a method has not learned the tail classes.
LEARNED_TAIL_RECALL = 10

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT SUPPORTED"
CANNOT_TEST = "CANNOT BE TESTED"
NOT_FINISHED = "NOT ENOUGH FINISHED RUNS"


# ---------------------------------------------------------------------------
# Scoring one run
# ---------------------------------------------------------------------------

def scores_from_matrix(matrix, heads, tails):
    """The four scores of one check, from a confusion matrix (rows are the true classes)."""
    correct = np.diag(matrix).astype(float)
    n_true, n_guessed = matrix.sum(axis=1), matrix.sum(axis=0)
    recall = correct / np.maximum(n_true, 1)
    # F1 = 2 * correct / (true + guessed). It becomes 0 when it is undefined.
    f1 = 2 * correct / np.maximum(n_true + n_guessed, 1)
    return {
        "tail_f1": 100 * float(f1[tails].mean()),
        "head_recall": 100 * float(recall[heads].mean()),
        "overall_accuracy": 100 * float(recall.mean()),
        "tail_recall": 100 * float(recall[tails].mean()),
    }


def average_scores(list_of_scores):
    return {name: float(np.mean([scores[name] for scores in list_of_scores])) for name in SCORES}


def is_not_flat(curve):
    """True if the tail F1 still moved 1 point or more in the last 50 rounds.

    Returns None when the run is too short to have checks 50 rounds earlier.
    """
    tail_f1 = {check["round"]: check["tail_f1"] for check in curve}
    last = [check["round"] for check in curve][-3:]
    earlier = [number - 50 for number in last]
    if len(last) < 3 or any(number not in tail_f1 for number in earlier):
        return None
    change = np.mean([tail_f1[n] for n in last]) - np.mean([tail_f1[n] for n in earlier])
    return bool(abs(change) >= 1)


def final_scores(curve, test_matrices, early_checks, final_checks, heads, tails):
    """Average three checks for the early score and the last three for the final score.

    test_matrices maps a round to its confusion matrix. It is empty for trial runs.
    """
    results = {}
    for prefix, wanted in (("", final_checks), ("early_", early_checks)):
        validation = average_scores([check for check in curve if check["round"] in wanted])
        test = {name: None for name in SCORES}
        if test_matrices:
            test = average_scores([scores_from_matrix(test_matrices[number], heads, tails)
                                   for number in wanted])
        results.update({f"{prefix}val_{name}": value for name, value in validation.items()})
        results.update({f"{prefix}test_{name}": value for name, value in test.items()})
    results["not_flat"] = is_not_flat(curve)
    return results


# ---------------------------------------------------------------------------
# Averages, intervals and labels
# ---------------------------------------------------------------------------

def average_and_interval(values):
    """Average with its 95% confidence interval. No interval with fewer than two values."""
    values = np.asarray(values, dtype=float)
    average = float(values.mean())
    if len(values) < 2:
        return average, None, None
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return average, float(average - half), float(average + half)


def label_for(average, low, high):
    """The label of a difference. Empty when there is no interval."""
    if low is None:
        return ""
    if (low > 0 or high < 0) and abs(average) >= 2:
        return "Clear win" if average > 0 else "Clear loss"
    if low >= -2 and high <= 2:
        return "About the same"
    return "Unclear"


def scores_by_seed(runs, results, measure):
    """Final score per seed, for the runs that are finished."""
    scores = {}
    for run in runs:
        row = results.get(run.run_id)
        if row is not None and not pd.isna(row[measure]):
            scores[run.settings["seed"]] = float(row[measure])
    return scores


def paired_differences(first, second):
    """second minus first, for every seed that both have. Returns {seed: difference}."""
    return {seed: second[seed] - first[seed] for seed in sorted(first) if seed in second}


def average_of(runs, results, column):
    values = [results[run.run_id][column] for run in runs if run.run_id in results]
    values = [float(value) for value in values if not pd.isna(value)]
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------------------
# Uniform against weighted
# ---------------------------------------------------------------------------

def is_plain_comparison(run):
    """True for the runs that a gain is made of: beta 1 or 0 without a swapped influence."""
    settings = run.settings
    return (settings["scenario"] != "Pooled" and settings["class_influence"] == "own"
            and settings["beta"] in (0.0, 1.0))


def group_runs(runs):
    """Group the runs of one experiment by what they have in common, keeping their order."""
    groups = {}
    for run in runs:
        key = (run.part, run.category, run.settings["scenario"])
        groups.setdefault(key, []).append(run)
    return groups


def gain_table(runs, results):
    """One row per comparison and measure: both scores, the gain, its interval and label."""
    rows = []
    for (part, category, scenario), group in group_runs(
            [run for run in runs if is_plain_comparison(run)]).items():
        weighted = [run for run in group if run.settings["beta"] == 1.0]
        uniform = [run for run in group if run.settings["beta"] == 0.0]
        for measure, measure_name in MEASURES.items():
            recall_column = ("early_test_tail_recall" if measure.startswith("early")
                             else "test_tail_recall")
            recalls = [average_of(side, results, recall_column) for side in (weighted, uniform)]
            first = scores_by_seed(weighted, results, measure)
            second = scores_by_seed(uniform, results, measure)
            gains = paired_differences(first, second)
            if not gains:
                continue
            average, low, high = average_and_interval(list(gains.values()))
            label = label_for(average, low, high)
            if label and all(recall is not None and recall < LEARNED_TAIL_RECALL
                             for recall in recalls):
                label += ", inconclusive"
            rows.append({
                "part": part, "category": category, "scenario": scenario,
                "measure": measure_name,
                "weighted": np.mean([first[seed] for seed in gains]),
                "uniform": np.mean([second[seed] for seed in gains]),
                "gain": average, "low": low, "high": high, "label": label, "seeds": len(gains),
                "tail_share_weighted": average_of(weighted, results, "tail_share_percent"),
                "tail_share_uniform": average_of(uniform, results, "tail_share_percent"),
                "tail_share_note": next((results[run.run_id]["tail_share_note"] or ""
                                         for run in group if run.run_id in results), ""),
                "runs_not_flat": sum(str(results[run.run_id]["not_flat"]) == "True"
                                     for run in group if run.run_id in results),
            })
    return pd.DataFrame(rows)


def pooled_table(runs, results):
    """Tail F1 of every method minus the tail F1 of the pooled model."""
    pooled = {}
    for run in runs:
        if run.settings["scenario"] == "Pooled":
            pooled.setdefault(run.category, []).append(run)
    rows = []
    federated = [run for run in runs if run.settings["scenario"] != "Pooled"]
    for (part, category, scenario), group in group_runs(federated).items():
        reference = scores_by_seed(pooled.get(category, []), results, "test_tail_f1")
        for beta in sorted({run.settings["beta"] for run in group}):
            method = [run for run in group if run.settings["beta"] == beta]
            scores = scores_by_seed(method, results, "test_tail_f1")
            differences = paired_differences(reference, scores)
            if not differences:
                continue
            average, low, high = average_and_interval(list(differences.values()))
            label = label_for(average, low, high)
            rows.append({
                "part": part, "category": category, "scenario": scenario, "beta": beta,
                "tail_f1": np.mean([scores[seed] for seed in differences]),
                "pooled_tail_f1": np.mean([reference[seed] for seed in differences]),
                "difference": average, "low": low, "high": high, "label": label,
                "disadvantages_tail_classes":
                    "" if not label else "yes" if label == "Clear loss" else "no",
                "seeds": len(differences),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E5: the four versions
# ---------------------------------------------------------------------------

def versions_by_seed(runs, results, part, scenario, measure="test_tail_f1"):
    """Scores of versions A, B, C and D per seed, for one scenario and kind of training."""
    scores = {}
    for version in "ABCD":
        chosen = [run for run in runs if run.part == part and run.category == version
                  and run.settings["scenario"] == scenario]
        scores[version] = scores_by_seed(chosen, results, measure)
    return scores


def split_the_gain(scores):
    """Split the gain B - A of every seed into two parts that add up to the whole gain.

    influence  what changes when only the class influence is swapped: average of C - A and B - D
    averaging  what changes when only the averaging is swapped: average of B - C and D - A
    """
    parts = {"gain": {}, "influence": {}, "averaging": {}}
    for seed in scores["A"]:
        if all(seed in scores[version] for version in "ABCD"):
            a, b, c, d = [scores[version][seed] for version in "ABCD"]
            parts["gain"][seed] = b - a
            parts["influence"][seed] = ((c - a) + (b - d)) / 2
            parts["averaging"][seed] = ((b - c) + (d - a)) / 2
    return parts


SWAP_DIFFERENCES = {
    "B - A (gain of uniform)": ("A", "B"),
    "C - A (recovered by copying uniform)": ("A", "C"),
    "B - D (removed by copying weighted)": ("D", "B"),
}
GAIN_PARTS = {
    "Part of the gain from class influence": "influence",
    "Part of the gain from averaging itself": "averaging",
}


def swap_table(runs, results):
    """Differences between the versions of E5 in tail F1."""
    rows = []
    for part, scenario in dict.fromkeys((run.part, run.settings["scenario"]) for run in runs):
        scores = versions_by_seed(runs, results, part, scenario)
        rows_of = {name: paired_differences(scores[first], scores[second])
                   for name, (first, second) in SWAP_DIFFERENCES.items()}
        parts = split_the_gain(scores)
        rows_of.update({name: parts[part] for name, part in GAIN_PARTS.items()})
        for name, differences in rows_of.items():
            if differences:
                average, low, high = average_and_interval(list(differences.values()))
                rows.append({"part": part, "scenario": scenario, "difference": name,
                             "points": average, "low": low, "high": high,
                             "label": label_for(average, low, high), "seeds": len(differences)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Choices made by trial runs (validation scores only)
# ---------------------------------------------------------------------------

def pick_best(runs, results, value_of):
    """Pick the value with the best average validation overall accuracy.

    A condition (scenario, beta, kind of training, seed) counts only if every value
    finished it, so that one failed run cannot favour a value.
    Returns the best value and the average score of each value.
    """
    scores = {}
    for run in runs:
        if run.run_id in results:
            settings = run.settings
            condition = (settings["scenario"], settings["beta"], settings["local_kind"],
                         settings["seed"])
            row = scores.setdefault(condition, {})
            row[value_of(settings)] = float(results[run.run_id]["val_overall_accuracy"])
    values = sorted({value_of(run.settings) for run in runs})
    complete = [row for row in scores.values() if len(row) == len(values)]
    if not complete:
        return None, {}
    averages = {value: float(np.mean([row[value] for row in complete])) for value in values}
    return max(values, key=lambda value: averages[value]), averages


def best_tail_recall(runs, results, learning_rate):
    """Validation tail recall of the better averaging method at one learning rate."""
    recalls = {}
    for run in runs:
        if run.settings["learning_rate"] == learning_rate and run.run_id in results:
            recall = float(results[run.run_id]["val_tail_recall"])
            recalls.setdefault(run.settings["beta"], []).append(recall)
    return max(float(np.mean(values)) for values in recalls.values())


# ---------------------------------------------------------------------------
# The three predictions
# ---------------------------------------------------------------------------

def verdict(name, claim, result, details):
    return {"prediction": name, "claim": claim, "verdict": result, "details": details}


def gain_per_split(runs, results):
    """Average gain in tail F1 of every random split whose repeats are all finished."""
    sides = [scores_by_seed([run for run in runs if run.settings["beta"] == beta], results,
                            "test_tail_f1") for beta in (1.0, 0.0)]
    gains = {}
    for seed, gain in paired_differences(*sides).items():
        gains.setdefault(split_of_seed(seed), []).append(gain)
    planned = {}
    for run in runs:
        planned.setdefault(split_of_seed(run.settings["seed"]), set()).add(run.settings["seed"])
    return {split: float(np.mean(values)) for split, values in gains.items()
            if len(values) == len(planned[split])}


def test_p1(runs, results, random_splits):
    """Does the change in tail share predict the winner in at least 27 of 30 splits?"""
    claim = ("P1: Direction", "Tail share predicts the winner in at least 27 of the 30 random "
             f"splits where uniform multiplies it by {RAISES_FROM:g} or more, or by "
             f"{LOWERS_TO:g} or less")
    change_of = {int(row["split"]): float(row["change"]) for row in random_splits}
    counted = {int(row["split"]) for row in random_splits if row["group"] in ("raises", "lowers")}
    all_gains = gain_per_split(runs, results)
    gains = {split: gain for split, gain in all_gains.items() if split in counted}
    right = sum(np.sign(gain) == np.sign(change_of[split] - 1) for split, gain in gains.items())
    details = f"Tail share predicted the winner in {right} of {len(gains)} finished splits."
    if len(all_gains) >= 10:
        logs = [math.log(change_of[split]) for split in all_gains]
        correlation = np.corrcoef(logs, list(all_gains.values()))[0, 1]
        details += (f" Over all {len(all_gains)} finished splits, the correlation between the gain "
                    f"and the logarithm of the change is {correlation:.2f}.")
    if right >= 27:
        return verdict(*claim, SUPPORTED, details)
    if len(gains) - right > 3:
        return verdict(*claim, NOT_SUPPORTED, details)
    return verdict(*claim, NOT_FINISHED, details + " All 30 are needed for a verdict.")


def average_per_seed(dictionaries):
    """Average several {seed: value} dictionaries, for the seeds that all of them have."""
    common = set.intersection(*[set(values) for values in dictionaries])
    return {seed: float(np.mean([values[seed] for values in dictionaries]))
            for seed in sorted(common)}


def test_p2(runs, results):
    """Does class influence explain more than half of the gain?"""
    claim = ("P2: Cause", "The change in class influence explains more than half of the gain")
    broken = sum(str(results[run.run_id].get("diverged")) == "True" for run in runs
                 if run.run_id in results and run.part == "8 fixed steps")
    if broken:
        return verdict(*claim, CANNOT_TEST,
                       f"In {broken} of these runs the training broke down.")
    split_gains = [split_the_gain(versions_by_seed(runs, results, "8 fixed steps", scenario))
                   for scenario in ("Strong Focus", "Distributed Tails")]
    parts = {name: average_per_seed([one[name] for one in split_gains])
             for name in ("gain", "influence", "averaging")}
    n_seeds = len(parts["gain"])
    planned_seeds = {run.settings["seed"] for run in runs}
    if n_seeds < 2:
        return verdict(*claim, NOT_FINISHED,
                       f"All four versions are finished for {n_seeds} seeds; at least 2 are "
                       "needed.")
    gain, low, high = average_and_interval(list(parts["gain"].values()))
    seeds_text = f"Based on {n_seeds} of {len(planned_seeds)} seeds."
    gain_text = f"The gain B - A is {gain:.1f} points (95% interval {low:.1f} to {high:.1f})."
    if label_for(gain, low, high) != "Clear win":
        return verdict(*claim, CANNOT_TEST,
                       f"{gain_text} This is not a clear win, so there is no clear gain to "
                       f"explain. {seeds_text}")
    influence = float(np.mean(list(parts["influence"].values())))
    averaging = float(np.mean(list(parts["averaging"].values())))
    # The two parts add up to the gain. So "more than half" means: influence minus averaging > 0.
    difference = paired_differences(parts["averaging"], parts["influence"])
    _, low, high = average_and_interval(list(difference.values()))
    return verdict(*claim, SUPPORTED if low > 0 else NOT_SUPPORTED,
                   f"{gain_text} Class influence explains {influence:.1f} points "
                   f"({100 * influence / gain:.0f}%) and averaging itself {averaging:.1f} points. "
                   f"The first part is larger by {influence - averaging:.1f} points "
                   f"(95% interval {low:.1f} to {high:.1f}). {seeds_text}")


def rise_with_steps(extra_per_steps):
    """Fit a straight line through extra gain against log2(steps).

    Returns how much the line rises from the smallest to the largest number of steps.
    """
    x = np.log2(list(extra_per_steps))
    slope = np.polyfit(x, list(extra_per_steps.values()), 1)[0]
    return float(slope * (x.max() - x.min()))


def test_p3(runs, results):
    """Does the extra gain from specialization grow with the number of local steps?"""
    claim = ("P3: Local training", "The extra gain from specialization grows by at least 1 point "
             "from 1 to 16 local steps")
    runs = [run for run in runs if run.part == "B"]
    all_steps = sorted({run.settings["local_amount"] for run in runs})

    def gains(scenario, steps):
        chosen = [run for run in runs if run.settings["scenario"] == scenario
                  and run.settings["local_amount"] == steps]
        sides = [scores_by_seed([run for run in chosen if run.settings["beta"] == beta], results,
                                "test_tail_f1") for beta in (1.0, 0.0)]
        return paired_differences(*sides)

    extra = {steps: paired_differences(gains("Distributed Tails", steps),
                                       gains("Strong Focus", steps)) for steps in all_steps}
    seeds = sorted(set.intersection(*[set(values) for values in extra.values()]))
    if len(seeds) < 2:
        return verdict(*claim, NOT_FINISHED,
                       f"All needed runs are finished for {len(seeds)} seeds; at least 2 are "
                       "needed.")
    rises = [rise_with_steps({steps: extra[steps][seed] for steps in all_steps})
             for seed in seeds]
    average, low, high = average_and_interval(rises)
    planned_seeds = {run.settings["seed"] for run in runs}
    per_steps = ", ".join(f"{np.mean([extra[steps][seed] for seed in seeds]):.1f}"
                          for steps in all_steps)
    return verdict(*claim, SUPPORTED if average >= 1 and low > 0 else NOT_SUPPORTED,
                   f"The extra gain is {per_steps} points at {', '.join(map(str, all_steps))} "
                   f"steps. A line through these points rises by {average:.1f} points "
                   f"(95% interval {low:.1f} to {high:.1f}). "
                   f"Based on {len(seeds)} of {len(planned_seeds)} seeds.")
