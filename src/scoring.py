"""Scores, gains, intervals, labels, the choices made by trial runs, and the predictions.

All scores are percentages, so a difference of 1 means one percentage point.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

SCORES = ("tail_f1", "head_recall", "overall_accuracy", "tail_recall")
MEASURES = {
    "test_tail_f1": "Tail F1",
    "test_head_recall": "Head recall",
    "test_overall_accuracy": "Overall accuracy",
}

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


def final_scores(curve, test_matrices, heads, tails):
    """Average the last three checks. The best round is never picked."""
    results = {f"val_{name}": value for name, value in average_scores(curve[-3:]).items()}
    test_scores = {name: None for name in SCORES}
    if test_matrices:
        test_scores = average_scores([scores_from_matrix(matrix, heads, tails)
                                      for matrix in test_matrices])
    results.update({f"test_{name}": value for name, value in test_scores.items()})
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
        recalls = [average_of(side, results, "test_tail_recall") for side in (weighted, uniform)]
        for measure, measure_name in MEASURES.items():
            first = scores_by_seed(weighted, results, measure)
            second = scores_by_seed(uniform, results, measure)
            gains = paired_differences(first, second)
            if not gains:
                continue
            average, low, high = average_and_interval(list(gains.values()))
            label = label_for(average, low, high)
            if label and all(recall is not None and recall < 10 for recall in recalls):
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


SWAP_DIFFERENCES = {
    "B - A (gain of uniform)": ("A", "B"),
    "C - A (recovered by copying uniform)": ("A", "C"),
    "B - D (removed by copying weighted)": ("D", "B"),
}


def swap_table(runs, results):
    """Differences between the versions of E5 in tail F1."""
    rows = []
    for part, scenario in dict.fromkeys((run.part, run.settings["scenario"]) for run in runs):
        scores = versions_by_seed(runs, results, part, scenario)
        for name, (first, second) in SWAP_DIFFERENCES.items():
            differences = paired_differences(scores[first], scores[second])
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


def tail_f1_around(curve, wanted_rounds, fallback):
    """Average validation tail F1 at the wanted rounds, or at the fallback check if none exist."""
    values = [check["tail_f1"] for check in curve if check["round"] in wanted_rounds]
    return float(np.mean(values)) if values else curve[fallback]["tail_f1"]


def pick_rounds(runs, curves, learning_rate):
    """Use 200 rounds if every tail F1 change before round 200 is below 1 point, else 400."""
    changes = {}
    for run in runs:
        settings = run.settings
        if settings["learning_rate"] == learning_rate and run.run_id in curves:
            curve = sorted(curves[run.run_id], key=lambda check: check["round"])
            # A quick test has no such rounds, so it compares its first and last check.
            change = (tail_f1_around(curve, (180, 190, 200), fallback=-1)
                      - tail_f1_around(curve, (130, 140, 150), fallback=0))
            name = (f"{settings['scenario']}, beta {settings['beta']:g}, "
                    f"{settings['local_amount']} {settings['local_kind']}")
            changes.setdefault(name, []).append(change)
    changes = {name: float(np.mean(values)) for name, values in changes.items()}
    flat = bool(changes) and all(abs(change) < 1 for change in changes.values())
    return (200 if flat else 400), changes


# ---------------------------------------------------------------------------
# The three predictions
# ---------------------------------------------------------------------------

def verdict(name, claim, result, details):
    return {"prediction": name, "claim": claim, "verdict": result, "details": details}


def test_p1(runs, results, random_splits):
    """Does the change in tail share predict the winner in at least 27 of 30 splits?"""
    claim = ("P1: Direction", "Tail share predicts the winner in at least 27 of the 30 random "
             "splits where uniform changes it by 20% or more")
    change_of = {int(row["split"]): float(row["change"]) for row in random_splits
                 if row["group"] in ("raises", "lowers")}
    weighted = scores_by_seed([run for run in runs if run.settings["beta"] == 1.0], results,
                              "test_tail_f1")
    uniform = scores_by_seed([run for run in runs if run.settings["beta"] == 0.0], results,
                             "test_tail_f1")
    gains = {split: gain for split, gain in paired_differences(weighted, uniform).items()
             if split in change_of}
    right = sum(np.sign(gain) == np.sign(change_of[split] - 1) for split, gain in gains.items())
    details = f"Tail share predicted the winner in {right} of {len(gains)} finished splits."
    if right >= 27:
        return verdict(*claim, SUPPORTED, details)
    if len(gains) - right > 3:
        return verdict(*claim, NOT_SUPPORTED, details)
    return verdict(*claim, NOT_FINISHED, details + " All 30 are needed for a verdict.")


def test_p2(runs, results):
    """Does swapping the class influence move at least half of the gain, both ways?"""
    claim = ("P2: Cause", "Giving weighted averaging the class influence of uniform recovers at "
             "least half of the gain, and the reverse swap removes at least half")
    per_scenario = [versions_by_seed(runs, results, "8 fixed steps", scenario)
                    for scenario in ("Strong Focus", "Distributed Tails")]
    seeds = [seed for seed in per_scenario[0]["A"]
             if all(seed in scores[version] for scores in per_scenario for version in "ABCD")]
    planned_seeds = {run.settings["seed"] for run in runs}
    if len(seeds) < 2:
        return verdict(*claim, NOT_FINISHED,
                       f"All four versions are finished for {len(seeds)} seeds; at least 2 are "
                       "needed.")

    def by_seed(first, second):
        return [np.mean([scores[second][seed] - scores[first][seed] for scores in per_scenario])
                for seed in seeds]

    gain, low, high = average_and_interval(by_seed("A", "B"))
    seeds_text = f"Based on {len(seeds)} of {len(planned_seeds)} seeds."
    gain_text = f"The gain B - A is {gain:.1f} points (95% interval {low:.1f} to {high:.1f})."
    if label_for(gain, low, high) != "Clear win":
        return verdict(*claim, CANNOT_TEST,
                       f"{gain_text} This is not a clear win, so there is no clear gain to "
                       f"explain. {seeds_text}")
    recovered = np.mean(by_seed("A", "C")) / gain
    removed = np.mean(by_seed("D", "B")) / gain
    supported = recovered >= 0.5 and removed >= 0.5
    return verdict(*claim, SUPPORTED if supported else NOT_SUPPORTED,
                   f"{gain_text} Copying the influence of uniform recovered {100 * recovered:.0f}% "
                   f"of it, and the reverse swap removed {100 * removed:.0f}%. {seeds_text}")


def test_p3(runs, results):
    """Is the extra gain from specialization larger at 16 local steps than at 1?"""
    claim = ("P3: Local training", "The extra gain from specialization is at least 2 points "
             "larger at 16 local steps than at 1")

    def gains(scenario, steps):
        chosen = [run for run in runs if run.part == "B" and run.settings["scenario"] == scenario
                  and run.settings["local_amount"] == steps]
        sides = [scores_by_seed([run for run in chosen if run.settings["beta"] == beta], results,
                                "test_tail_f1") for beta in (1.0, 0.0)]
        return paired_differences(*sides)

    def extra(steps):
        return paired_differences(gains("Distributed Tails", steps), gains("Strong Focus", steps))

    differences = paired_differences(extra(1), extra(16))
    if len(differences) < 2:
        return verdict(*claim, NOT_FINISHED,
                       f"All needed runs are finished for {len(differences)} seeds; at least 2 "
                       "are needed.")
    average, low, high = average_and_interval(list(differences.values()))
    planned_seeds = {run.settings["seed"] for run in runs}
    supported = average >= 2 and low > 0
    return verdict(*claim, SUPPORTED if supported else NOT_SUPPORTED,
                   f"The extra gain is {average:.1f} points larger at 16 steps than at 1 step "
                   f"(95% interval {low:.1f} to {high:.1f}). "
                   f"Based on {len(differences)} of {len(planned_seeds)} seeds.")
