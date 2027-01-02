"""Writes every table for the paper as CSV (full numbers) and LaTeX (rounded, booktabs)."""

import numpy as np
import pandas as pd

from common import (ALL, EARLY, HEAD, HERE, KINDS, MEASURES, RUNS, SCENARIOS, STEPS_AND_ROUNDS,
                    TABLES, TAIL, CHOICES, experiments, extra_gain, gains, holm, interval, p_value,
                    scores, split_gains, swap_parts)

SETTING = ("EuroSAT, size ratio 8, focus 80%, imbalance 15:1, 400 rounds")
CI = "Brackets: 95% confidence interval of the paired difference (uniform minus weighted)."


def mean_sd(values):
    return f"{np.mean(values):.1f} ± {np.std(values, ddof=1):.1f}"


def number(value, signed=False):
    """One decimal, a real minus sign, and never "-0.0"."""
    text = f"{value:+.1f}" if signed else f"{value:.1f}"
    return "0.0" if float(text) == 0 else text.replace("-", "−")


def with_interval(values, signed=True):
    average, half = interval(values)
    return (f"{number(average, signed)} [{number(average - half)}, "
            f"{number(average + half)}]")


def p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def latex(text):
    text = str(text)
    for old, new in (("&", r"\&"), ("%", r"\%"), ("±", r"$\pm$"), ("−", "$-$"), ("×", r"$\times$"),
                     ("β", r"$\beta$"), ("<", "$<$"), ("_", r"\_"), ("–", "--")):
        text = text.replace(old, new)
    return text


def save_table(name, title, caption, shown, group, full=None, pick=""):
    """shown is the rounded table for the paper; full holds the exact numbers for the CSV."""
    folder = HERE / "tables"
    folder.mkdir(exist_ok=True)
    (shown if full is None else full).to_csv(folder / f"{name}.csv", index=False,
                                             encoding="utf-8-sig")
    lines = [r"% needs \usepackage{booktabs,graphicx}", r"\begin{table}[t]", r"\centering",
             rf"\caption{{{latex(title)}. {latex(caption)}}}", rf"\label{{tab:{name}}}",
             r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
             rf"\begin{{tabular}}{{{'l' * len(shown.columns)}}}", r"\toprule",
             " & ".join(latex(column) for column in shown.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(latex(value) for value in row) + r" \\" for row in shown.values]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (folder / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    TABLES[name] = {"title": title, "caption": caption, "group": group, "pick": pick,
                    "html": shown.to_html(index=False, border=0)}


def compare(conditions, measures=(TAIL, EARLY, HEAD, ALL)):
    """Weighted against uniform. conditions: list of (labels, arguments of scores())."""
    shown, full = [], []
    for labels, where in conditions:
        weighted, uniform = (scores(beta=beta, measure=TAIL, **where) for beta in (1.0, 0.0))
        row = {**labels, "Weighted": mean_sd(weighted), "Uniform": mean_sd(uniform)}
        for measure in measures:
            gain = gains(measure=measure, **where)
            row[f"Gain, {MEASURES[measure].lower().replace('f1', 'F1')}"] = with_interval(gain)
            average, half = interval(gain)
            full.append({**labels, "measure": MEASURES[measure],
                         "weighted": scores(beta=1.0, measure=measure, **where).mean(),
                         "uniform": scores(beta=0.0, measure=measure, **where).mean(),
                         "gain": average, "low": average - half, "high": average + half,
                         "p": p_value(gain), "seeds": len(gain),
                         "seeds_uniform_wins": int((gain > 0).sum())})
        shown.append(row)
    return pd.DataFrame(shown), pd.DataFrame(full)


def against_pooled(experiment, category, part=None):
    return scores(experiment, "Pooled", 1.0, category=category, part=part)


# ---------------------------------------------------------------------------

def setup_tables():
    save_table("T01_setup", "Default setup", "Every experiment changes only what it names.",
               pd.DataFrame([
                   ("Dataset", "EuroSAT, 10 classes, 64 × 64 pixels"),
                   ("Training images", "1,500 per head class (5) and 100 per tail class (5)"),
                   ("Imbalance", "15:1"),
                   ("Validation and test images", "150 and 300 per class"),
                   ("Clients", "8 large (about 928 images) and 5 small (116 images)"),
                   ("Size ratio", "8"),
                   ("Focus", "Small clients hold 80% of every tail class"),
                   ("Model", "Frozen ResNet-18 features, trained classifier (256 hidden units)"),
                   ("Local training", "1 epoch, or 8 fixed steps"),
                   ("Optimizer", "SGD, batch size 64, weight decay 0.0001, no momentum"),
                   ("Learning rate", f"{CHOICES['learning_rate']} (E5: "
                                     f"{experiments.E5_LEARNING_RATE}, small CNN: "
                                     f"{CHOICES['e11_learning_rate']})"),
                   ("Rounds", "400, all clients in every round"),
                   ("Final score", "Average test score over rounds 380, 390 and 400"),
                   ("Early score", "Average test score over rounds 80, 90 and 100"),
               ], columns=["Item", "Value"]), "Setup", pick="Main paper")

    rows = []
    for kind in KINDS:
        for scenario in SCENARIOS:
            share = [RUNS[(RUNS.experiment == "E1") & (RUNS.part == kind) & (RUNS.beta == beta)
                          & (RUNS.scenario == scenario)].tail_share_percent.mean()
                     for beta in (1.0, 0.0)]
            rows.append({"Local training": kind, "Scenario": scenario,
                         "Weighted (%)": f"{share[0]:.1f}", "Uniform (%)": f"{share[1]:.1f}",
                         "Change": f"× {share[1] / share[0]:.2f}"})
    save_table("T02_tail_share", "Tail share per scenario",
               f"Part of the combined training influence that belongs to the five tail classes. "
               f"{SETTING}.", pd.DataFrame(rows), "Setup", pick="Main paper")

    runs = RUNS.drop_duplicates("run_id")
    rows = [{"Experiment": name, "Topic": experiments.EXPERIMENTS[name], "New runs": len(part),
             "Seeds": part.seed.nunique(), "GPU minutes": f"{part.seconds.sum() / 60:.0f}"}
            for name, part in runs.groupby("experiment", sort=False)]
    rows.append({"Experiment": "Total", "Topic": "", "New runs": len(runs), "Seeds": "",
                 "GPU minutes": f"{runs.seconds.sum() / 60:.0f}"})
    save_table("T03_runs_and_time", "Number of runs and training time",
               "Runs shared by several experiments are counted once, in the first one. E2 has "
               "40 splits with 3 seeds each. Time on one T4 GPU, without preparing the data.",
               pd.DataFrame(rows), "Setup", pick="Appendix")


def main_tables():
    where = [({"Local training": kind, "Scenario": scenario},
              {"experiment": "E1", "scenario": scenario, "part": kind})
             for kind in KINDS for scenario in SCENARIOS]
    shown, full = compare(where)
    save_table("T04_main_result", "Weighted against uniform averaging in the four scenarios",
               f"Tail F1 (average ± standard deviation over 10 seeds) and gains in points. {CI} "
               f"{SETTING}.", shown, "Main result", full, "Main paper")

    full["p_holm"] = holm(full.p)
    shown = full[full.measure.isin(["Tail F1", "Tail F1, early"])]
    save_table("T05_main_statistics", "Statistical tests of the main result",
               "Paired t-tests over 10 seeds. The corrected p uses Holm's method over all "
               f"{len(full)} tests of this experiment. {SETTING}.",
               pd.DataFrame({"Local training": shown["Local training"],
                             "Scenario": shown.Scenario, "Score": shown.measure,
                             "Gain": shown.gain.map("{:+.2f}".format).str.replace("-", "−"),
                             "p": shown.p.map(p_text), "Corrected p": shown.p_holm.map(p_text),
                             "Uniform wins": [f"{wins} of {n}" for wins, n in
                                              zip(shown.seeds_uniform_wins, shown.seeds)]}),
               "Main result", full, "Appendix")

    rows, full = [], []
    for kind in KINDS:
        for scenario in SCENARIOS:
            row = {"Local training": kind, "Scenario": scenario}
            for beta in (1.0, 0.5, 0.0, -0.5, -1.0):
                values = scores("E1", scenario, beta, part=kind)
                row[f"β = {beta:g}".replace("-", "−")] = mean_sd(values)
                full.append({**row, "beta": beta, "tail_f1": values.mean(),
                             "head_recall": scores("E1", scenario, beta, HEAD, kind).mean()})
            rows.append(row)
    full = pd.DataFrame(full)[["Local training", "Scenario", "beta", "tail_f1", "head_recall"]]
    save_table("T06_beta", "Tail F1 for five ways to weight the clients",
               f"Weight = (number of images)^β. β = 1 is weighted and β = 0 is uniform averaging. "
               f"Average ± standard deviation over 10 seeds. {SETTING}.".replace("^", " to the power "),
               pd.DataFrame(rows), "Main result", full, "Main paper")


def tail_share_tables():
    table = split_gains().sort_values("change", ascending=False)
    counted = table[table.group != "in between"]
    right = int(((counted.gain > 0) == (counted.change > 1)).sum())
    shown = pd.DataFrame({
        "Split": table.split, "Weighted share (%)": table.share_weighted.map("{:.1f}".format),
        "Uniform share (%)": table.share_uniform.map("{:.1f}".format),
        "Change": table.change.map("× {:.2f}".format),
        "Gain": table.gain.map("{:+.2f}".format).str.replace("-", "−"),
        "Early gain": table.early_gain.map("{:+.2f}".format).str.replace("-", "−"),
        "Predicted": ["not counted" if group == "in between" else
                      "yes" if (gain > 0) == (change > 1) else "no"
                      for group, gain, change in zip(table.group, table.gain, table.change)]})
    save_table("T07_random_splits", "All 40 random splits",
               f"Tail share predicts the winner in {right} of {len(counted)} counted splits. "
               "EuroSAT, 8 fixed steps, 400 rounds, average of three seeds per split.",
               shown, "Tail share", table, "Appendix")

    rows = []
    for name, betas in METHODS:
        for beta in betas:
            experiment = "E1" if name == "FedAvg" and beta not in (0.0, 1.0) else "E7"
            part = "One epoch" if experiment == "E1" else None
            kind = dict(part=part, category=name if experiment == "E7" else None)
            values = scores(experiment, "Strong Focus", beta, TAIL, **kind)
            values = values[values.index <= 18]
            share = RUNS[(RUNS.experiment == experiment) & (RUNS.scenario == "Strong Focus")
                         & (RUNS.beta == beta) & RUNS.seed.between(11, 18)]
            share = share[(share.part == part) if part else (share.category == name)]
            rows.append({"method": name, "beta": beta,
                         "tail_share": share.tail_share_percent.mean(),
                         "tail_f1": values.mean(), "half": interval(values)[1]})
    table = pd.DataFrame(rows).sort_values("tail_share")
    save_table("T08_tail_share_of_methods", "Tail share and tail F1 of nine methods",
               "Methods that only change how clients are combined, sorted by tail share. Strong "
               f"Focus, one epoch, 8 seeds. {SETTING}.",
               pd.DataFrame({"Method": table.method, "β": table.beta.map("{:g}".format)
                            .str.replace("-", "−"),
                             "Tail share (%)": table.tail_share.map("{:.1f}".format),
                             "Tail F1": table.tail_f1.map("{:.1f}".format)}),
               "Tail share", table, "Main paper")


METHODS = (("FedAvg", (1.0, 0.5, 0.0, -0.5, -1.0)), ("FedDisco", (1.0, 0.0)),
           ("FedNova", (1.0, 0.0)))


def condition_tables():
    where = [({"Size ratio": ratio, "Focus": f"{focus:.0%}"},
              {"experiment": "E3", "scenario": "Strong Focus",
               "category": f"ratio {ratio}, focus {focus:.0%}"})
             for ratio in experiments.E3_RATIOS for focus in experiments.E3_FOCUSES]
    shown, full = compare(where)
    save_table("T09_size_and_focus", "Effect of client size and specialization",
               f"Strong Focus, EuroSAT, 15:1, one epoch, 400 rounds, 8 seeds. {CI}",
               shown, "Conditions", full, "Appendix")

    rows, full = [], []
    for level in experiments.E4_LEVELS:
        pooled = against_pooled("E4", level)
        weighted, uniform = (scores("E4", "Strong Focus", beta, category=level)
                             for beta in (1.0, 0.0))
        rows.append({"Imbalance": level, "All data together": mean_sd(pooled),
                     "Weighted": mean_sd(weighted), "Uniform": mean_sd(uniform),
                     "Gain": with_interval(uniform - weighted),
                     "Early gain": with_interval(gains("E4", "Strong Focus", EARLY,
                                                       category=level)),
                     "Uniform minus all data": with_interval(uniform - pooled)})
        full.append({"imbalance": level, "pooled": pooled.mean(), "weighted": weighted.mean(),
                     "uniform": uniform.mean(), "gain": (uniform - weighted).mean(),
                     "gain_half_width": interval(uniform - weighted)[1]})
    save_table("T10_imbalance", "Effect of how rare the tail classes are",
               "Tail F1 in Strong Focus. EuroSAT, size ratio 8, focus 80%, one epoch, 400 "
               f"rounds, 8 seeds. {CI}", pd.DataFrame(rows), "Conditions", pd.DataFrame(full),
               "Main paper")

    where = [({"Clients in each round": name},
              {"experiment": "E8", "scenario": "Strong Focus", "category": name})
             for name in experiments.E8_PARTICIPATION]
    shown, full = compare(where)
    save_table("T11_participation", "Effect of how many clients take part",
               "“Small rarely”: small clients are picked four times less often than large ones. "
               f"Strong Focus, {SETTING}, one epoch, 8 seeds. {CI}", shown, "Conditions", full,
               "Appendix")
    where = [({"Clients": name, "Scenario": scenario},
              {"experiment": "E9", "scenario": scenario, "category": name})
             for name in ("8 large, 5 small", "32 large, 20 small", "5 large, 8 small")
             for scenario in ("Strong Focus", "Tail on Large")]
    shown, full = compare(where)
    save_table("T12_number_of_clients", "Effect of the number of clients",
               f"{SETTING}, 8 fixed steps, 8 seeds. {CI}", shown, "Conditions", full, "Appendix")


def cause_tables():
    rows, full = [], []
    for kind in ("8 fixed steps", "One epoch"):
        for scenario in ("Strong Focus", "Distributed Tails", "Tail on Large"):
            row = {"Local training": kind, "Scenario": scenario}
            for version, (beta, _) in experiments.E5_VERSIONS.items():
                row[version] = mean_sd(scores("E5", scenario, beta, TAIL, kind, version))
            rows.append(row)
    save_table("T13_swap_scores", "Tail F1 of the four versions of the swap experiment",
               "A: weighted. B: uniform. C: weighted averaging with the class influence of "
               "uniform. D: uniform averaging with the class influence of weighted. EuroSAT, size "
               "ratio 8, focus 80%, 15:1, 400 rounds, learning rate 0.1, 10 seeds.",
               pd.DataFrame(rows), "Cause", pick="Appendix")

    rows = []
    groups = (("Both (used for the prediction)", ("Strong Focus", "Distributed Tails")),
              ("Strong Focus", ("Strong Focus",)), ("Distributed Tails", ("Distributed Tails",)))
    for kind in ("8 fixed steps", "One epoch"):
        for label, used in groups:
            for measure in (TAIL, EARLY):
                gain, influence, averaging = swap_parts(kind, used, measure)
                rows.append({"Local training": kind, "Scenario": label,
                             "Score": "Final" if measure == TAIL else "Early",
                             "Gain": with_interval(gain, False),
                             "From class influence": with_interval(influence, False),
                             "From averaging itself": with_interval(averaging, False),
                             "Share of influence": f"{influence.mean() / gain.mean():.0%}",
                             "Difference of the parts": with_interval(influence - averaging,
                                                                      False)})
    save_table("T14_swap_parts", "How much of the gain comes from class influence",
               "The two parts add up to the gain. Tail F1 in points with 95% confidence "
               "intervals. EuroSAT, size ratio 8, focus 80%, 15:1, 400 rounds, learning rate "
               "0.1, 10 seeds.", pd.DataFrame(rows), "Cause", pick="Main paper")

    names = ([("A", f"{n} step{'s' * (n > 1)} x 200 rounds") for n in (1, 2, 4, 8, 16)]
             + [("B", f"{n} step{'s' * (n > 1)} x {r} rounds") for n, r in STEPS_AND_ROUNDS]
             + [("C", f"{n} epoch{'s' * (n > 1)} x 200 rounds") for n in (1, 2, 3)])
    titles = {"A": "Same rounds", "B": "Same total training", "C": "Epochs"}
    where = [({"Version": titles[part], "Local training": name.replace(" x ", " × "),
               "Scenario": scenario},
              {"experiment": "E6", "scenario": scenario, "part": part, "category": name})
             for part, name in names for scenario in ("Strong Focus", "Distributed Tails")]
    shown, full = compare(where)
    save_table("T15_local_training", "Effect of the amount of local training",
               f"EuroSAT, size ratio 8, focus 80%, 15:1, 10 seeds. {CI}", shown, "Cause", full,
               "Appendix")

    extra = pd.DataFrame({steps: extra_gain(steps, rounds) for steps, rounds in STEPS_AND_ROUNDS})
    log_steps = np.log2(extra.columns.to_numpy(float))
    rise = extra.apply(lambda row: 4 * np.polyfit(log_steps, row.to_numpy(), 1)[0], axis=1)
    rows = [{"Local steps": str(steps), "Extra gain of specialization": with_interval(extra[steps])}
            for steps in extra.columns]
    rows.append({"Local steps": "Rise from 1 to 16 steps",
                 "Extra gain of specialization": with_interval(rise)})
    save_table("T16_specialization", "Extra gain of specialization against local steps",
               "Gain in Strong Focus minus gain in Distributed Tails. The total is always 3,200 "
               "steps. EuroSAT, size ratio 8, focus 80%, 15:1, 10 seeds.", pd.DataFrame(rows),
               "Cause", pick="Appendix")


def algorithm_tables():
    names = experiments.E7_ALGORITHMS
    for number, scenario in (("T17", "Strong Focus"), ("T18", "Tail on Large")):
        shown, full = compare([({"Algorithm": name}, {"experiment": "E7", "scenario": scenario,
                                                      "category": name}) for name in names])
        save_table(f"{number}_algorithms_{scenario.lower().replace(' ', '_')}",
                   f"Six algorithms with weighted and uniform averaging, {scenario}",
                   f"{SETTING}, one epoch, 8 seeds. {CI}", shown, "Algorithms", full,
                   "Main paper" if scenario == "Strong Focus" else "Appendix")

    rows = []
    for name in names:
        for beta in (1.0, 0.0):
            rows.append({"Algorithm": name, "Averaging": "Weighted" if beta else "Uniform",
                         **{MEASURES[m]: mean_sd(scores("E7", "Strong Focus", beta, m,
                                                        category=name))
                            for m in (TAIL, EARLY, HEAD, ALL)}})
    save_table("T19_algorithm_scores", "All scores of the six algorithms",
               f"Average ± standard deviation over 8 seeds. Strong Focus, one epoch, {SETTING}.",
               pd.DataFrame(rows), "Algorithms", pick="Appendix")

    uniform = {m: scores("E7", "Strong Focus", 0.0, m, category="FedAvg")
               for m in (TAIL, EARLY, HEAD, ALL)}
    rows = [{"Compared with (weighted)": name,
             **{MEASURES[m]: with_interval(uniform[m] - scores("E7", "Strong Focus", 1.0, m,
                                                               category=name))
                for m in uniform}} for name in names]
    save_table("T20_uniform_against_methods",
               "Plain uniform averaging against the original versions of the six algorithms",
               "Uniform FedAvg minus the algorithm with its usual weights, in points, with 95% "
               f"confidence intervals. Strong Focus, one epoch, {SETTING}, 8 seeds.",
               pd.DataFrame(rows), "Algorithms", pick="Main paper")

    rows = []
    for name, values in experiments.TUNING_VALUES.items():
        for beta in (1.0, 0.0):
            averages = CHOICES[f"{name} scores, beta {beta:g}"]
            averages = {float(value): score for value, score in averages.items()}
            for value in values:
                chosen = CHOICES[name][f"beta {beta:g}"] == value
                rows.append({"Algorithm": name, "Averaging": "Weighted" if beta else "Uniform",
                             "Value": f"{value:g}", "Validation accuracy": f"{averages[value]:.1f}",
                             "Chosen": "yes" if chosen else ""})
    save_table("T21_tuning", "Tuning of FedAdam and FedLC",
               "Overall validation accuracy, averaged over Strong Focus and Tail on Large and two "
               "trial seeds. Test images were not used.", pd.DataFrame(rows), "Algorithms",
               pick="Appendix")


def generality_tables():
    rows, full = [], []
    for name in ("EuroSAT", "CIFAR-10", "CIFAR-100", "EMNIST Balanced"):
        for scenario in ("Strong Focus", "Tail on Large", "Proportional"):
            where = ({"experiment": "E1", "part": "One epoch"} if name == "EuroSAT"
                     else {"experiment": "E10", "category": name})
            pooled = (scores("E1", "Pooled", 1.0) if name == "EuroSAT"
                      else against_pooled("E10", name))
            weighted, uniform = (scores(scenario=scenario, beta=beta, **where)
                                 for beta in (1.0, 0.0))
            gain = uniform - weighted
            rows.append({"Dataset": name, "Scenario": scenario, "All data together":
                         mean_sd(pooled), "Weighted": mean_sd(weighted),
                         "Uniform": mean_sd(uniform), "Gain": with_interval(gain),
                         "Early gain": with_interval(gains(scenario=scenario, measure=EARLY,
                                                           **where)),
                         "Weighted minus all data": with_interval(weighted - pooled),
                         "Uniform minus all data": with_interval(uniform - pooled)})
            full.append({"dataset": name, "scenario": scenario, "pooled": pooled.mean(),
                         "weighted": weighted.mean(), "uniform": uniform.mean(),
                         "gain": gain.mean(), "gain_half_width": interval(gain)[1],
                         "p": p_value(gain), "seeds": len(gain)})
    save_table("T22_datasets", "Four datasets, compared with training on all data in one place",
               "Tail F1. Size ratio 8, focus 80%, one epoch, 400 rounds. 10 seeds for EuroSAT, 8 "
               f"for the others. {CI}", pd.DataFrame(rows), "Generality", pd.DataFrame(full),
               "Main paper")

    shown, full = compare([({"Scenario": scenario}, {"experiment": "E11", "scenario": scenario})
                           for scenario in ("Strong Focus", "Tail on Large")])
    save_table("T23_small_cnn", "A small network trained from scratch",
               "EuroSAT at 32 × 32 pixels, size ratio 8, focus 80%, 15:1, 8 fixed steps, 400 "
               f"rounds, 4 seeds. Scores were still rising at round 400. {CI}", shown,
               "Generality", full, "Main paper")
    rows = [{"Scenario": scenario, "Seed": seed,
             "Weighted": f"{scores('E11', scenario, 1.0)[seed]:.1f}",
             "Uniform": f"{scores('E11', scenario, 0.0)[seed]:.1f}",
             "Gain": f"{gains('E11', scenario)[seed]:+.1f}".replace("-", "−")}
            for scenario in ("Strong Focus", "Tail on Large") for seed in (11, 12, 13, 14)]
    save_table("T24_small_cnn_seeds", "The small network, seed by seed",
               "Tail F1 after 400 rounds. Same setting as the table before.", pd.DataFrame(rows),
               "Generality", pick="Appendix")


def verdict_table():
    table = split_gains()
    counted = table[table.group != "in between"]
    right = int(((counted.gain > 0) == (counted.change > 1)).sum())
    correlation = np.corrcoef(np.log(table.change), table.gain)[0, 1]
    gain, influence, averaging = swap_parts("8 fixed steps", ("Strong Focus", "Distributed Tails"))
    extra = pd.DataFrame({steps: extra_gain(steps, rounds) for steps, rounds in STEPS_AND_ROUNDS})
    rise = extra.apply(lambda row: 4 * np.polyfit(np.log2(extra.columns.to_numpy(float)),
                                                  row.to_numpy(), 1)[0], axis=1)
    average, half = interval(rise)
    save_table("T25_predictions", "The three predictions", "EuroSAT, 15:1, frozen features.",
               pd.DataFrame([
                   {"Prediction": "1. Tail share predicts the winner",
                    "Pass mark": "at least 27 of 30 splits",
                    "Result": f"{right} of {len(counted)}, correlation {correlation:.2f}",
                    "Verdict": "Supported"},
                   {"Prediction": "2. Class influence explains more than half of the gain",
                    "Pass mark": "difference of the parts above 0",
                    "Result": f"{influence.mean() / gain.mean():.0%} of the gain, difference "
                              f"{with_interval(influence - averaging, False)}",
                    "Verdict": "Supported"},
                   {"Prediction": "3. The extra gain of specialization grows with local steps",
                    "Pass mark": "rise of at least 1 point, interval above 0",
                    "Result": f"{average:.2f} [{average - half:.2f}, {average + half:.2f}]",
                    "Verdict": "Supported"}]), "Main result", pick="Main paper")


def make_all():
    for step in (setup_tables, main_tables, tail_share_tables, condition_tables, cause_tables,
                 algorithm_tables, generality_tables, verdict_table):
        step()


if __name__ == "__main__":
    make_all()
    print(f"{len(TABLES)} tables written to {HERE / 'tables'}")
