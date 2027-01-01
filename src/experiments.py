"""The list of runs for every experiment and session.

A run is described completely by its settings. Its run ID is a short code made from
those settings, so identical runs get the same ID and are trained only once, even when
several experiments need them.
"""

import hashlib
import json
from dataclasses import dataclass

from src.splits import DATASETS, DEFAULT_SIZE_RATIO, seeds_of_split

EXPERIMENTS = {
    "E0": "Trial run",
    "E1": "Scenarios and beta",
    "E2": "Random splits",
    "E3": "Size ratio and focus",
    "E4": "Global imbalance",
    "E5": "Swap the influence",
    "E6": "Amount of local training",
    "E7 tuning": "Tuning for E7",
    "E7": "Algorithms",
    "E8": "Participation",
    "E9": "Number of clients",
    "E10": "Datasets",
    "E11 trial": "Learning rate for E11",
    "E11": "Model",
}
SESSIONS = {
    "A": ["E0", "E1", "E2", "E5", "E3"],
    "B": ["E6", "E11 trial", "E11"],
    "C": ["E7 tuning", "E7", "E4", "E8", "E9", "E10"],
}
# These use validation images only. No test score is ever calculated for them.
TRIAL_EXPERIMENTS = ("E0", "E7 tuning", "E11 trial")
# These must be finished before the experiment on the left can start.
NEEDS_FIRST = {"E7": "E7 tuning", "E11": "E11 trial"}

# Expected number of new runs per experiment, from section 10 of the methodology.
EXPECTED_NEW_RUNS = {
    "E0": 64, "E1": 410, "E2": 240, "E3": 176, "E4": 224, "E5": 240, "E6": 440, "E7 tuning": 96,
    "E7": 160, "E8": 128, "E9": 64, "E10": 168, "E11 trial": 6, "E11": 16,
}

TRIAL_SEEDS = (901, 902)
# Seeds 1 to 6 belong to the pilot, which helped to design this study. New seeds make sure
# that the final results do not simply repeat the numbers the design is based on.
TEN_SEEDS = tuple(range(11, 21))
EIGHT_SEEDS = tuple(range(11, 19))
FOUR_SEEDS = tuple(range(11, 15))

BOTH_BETAS = (1.0, 0.0)
ONE_EPOCH = {"local_kind": "epochs", "local_amount": 1}
EIGHT_STEPS = {"local_kind": "steps", "local_amount": 8}
LOCAL_KINDS = {"8 fixed steps": EIGHT_STEPS, "One epoch": ONE_EPOCH}
POOLED_BATCH_SIZE = 832
DEFAULT_ROUNDS = 400

# Used to list runs before the real choices are known. A quick test of session B or C also
# uses the learning rate from here when the results of session A are missing.
PLACEHOLDER_CHOICES = {
    "learning_rate": 0.3, "rounds": DEFAULT_ROUNDS,
    "FedAdam": {"beta 1": 0.03, "beta 0": 0.03},
    "FedLC": {"beta 1": 2.0, "beta 0": 2.0},
    "e11_learning_rate": 0.03,
}


@dataclass
class Run:
    """One planned run. The labels say where it belongs in the tables and figures."""

    experiment: str
    settings: dict
    run_id: str
    part: str = ""          # a separate panel, such as "One epoch"
    category: str = ""      # what is compared, such as the algorithm


# ---------------------------------------------------------------------------
# Settings and run IDs
# ---------------------------------------------------------------------------

WHOLE_NUMBERS = ("seed", "n_large", "n_small", "images_per_head", "images_per_tail",
                 "local_amount", "clients_per_round", "batch_size", "rounds")
DECIMAL_NUMBERS = ("focus", "size_ratio", "algorithm_setting", "beta", "weight_decay",
                   "learning_rate")
SETTING_NAMES = ("dataset", "model", "scenario", "seed", "focus", "size_ratio", "n_large",
                 "n_small", "images_per_head", "images_per_tail", "algorithm",
                 "algorithm_setting", "class_influence", "beta", "local_kind", "local_amount",
                 "clients_per_round", "picking", "batch_size", "weight_decay", "rounds",
                 "learning_rate", "scored_on")


def make_settings(choices, scenario, seed, beta, **changes):
    """The default setup of section 4, with only the given changes."""
    info = DATASETS[changes.get("dataset", "EuroSAT")]
    settings = {
        "dataset": "EuroSAT", "model": "ResNet-18 features", "scenario": scenario, "seed": seed,
        "focus": 0.8, "size_ratio": DEFAULT_SIZE_RATIO, "n_large": 8, "n_small": 5,
        "images_per_head": info["images_per_head"], "images_per_tail": info["images_per_tail"],
        "algorithm": "FedAvg", "algorithm_setting": None, "class_influence": "own",
        "beta": beta, "local_kind": "epochs", "local_amount": 1,
        "clients_per_round": None, "picking": "all", "batch_size": 64, "weight_decay": 0.0001,
        "rounds": choices["rounds"], "learning_rate": choices["learning_rate"],
        "scored_on": "test",
    }
    settings.update(changes)
    if scenario not in ("Strong Focus", "Distributed Tails"):
        settings["focus"] = None          # the other scenarios do not use it
    if scenario == "Pooled":              # one client holds everything
        settings.update(n_large=1, n_small=0, size_ratio=None, beta=1.0, local_kind="epochs",
                        local_amount=1, batch_size=POOLED_BATCH_SIZE)
    if settings["clients_per_round"] is None:
        settings["clients_per_round"] = settings["n_large"] + settings["n_small"]
    # Writing 1 or 1.0 must not make a difference for the run ID.
    for names, kind in ((WHOLE_NUMBERS, int), (DECIMAL_NUMBERS, float)):
        for name in names:
            if settings[name] is not None:
                settings[name] = kind(settings[name])
    return settings


def make_run_id(settings):
    text = json.dumps(settings, sort_keys=True)
    # The letter in front stops spreadsheets from reading the code as a number.
    return "r" + hashlib.sha256(text.encode()).hexdigest()[:12]


def new_run(experiment, settings, part="", category=""):
    return Run(experiment, settings, make_run_id(settings), part, category)


# ---------------------------------------------------------------------------
# One function per experiment
#
# The seed is the outermost loop, so that the first seeds are finished before the last seeds
# start. Only E11 finishes one scenario first.
# ---------------------------------------------------------------------------

E0_RATES = (0.03, 0.1, 0.3, 1.0)


def runs_e0(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for scenario in ("Strong Focus", "Proportional"):
            for part, local in LOCAL_KINDS.items():
                for learning_rate in E0_RATES:
                    for beta in BOTH_BETAS:
                        # E0 makes the choice itself, so it cannot use it yet.
                        settings = make_settings(PLACEHOLDER_CHOICES, scenario, seed, beta,
                                                 **local, learning_rate=learning_rate,
                                                 scored_on="validation")
                        runs.append(new_run("E0", settings, part, f"rate {learning_rate}"))
    return runs


def runs_e1(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for part, local in LOCAL_KINDS.items():
            for scenario in ("Proportional", "Strong Focus", "Distributed Tails",
                             "Tail on Large"):
                for beta in (1.0, 0.0, 0.5, -0.5, -1.0):
                    settings = make_settings(choices, scenario, seed, beta, **local)
                    runs.append(new_run("E1", settings, part))
        runs.append(new_run("E1", make_settings(choices, "Pooled", seed, 1.0)))
    return runs


def runs_e2(choices, seeds, random_splits):
    # Every split has its own seeds. They stand for the split number and the repeat.
    n_repeats = len(seeds_of_split(0))
    return [new_run("E2", make_settings(choices, "Random", seeds_of_split(row["split"])[repeat],
                                        beta, **EIGHT_STEPS),
                    category=f"split {int(row['split'])}")
            for repeat in range(n_repeats) for row in random_splits for beta in BOTH_BETAS]


# A size ratio of 1 is left out: with equal clients, both averaging methods are the same.
E3_RATIOS = (2, 4, 8)
E3_FOCUSES = (0.3, 0.6, 0.8, 1.0)


def runs_e3(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for size_ratio in E3_RATIOS:
            for focus in E3_FOCUSES:
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, "Strong Focus", seed, beta,
                                             size_ratio=size_ratio, focus=focus)
                    runs.append(new_run("E3", settings,
                                        category=f"ratio {size_ratio}, focus {focus:.0%}"))
    return runs


# Images per head class and per tail class. The total is always 7,650.
E4_LEVELS = {"10:1": (1391, 139), "20:1": (1457, 73), "50:1": (1500, 30), "100:1": (1515, 15)}


def runs_e4(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for level, (per_head, per_tail) in E4_LEVELS.items():
            images = {"images_per_head": per_head, "images_per_tail": per_tail}
            for scenario in ("Proportional", "Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, **images)
                    runs.append(new_run("E4", settings, category=level))
            pooled = make_settings(choices, "Pooled", seed, 1.0, **images)
            runs.append(new_run("E4", pooled, category=level))
    return runs


# Averaging method and class influence of each version.
E5_VERSIONS = {"A": (1.0, "own"), "B": (0.0, "own"), "C": (1.0, "uniform"), "D": (0.0, "weighted")}
# Version C multiplies the loss of tail images by about 4.4, which works like a 4.4 times higher
# learning rate. At E0's choice of 0.3 the training broke down. So all four versions use 0.1.
E5_LEARNING_RATE = 0.1


def runs_e5(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for part, local in LOCAL_KINDS.items():
            for scenario in ("Strong Focus", "Distributed Tails", "Tail on Large"):
                for version, (beta, class_influence) in E5_VERSIONS.items():
                    settings = make_settings(choices, scenario, seed, beta, **local,
                                             class_influence=class_influence,
                                             learning_rate=E5_LEARNING_RATE)
                    runs.append(new_run("E5", settings, part, version))
    return runs


# Part, kind of local training, amount, rounds. Part B always adds up to 3,200 steps.
E6_SETTINGS = (
    [("A", "steps", steps, 200) for steps in (1, 2, 4, 8, 16)]
    + [("B", "steps", steps, rounds) for steps, rounds in
       ((1, 3200), (2, 1600), (4, 800), (8, 400), (16, 200))]
    + [("C", "epochs", epochs, 200) for epochs in (1, 2, 3)]
)


def runs_e6(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for part, local_kind, amount, rounds in E6_SETTINGS:
            for scenario in ("Strong Focus", "Distributed Tails"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, local_kind=local_kind,
                                             local_amount=amount, rounds=rounds)
                    unit = local_kind if amount > 1 else local_kind[:-1]
                    runs.append(new_run("E6", settings, part,
                                        f"{amount} {unit} x {rounds} rounds"))
    return runs


TUNING_VALUES = {"FedAdam": (0.001, 0.003, 0.01, 0.03, 0.1, 0.3),
                 "FedLC": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)}
E7_ALGORITHMS = ("FedAvg", "FedDisco", "FedNova", "FedAdam", "FedLC", "Class-balanced loss")


def beta_name(beta):
    return f"beta {beta:g}"


def runs_e7_tuning(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for algorithm, values in TUNING_VALUES.items():
            for value in values:
                for scenario in ("Strong Focus", "Tail on Large"):
                    for beta in BOTH_BETAS:
                        settings = make_settings(choices, scenario, seed, beta,
                                                 algorithm=algorithm, algorithm_setting=value,
                                                 scored_on="validation")
                        runs.append(new_run("E7 tuning", settings, algorithm, f"value {value}"))
    return runs


def runs_e7(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for algorithm in E7_ALGORITHMS:
            for scenario in ("Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    value = None
                    if algorithm in TUNING_VALUES:
                        value = choices[algorithm][beta_name(beta)]
                    settings = make_settings(choices, scenario, seed, beta, algorithm=algorithm,
                                             algorithm_setting=value)
                    runs.append(new_run("E7", settings, category=algorithm))
    return runs


E8_PARTICIPATION = {
    "All 13 clients": (13, "all"),
    "6 per round": (6, "equal"),
    "3 per round": (3, "equal"),
    "3, small rarely": (3, "small rarely"),
    "3, small often": (3, "small often"),
}


def runs_e8(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for name, (n_picked, picking) in E8_PARTICIPATION.items():
            for scenario in ("Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta,
                                             clients_per_round=n_picked, picking=picking)
                    runs.append(new_run("E8", settings, category=name))
    return runs


def runs_e9(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for n_large, n_small in ((8, 5), (32, 20), (5, 8)):
            for scenario in ("Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, n_large=n_large,
                                             n_small=n_small, **EIGHT_STEPS)
                    runs.append(new_run("E9", settings,
                                        category=f"{n_large} large, {n_small} small"))
    return runs


def runs_e10(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for dataset in ("CIFAR-10", "CIFAR-100", "EMNIST Balanced"):
            for scenario in ("Proportional", "Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, dataset=dataset)
                    runs.append(new_run("E10", settings, category=dataset))
            pooled = make_settings(choices, "Pooled", seed, 1.0, dataset=dataset)
            runs.append(new_run("E10", pooled, category=dataset))
    return runs


# All clients train for the same 8 steps. This is where uniform averaging gives the tail
# classes the largest extra influence.
E11_SETTING = {"model": "Small CNN", **EIGHT_STEPS}
E11_TRIAL_ROUNDS = 150


def runs_e11_trial(choices, seeds, random_splits):
    return [new_run("E11 trial",
                    make_settings(choices, "Strong Focus", seed, beta, **E11_SETTING,
                                  learning_rate=learning_rate, rounds=E11_TRIAL_ROUNDS,
                                  scored_on="validation"),
                    category=f"rate {learning_rate}")
            for seed in seeds for learning_rate in (0.01, 0.03, 0.1) for beta in BOTH_BETAS]


def runs_e11(choices, seeds, random_splits):
    # Here the scenario is the outermost loop. These runs are slow, so the main comparison
    # should be complete for all seeds even if the time limit ends the session early.
    return [new_run("E11",
                    make_settings(choices, scenario, seed, beta, **E11_SETTING,
                                  learning_rate=choices["e11_learning_rate"]),
                    category="Small CNN")
            for scenario in ("Strong Focus", "Tail on Large") for seed in seeds
            for beta in BOTH_BETAS]


BUILDERS = {
    "E0": runs_e0, "E1": runs_e1, "E2": runs_e2, "E3": runs_e3, "E4": runs_e4, "E5": runs_e5,
    "E6": runs_e6, "E7 tuning": runs_e7_tuning, "E7": runs_e7, "E8": runs_e8, "E9": runs_e9,
    "E10": runs_e10, "E11 trial": runs_e11_trial, "E11": runs_e11,
}


# ---------------------------------------------------------------------------
# Putting the lists together
# ---------------------------------------------------------------------------

def seeds_for(experiment, user_seeds=None, quick=False):
    """The seeds of an experiment. A quick test uses only the first one."""
    if experiment == "E11 trial":
        seeds = TRIAL_SEEDS[:1]
    elif experiment in TRIAL_EXPERIMENTS:
        seeds = TRIAL_SEEDS
    elif user_seeds:
        seeds = tuple(user_seeds)
    else:
        seeds = {"E1": TEN_SEEDS, "E5": TEN_SEEDS, "E6": TEN_SEEDS,
                 "E11": FOUR_SEEDS}.get(experiment, EIGHT_SEEDS)
    return seeds[:1] if quick else seeds


def two_quick_splits(random_splits):
    """One split where uniform raises the tail share and one where it lowers it."""
    return [next(row for row in random_splits if row["group"] == group)
            for group in ("raises", "lowers")]


def runs_for(experiment, choices, random_splits, user_seeds=None, quick=False):
    """All runs an experiment needs, including those that another experiment shares."""
    if quick:
        random_splits = two_quick_splits(random_splits)
    seeds = seeds_for(experiment, user_seeds, quick)
    runs = BUILDERS[experiment](choices, seeds, random_splits)
    if quick and experiment == "E2":
        runs = runs[:4]                    # both splits and both betas, without the repeats
    return runs


def missing_choice(experiment, choices):
    """Return what still has to be chosen before the experiment can start, or None."""
    needed = {"E0": [], "E7": ["learning_rate", "FedAdam", "FedLC"],
              "E11": ["learning_rate", "e11_learning_rate"]}
    for name in needed.get(experiment, ["learning_rate"]):
        if choices.get(name) is None:
            return name
    return None


def with_placeholders(choices):
    """Fill choices that are not known yet, only for listing runs."""
    known = {name: value for name, value in choices.items() if value is not None}
    return {**PLACEHOLDER_CHOICES, **known}


def without_repeats(runs, finished=()):
    """Leave out runs that are finished or that appear earlier in the list."""
    seen, new = set(finished), []
    for run in runs:
        if run.run_id not in seen:
            seen.add(run.run_id)
            new.append(run)
    return new


def count_new_runs(choices, random_splits):
    """New runs per experiment after leaving out runs of earlier experiments."""
    seen, counts = set(), {}
    for experiment in EXPERIMENTS:
        new = without_repeats(runs_for(experiment, choices, random_splits), seen)
        seen.update(run.run_id for run in new)
        counts[experiment] = len(new)
    return counts


# ---------------------------------------------------------------------------
# Groups of runs that train side by side
# ---------------------------------------------------------------------------

# More client models at the same time save time, but they need more memory. The limit equals 12
# runs with 13 clients and leaves most of the memory of a T4 free.
MAX_MODELS_TOGETHER = 160


def models_of(settings):
    """Number of client models of a run. A larger batch counts as several models."""
    return settings["clients_per_round"] * settings["batch_size"] // 64


def group_key(settings):
    """Only runs with the same key can train side by side."""
    return tuple(settings[name] for name in (
        "dataset", "model", "rounds", "local_kind", "local_amount", "batch_size",
        "weight_decay"))


def next_group(runs):
    """The first run of the list, plus later runs that can train side by side with it."""
    first = runs[0]
    if first.settings["model"] == "Small CNN":
        return [first]
    group, n_models = [], 0
    for run in runs:
        if group_key(run.settings) == group_key(first.settings):
            more = models_of(run.settings)
            if group and n_models + more > MAX_MODELS_TOGETHER:
                break
            group.append(run)
            n_models += more
    return group


def make_groups(runs):
    """Divide a list of runs into groups. Every run is in exactly one group."""
    waiting, groups = list(runs), []
    while waiting:
        group = next_group(waiting)
        chosen = {run.run_id for run in group}
        waiting = [run for run in waiting if run.run_id not in chosen]
        groups.append(group)
    return groups


def largest_steps(settings):
    """Steps per round of the largest client, which decides how long a round takes."""
    if settings["local_kind"] == "steps":
        return settings["local_amount"]
    info = DATASETS[settings["dataset"]]
    n_images = (info["tail_classes"] * settings["images_per_tail"]
                + (info["classes"] - info["tail_classes"]) * settings["images_per_head"])
    ratio = settings["size_ratio"] or 1
    largest = n_images * ratio / (settings["n_large"] * ratio + settings["n_small"])
    return settings["local_amount"] * (largest // settings["batch_size"] + 1)


def rough_seconds(group):
    """Rough time of a group on a T4 GPU, used until similar groups have finished."""
    settings = group[0].settings
    steps = max(largest_steps(run.settings) for run in group)
    if settings["model"] == "Small CNN":
        # Clients train one after another.
        return settings["rounds"] * steps * settings["clients_per_round"] * 0.006
    n_models = sum(models_of(run.settings) for run in group)
    seconds_per_step = 0.002 + 0.00005 * n_models
    return settings["rounds"] * (0.006 + 0.0005 * len(group) + steps * seconds_per_step)


def speed_key(group):
    """Groups with the same key need about the same time."""
    return (group_key(group[0].settings), max(largest_steps(run.settings) for run in group),
            sum(models_of(run.settings) for run in group))
