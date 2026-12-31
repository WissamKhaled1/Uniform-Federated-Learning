"""The list of runs for every experiment and session.

A run is described completely by its settings. Its run ID is a short code made from
those settings, so identical runs get the same ID and are trained only once, even when
several experiments need them.
"""

import hashlib
import json
from dataclasses import dataclass

from src.splits import DATASETS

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
    "A": ["E0", "E1", "E2", "E5"],
    "B": ["E6", "E10", "E11 trial", "E11"],
    "C": ["E3", "E4", "E7 tuning", "E7", "E8", "E9"],
}
# These use validation images only. No test score is ever calculated for them.
TRIAL_EXPERIMENTS = ("E0", "E7 tuning", "E11 trial")
# These must be finished before the experiment on the left can start.
NEEDS_FIRST = {"E7": "E7 tuning", "E11": "E11 trial"}

# Expected number of new runs per experiment, from section 10 of the methodology.
EXPECTED_NEW_RUNS = {
    "E0": 48, "E1": 246, "E2": 80, "E3": 88, "E4": 112, "E5": 72, "E6": 160, "E7 tuning": 48,
    "E7": 64, "E8": 64, "E9": 32, "E10": 84, "E11 trial": 6, "E11": 16,
}
EXPECTED_NEW_RUNS_E6_AT_400 = 192

TRIAL_SEEDS = (901, 902)
SIX_SEEDS = (1, 2, 3, 4, 5, 6)
FOUR_SEEDS = (1, 2, 3, 4)

BOTH_BETAS = (1.0, 0.0)
ONE_EPOCH = {"local_kind": "epochs", "local_amount": 1}
EIGHT_STEPS = {"local_kind": "steps", "local_amount": 8}
LOCAL_KINDS = {"8 fixed steps": EIGHT_STEPS, "One epoch": ONE_EPOCH}
POOLED_BATCH_SIZE = 832

# Used to list runs before the real choices are known. A quick test of session B or C also
# uses the learning rate and rounds from here when the results of session A are missing.
PLACEHOLDER_CHOICES = {
    "learning_rate": 0.04, "rounds": 200,
    "FedAdam": {"beta 1": 0.01, "beta 0": 0.01},
    "FedLC": {"beta 1": 1.0, "beta 0": 1.0},
    "cnn_learning_rate": 0.03,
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
        "focus": 0.8, "size_ratio": 4, "n_large": 8, "n_small": 5,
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
# The seed is always the outermost loop, so that one seed is finished for all
# settings before the next seed starts.
# ---------------------------------------------------------------------------

def runs_e0(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for scenario in ("Strong Focus", "Proportional"):
            for part, local in LOCAL_KINDS.items():
                for learning_rate in (0.01, 0.04, 0.1):
                    for beta in BOTH_BETAS:
                        # E0 makes the choices itself, so it cannot use them yet.
                        settings = make_settings(PLACEHOLDER_CHOICES, scenario, seed, beta,
                                                 **local, learning_rate=learning_rate, rounds=400,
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
    # The split number takes the place of the seed.
    return [new_run("E2", make_settings(choices, "Random", row["split"], beta, **EIGHT_STEPS),
                    category=f"split {int(row['split'])}")
            for row in random_splits for beta in BOTH_BETAS]


def runs_e3(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for size_ratio in (1, 2, 4, 8):
            for focus in (0.3, 0.6, 0.8):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, "Strong Focus", seed, beta,
                                             size_ratio=size_ratio, focus=focus)
                    runs.append(new_run("E3", settings,
                                        category=f"ratio {size_ratio}, focus {focus:.0%}"))
    return runs


E4_LEVELS = {"3:1": (1148, 382), "10:1": (1391, 139), "20:1": (1457, 73), "50:1": (1500, 30)}


def runs_e4(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for level, (per_head, per_tail) in E4_LEVELS.items():
            images = {"images_per_head": per_head, "images_per_tail": per_tail}
            for scenario in ("Proportional", "Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, focus=0.45, **images)
                    runs.append(new_run("E4", settings, category=level))
            pooled = make_settings(choices, "Pooled", seed, 1.0, **images)
            runs.append(new_run("E4", pooled, category=level))
    return runs


# Averaging method and class influence of each version.
E5_VERSIONS = {"A": (1.0, "own"), "B": (0.0, "own"), "C": (1.0, "uniform"), "D": (0.0, "weighted")}


def runs_e5(choices, seeds, random_splits):
    runs = []
    for seed in seeds:
        for part, local in LOCAL_KINDS.items():
            for scenario in ("Strong Focus", "Distributed Tails", "Tail on Large"):
                for version, (beta, class_influence) in E5_VERSIONS.items():
                    settings = make_settings(choices, scenario, seed, beta, **local,
                                             class_influence=class_influence)
                    runs.append(new_run("E5", settings, part, version))
    return runs


# Part, kind of local training, amount, rounds. These rounds never change with E0.
E6_SETTINGS = (
    [("A", "steps", steps, 200) for steps in (1, 2, 4, 8, 16)]
    + [("B", "steps", steps, rounds) for steps, rounds in
       ((1, 1600), (2, 800), (4, 400), (8, 200), (16, 100))]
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


TUNING_VALUES = {"FedAdam": (0.003, 0.01, 0.03), "FedLC": (0.5, 1.0, 2.0)}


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
        for algorithm in ("FedAvg", "FedNova", "FedAdam", "FedLC", "Class-balanced loss"):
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
            changes = {"dataset": dataset}
            if dataset == "CIFAR-100":
                changes["rounds"] = 400        # it learns tail classes slowly
            for scenario in ("Proportional", "Strong Focus", "Tail on Large"):
                for beta in BOTH_BETAS:
                    settings = make_settings(choices, scenario, seed, beta, **changes)
                    runs.append(new_run("E10", settings, category=dataset))
            pooled = make_settings(choices, "Pooled", seed, 1.0, **changes)
            runs.append(new_run("E10", pooled, category=dataset))
    return runs


def runs_e11_trial(choices, seeds, random_splits):
    return [new_run("E11 trial",
                    make_settings(choices, "Strong Focus", seed, beta, model="Small CNN",
                                  learning_rate=learning_rate, rounds=50,
                                  scored_on="validation"),
                    category=f"rate {learning_rate}")
            for seed in seeds for learning_rate in (0.01, 0.03, 0.1) for beta in BOTH_BETAS]


def runs_e11(choices, seeds, random_splits):
    return [new_run("E11",
                    make_settings(choices, scenario, seed, beta, model="Small CNN",
                                  learning_rate=choices["cnn_learning_rate"]),
                    category="Small CNN")
            for seed in seeds for scenario in ("Strong Focus", "Tail on Large")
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
        seeds = SIX_SEEDS if experiment in ("E1", "E5") else FOUR_SEEDS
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
    return BUILDERS[experiment](choices, seeds, random_splits)


def missing_choice(experiment, choices):
    """Return what still has to be chosen before the experiment can start, or None."""
    needed = {"E0": [], "E7": ["learning_rate", "rounds", "FedAdam", "FedLC"],
              "E11": ["learning_rate", "rounds", "cnn_learning_rate"]}
    for name in needed.get(experiment, ["learning_rate", "rounds"]):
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


def rough_seconds(settings):
    """Rough time of a run on a T4 GPU, used until similar runs have finished."""
    n_images = (DATASETS[settings["dataset"]]["tail_classes"] * settings["images_per_tail"]
                + (DATASETS[settings["dataset"]]["classes"]
                   - DATASETS[settings["dataset"]]["tail_classes"]) * settings["images_per_head"])
    if settings["local_kind"] == "steps":
        steps = settings["local_amount"]
    else:
        # The largest client decides how long a round takes, as all clients train together.
        ratio = settings["size_ratio"] or 1
        largest = n_images * ratio / (settings["n_large"] * ratio + settings["n_small"])
        steps = settings["local_amount"] * (largest // settings["batch_size"] + 1)
    if settings["model"] == "Small CNN":
        steps = n_images / settings["batch_size"]      # clients train one after another
    return settings["rounds"] * (0.005 + 0.004 * steps)


def similar_runs_key(settings):
    """Runs with the same key need about the same time per round."""
    return tuple(settings[name] for name in (
        "dataset", "model", "n_large", "n_small", "size_ratio", "local_kind", "local_amount",
        "clients_per_round", "batch_size"))
