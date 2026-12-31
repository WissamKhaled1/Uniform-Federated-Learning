"""What the five notebook cells call: settings, data, training, results and download.

  cell 1  state = start(...)       checks the settings and lists the planned runs
  cell 2  prepare_data(state)      downloads, features, pictures and the safety checks
  cell 3  train(state)             the run loop with its live display
  cell 4  show_results(state)      tables, figures and the predictions
  cell 5  download(state)          the zip file
"""

import base64
import csv
import json
import os
import shutil
import subprocess
import time
import traceback
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from IPython.display import HTML, Javascript, display

from src import checks, data, experiments, figures, influence, scoring, splits, training
from src.splits import PlainStop

RESULT_COLUMNS = (
    ["tail_share_percent", "tail_share_note"]
    + [f"test_{name}" for name in scoring.SCORES] + [f"val_{name}" for name in scoring.SCORES]
    + ["not_flat", "diverged", "rounds_trained", "seconds", "commit_id", "quick_test",
       "finished_at"]
)
RUN_COLUMNS = ["run_id", "experiment", *experiments.SETTING_NAMES, *RESULT_COLUMNS]
CURVE_COLUMNS = ["run_id", "round", *scoring.SCORES]
ERROR_COLUMNS = ["time", "run_id", "experiment", "error", "settings", "details"]
SPLIT_COLUMNS = ["split", "group", "change", "tail_share_weighted_percent",
                 "tail_share_uniform_percent", "tail_classes"]
MAX_FAILURES_IN_A_ROW = 3


@dataclass
class State:
    """Everything the notebook cells pass on to each other."""

    mode: str                       # "A", "B", "C", "combine" or "custom"
    experiments: list
    seeds: list
    rounds: int                     # None, or a number that replaces E0's choice
    learning_rate: float            # None, or a number that replaces E0's choice
    quick: bool
    auto_download: bool
    start_time: float
    time_limit: float               # in seconds
    repo: Path
    folder: Path                    # where this session saves its files
    data_folder: Path
    device: str
    commit_id: str
    results: dict = field(default_factory=dict)      # run ID -> row of runs.csv
    curves: dict = field(default_factory=dict)       # run ID -> {round: scores}
    matrices: dict = field(default_factory=dict)     # run ID -> test confusion matrices
    chosen: dict = field(default_factory=dict)       # choices made by E0 and the tuning runs
    random_splits: list = field(default_factory=list)
    datasets: dict = field(default_factory=dict)
    splits: dict = field(default_factory=dict)
    speeds: dict = field(default_factory=dict)       # kind of run -> seconds per round


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def time_text(seconds):
    minutes = int(max(seconds, 0) // 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"


def time_used(state):
    return time.time() - state.start_time


def in_colab():
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def read_table(path):
    """Read a CSV file as a list of rows. Empty places become None."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    table = pd.read_csv(path, dtype={"run_id": str})
    return table.astype(object).where(table.notna(), None).to_dict("records")


def append_rows(path, rows, columns):
    """Add rows to a CSV file, with a header if the file is new."""
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Cell 1: settings
# ---------------------------------------------------------------------------

def check_settings(session, chosen_experiments, seeds, rounds, learning_rate, time_limit_hours):
    """Check the settings of the first cell. Returns the mode and the list of experiments."""
    names = {"a": "A", "b": "B", "c": "C", "combine": "combine", "custom": "custom"}
    mode = names.get(str(session).strip().lower())
    if mode is None:
        raise PlainStop(f'SESSION is "{session}", but it must be "A", "B", "C", "combine" or '
                        '"custom". Change it in the first cell and run everything again.')
    if rounds is not None and (int(rounds) != rounds or rounds < 1):
        raise PlainStop("ROUNDS must be None or a whole number such as 200.")
    if learning_rate is not None and learning_rate <= 0:
        raise PlainStop("LEARNING_RATE must be None or a number above 0, such as 0.04.")
    if seeds is not None and (not isinstance(seeds, (list, tuple)) or not seeds
                              or any(int(seed) != seed or seed < 1 for seed in seeds)):
        raise PlainStop("SEEDS must be None or a list of whole numbers, such as [1, 2].")
    if time_limit_hours <= 0:
        raise PlainStop("TIME_LIMIT_HOURS must be above 0, for example 3.0.")

    if mode == "combine":
        return mode, list(experiments.EXPERIMENTS)
    if mode != "custom":
        return mode, experiments.SESSIONS[mode]
    unknown = [name for name in chosen_experiments if name not in experiments.EXPERIMENTS]
    if unknown or not chosen_experiments:
        raise PlainStop('With SESSION = "custom", EXPERIMENTS must be a list with names from: '
                        + ", ".join(experiments.EXPERIMENTS) + '. For example ["E1", "E5"].')
    # Tuning runs come along automatically; finished ones are skipped anyway.
    wanted = set(chosen_experiments) | {experiments.NEEDS_FIRST[name]
                                        for name in chosen_experiments
                                        if name in experiments.NEEDS_FIRST}
    return mode, [name for name in experiments.EXPERIMENTS if name in wanted]


def choose_device(mode, quick):
    if mode == "combine":
        return "cpu"
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"GPU found: {name}")
        if "T4" not in name:
            print("This is not a T4. The runs will work, but the time estimates may be wrong.")
        return "cuda"
    if not quick:
        raise PlainStop("No GPU found. In the Colab menu choose Runtime > Change runtime type > "
                        "T4 GPU > Save. Then choose Runtime > Run all.")
    print("No GPU found. That is fine for a quick test.")
    return "cpu"


def prepare_folder(repo, output_folder, folder_name, quick):
    """Make this session's output folder, starting from earlier results if there are any."""
    folder = output_folder / folder_name
    if quick or folder_name == "combined_results":
        shutil.rmtree(folder, ignore_errors=True)         # always start fresh
    earlier = repo / "results" / folder_name
    if not folder.exists() and not quick and earlier.is_dir():
        shutil.copytree(earlier, folder)
        print(f"Continuing from the earlier results in results/{folder_name}.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_finished_runs(state):
    """Read all finished runs: from the repo and from this session's own folder."""
    folders = sorted((state.repo / "results").glob("session_*")) + [state.folder]
    for folder in folders:
        for row in read_table(folder / "runs.csv"):
            if str(row.get("quick_test")) != "True":
                state.results[row["run_id"]] = row
        for row in read_table(folder / "curves.csv"):
            checks_of_run = state.curves.setdefault(row["run_id"], {})
            checks_of_run[int(row["round"])] = {**row, "round": int(row["round"])}
        # Other sessions' matrices are only needed to put everything together.
        path = folder / "confusion.npz"
        if path.exists() and (state.mode == "combine" or folder == state.folder):
            with np.load(path) as stored:
                state.matrices.update({name: stored[name] for name in stored.files})


def load_choices(state):
    """Collect the choices made by E0 and by the tuning runs."""
    folders = sorted((state.repo / "results").glob("session_*")) + [state.folder]
    for folder in folders:
        state.chosen.update(read_json(folder / "chosen_tuning.json"))
    makes_own_choice = "E0" in state.experiments and state.mode != "combine"
    source = state.folder if makes_own_choice else state.repo / "results" / "session_A"
    settings = read_json(source / "chosen_settings.json")
    state.chosen.update({name: settings[name] for name in ("learning_rate", "rounds")
                         if name in settings})
    if state.quick and not makes_own_choice:
        for name in ("learning_rate", "rounds"):
            state.chosen.setdefault(name, experiments.PLACEHOLDER_CHOICES[name])

    both_replaced = state.rounds is not None and state.learning_rate is not None
    may_continue = (state.quick or makes_own_choice
                    or (state.mode in ("custom", "combine") and both_replaced))
    if not settings and not may_continue:
        raise PlainStop("The file results/session_A/chosen_settings.json is not in the GitHub "
                        "repo. Run session A first, unzip its results, upload the folder "
                        "session_A into results/ on GitHub, and then run this notebook again.")


def choices(state):
    """The choices to use now: E0's values, unless the first cell replaces them."""
    current = dict(state.chosen)
    if state.rounds is not None:
        current["rounds"] = int(state.rounds)
    if state.learning_rate is not None:
        current["learning_rate"] = float(state.learning_rate)
    return current


def load_random_splits(state):
    """Use the saved list of 40 random splits, or choose and save it before any training."""
    for folder in (state.folder, state.repo / "results" / "session_A"):
        saved = read_table(folder / "random_splits.csv")
        if saved:
            state.random_splits = saved
            break
    else:
        state.random_splits = splits.choose_random_splits()
    own_file = state.folder / "random_splits.csv"
    if ("E2" in state.experiments or state.mode == "combine") and not own_file.exists():
        append_rows(own_file, state.random_splits, SPLIT_COLUMNS)


def planned_runs(state, experiment, current_choices):
    return experiments.runs_for(experiment, current_choices, state.random_splits, state.seeds,
                                state.quick)


def all_new_runs(state, names=None):
    """Unfinished runs per experiment, with placeholders for choices that are not known yet."""
    current = experiments.with_placeholders(choices(state))
    seen, new_runs = set(state.results), {}
    for experiment in names or state.experiments:
        new = experiments.without_repeats(planned_runs(state, experiment, current), seen)
        seen.update(run.run_id for run in new)
        new_runs[experiment] = new
    return new_runs


def show_plan(state):
    """List the runs of this session with a rough time estimate."""
    rows = []
    for experiment, new in all_new_runs(state).items():
        current = experiments.with_placeholders(choices(state))
        needed = experiments.without_repeats(planned_runs(state, experiment, current))
        seconds = sum(experiments.rough_seconds(run.settings) for run in new)
        rows.append({"Experiment": experiment, "What it tests": experiments.EXPERIMENTS[experiment],
                     "Runs needed": len(needed), "Still to do": len(new),
                     "Estimated time": "seconds each" if state.quick else time_text(seconds),
                     "seconds": seconds})
    table = pd.DataFrame(rows)
    display(HTML(table.drop(columns="seconds").to_html(index=False)))
    total = table["Still to do"].sum()
    if state.quick:
        print(f"In total {total} very short runs. The numbers of a quick test mean nothing.")
        return
    print(f"In total {total} runs, roughly {time_text(table['seconds'].sum())} on a T4 GPU, "
          "plus some minutes for the data.")
    if choices(state).get("rounds") is None:
        print("This estimate assumes 200 rounds. E0 may choose 400, which takes about twice as "
              "long for the experiments after it.")
    print(f"Training stops by itself after {time_text(state.time_limit)}, and nothing is lost.")


def start(repo_folder, start_time, session, chosen_experiments, seeds, rounds, learning_rate,
          time_limit_hours, quick_test, auto_download):
    """Cell 1: check everything that could go wrong early, and list the planned runs."""
    mode, names = check_settings(session, chosen_experiments, seeds, rounds, learning_rate,
                                 time_limit_hours)
    quick = bool(quick_test) and mode != "combine"
    if quick_test and not quick:
        print("QUICK_TEST has no effect here, because combining does not train anything.")

    repo = Path(repo_folder)
    commit_id = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                               capture_output=True, text=True).stdout.strip()
    print(f"Code version: {commit_id or 'unknown'}")
    device = choose_device(mode, quick)
    folder_name = {"combine": "combined_results"}.get(mode, f"session_{mode}")
    output_folder = repo.parent / "output"
    state = State(
        mode=mode, experiments=names, seeds=[int(seed) for seed in seeds] if seeds else None,
        rounds=rounds, learning_rate=learning_rate, quick=quick, auto_download=auto_download,
        start_time=start_time, time_limit=time_limit_hours * 3600, repo=repo,
        folder=prepare_folder(repo, output_folder, "quick_test" if quick else folder_name, quick),
        data_folder=repo.parent / "data", device=device, commit_id=commit_id,
    )
    if not quick:
        load_finished_runs(state)
    load_choices(state)
    load_random_splits(state)
    if rounds is not None or learning_rate is not None:
        print("ROUNDS or LEARNING_RATE replaces the choice of E0. Use the same values in every "
              "session and in combine, or the results will not fit together.")
    if mode == "combine":
        show_combined_folders(state)
    else:
        show_plan(state)
    return state


def show_combined_folders(state):
    found = {folder.name for folder in (state.repo / "results").glob("session_*")
             if (folder / "runs.csv").exists()}
    if not state.results:
        raise PlainStop("There are no results to combine. Upload the folders session_A, session_B "
                        "and session_C into results/ on GitHub, then run this notebook again.")
    print(f"Found {len(state.results)} finished runs in: {', '.join(sorted(found))}.")
    for name in ("session_A", "session_B", "session_C"):
        if name not in found:
            print(f"MISSING: results/{name}. Its figures will be empty or incomplete.")


# ---------------------------------------------------------------------------
# Cell 2: data
# ---------------------------------------------------------------------------

def split_for(state, settings):
    """Build a split once and reuse it for all runs that share it."""
    key = splits.split_key(settings)
    if key not in state.splits:
        candidates = state.datasets[settings["dataset"]].candidates
        state.splits[key] = splits.make_split(settings, candidates)
    return state.splits[key]


def prepare_one_dataset(state, name, runs):
    """Download one dataset, show it, and put what the runs need on the GPU."""
    print(f"\nPreparing {name} ...")
    images = data.load_dataset(name, state.data_folder)
    state.datasets[name] = images
    training_ids = np.unique(np.concatenate(
        [np.concatenate(split_for(state, run.settings)["images"]) for run in runs]))
    models = {run.settings["model"] for run in runs}
    n_images = data.prepare(images, training_ids, state.data_folder, state.device, state.quick,
                            needs_features="ResNet-18 features" in models,
                            needs_images="Small CNN" in models)
    print(f"{n_images:,} images are ready.")

    figures.show_sample_images(images)
    images.images = None                 # the original images are no longer needed
    examples = {}
    for run in runs:                     # one example split per scenario
        if run.settings["scenario"] != "Pooled":
            examples.setdefault(run.settings["scenario"], run.settings)
    example_splits = {scenario: split_for(state, settings)
                      for scenario, settings in examples.items()}
    figures.show_class_counts(images, next(iter(example_splits.values())))
    figures.show_client_grids(images, example_splits)
    show_tail_shares(name, examples, example_splits)


def show_tail_shares(dataset, examples, example_splits):
    """Tail share of the example splits, under weighted and uniform averaging."""
    rows = []
    for scenario, settings in examples.items():
        split = example_splits[scenario]
        true_share = split["table"][:, split["tails"]].sum() / split["table"].sum()
        row = {"Scenario": scenario, "Tail images": f"{100 * true_share:.1f}%"}
        for kind, local in (("one epoch", experiments.ONE_EPOCH),
                            ("8 fixed steps", experiments.EIGHT_STEPS)):
            for method, beta in (("Weighted", 1.0), ("Uniform", 0.0)):
                shares = influence.shares_for_settings({**settings, **local}, split["table"], beta)
                row[f"{method}, {kind}"] = f"{100 * shares[split['tails']].sum():.1f}%"
        rows.append(row)
    print(f"Tail share in {dataset}: how much of the training influence comes from tail images")
    display(HTML(pd.DataFrame(rows).to_html(index=False)))


def prepare_data(state):
    """Cell 2: data, pictures and the safety checks."""
    if state.mode == "combine":
        print("Combining needs no images.")
    else:
        needed = {}
        for runs in all_new_runs(state).values():
            for run in runs:
                needed.setdefault(run.settings["dataset"], []).append(run)
        if not needed:
            print("All runs of this session are already finished, so no images are needed.")
        for name, runs in needed.items():
            prepare_one_dataset(state, name, runs)
    checks.run_all(state.random_splits, state.datasets, state.splits, state.device)


# ---------------------------------------------------------------------------
# Cell 3: training
# ---------------------------------------------------------------------------

class LiveDisplay:
    """One small table that is replaced in place, so the page does not fill up."""

    def __init__(self, state, n_runs):
        self.state, self.n_runs, self.run_number = state, n_runs, 0
        self.run, self.seconds_after_this_run, self.run_started = None, 0, 0
        self.handle = display(HTML("Starting ..."), display_id=True)

    def begin(self, run, seconds_after_this_run):
        self.run, self.run_started = run, time.time()
        self.run_number += 1
        self.seconds_after_this_run = seconds_after_this_run
        self.update(0, run.settings["rounds"], None)

    def update(self, round_number, rounds, scores):
        settings = self.run.settings
        left = expected_seconds(self.state, settings) - (time.time() - self.run_started)
        left = max(left, 0) + self.seconds_after_this_run
        beta = {1.0: "1 (weighted)", 0.0: "0 (uniform)"}.get(settings["beta"],
                                                          f"{settings['beta']:g}")
        lines = {
            "Experiment": f"{self.run.experiment}: {experiments.EXPERIMENTS[self.run.experiment]}",
            "Scenario": f"{settings['scenario']} ({settings['dataset']})",
            "Algorithm": settings["algorithm"],
            "Beta": beta,
            "Seed": settings["seed"],
            "Run": f"{self.run_number} of {self.n_runs}",
            "Round": f"{round_number} of {rounds}",
        }
        for name, label in (("tail_f1", "Validation tail F1"),
                            ("head_recall", "Validation head recall"),
                            ("overall_accuracy", "Validation overall accuracy")):
            lines[label] = "-" if scores is None else f"{scores[name]:.1f}%"
        lines["Time used"] = f"{time_text(time_used(self.state))} (limit " \
                             f"{time_text(self.state.time_limit)})"
        lines["Time left"] = "very little" if self.state.quick else \
            f"about {time_text(left)} for all planned runs"
        title = "<b>QUICK TEST: numbers mean nothing</b><br>" if self.state.quick else ""
        rows = "".join(f"<tr><td style='text-align:left'>{name}</td>"
                       f"<td style='text-align:left'><b>{value}</b></td></tr>"
                       for name, value in lines.items())
        self.handle.update(HTML(f"{title}<table>{rows}</table>"))


def measured_seconds(state, settings):
    """Expected time of a run, judged by similar finished runs. None if there are none."""
    speeds = state.speeds.get(experiments.similar_runs_key(settings))
    return float(np.median(speeds[-5:])) * settings["rounds"] if speeds else None


def expected_seconds(state, settings):
    measured = measured_seconds(state, settings)
    return experiments.rough_seconds(settings) if measured is None else measured


def remember_speed(state, run):
    row = state.results[run.run_id]
    if row["seconds"] and row["rounds_trained"]:
        key = experiments.similar_runs_key(run.settings)
        state.speeds.setdefault(key, []).append(row["seconds"] / row["rounds_trained"])


def fits_in_time(state, run):
    """Do not start a run that is expected to end after the time limit."""
    seconds_left = state.time_limit - time_used(state)
    measured = measured_seconds(state, run.settings)
    return seconds_left > 0 and (state.quick or measured is None or measured <= seconds_left)


def save_run(state, run, output):
    """Save one finished run. runs.csv comes last, because it marks the run as finished."""
    split = split_for(state, run.settings)
    tail_share, note = influence.tail_share_of_run(run.settings, split["table"], split["tails"])
    row = {"run_id": run.run_id, "experiment": run.experiment, **run.settings,
           "tail_share_percent": tail_share, "tail_share_note": note, **output["results"],
           "commit_id": state.commit_id, "quick_test": state.quick,
           "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    append_rows(state.folder / "curves.csv",
                [{"run_id": run.run_id, **check} for check in output["curve"]], CURVE_COLUMNS)
    if output["test_matrices"]:
        state.matrices[run.run_id] = np.stack(output["test_matrices"]).astype(np.int32)
        save_matrices(state)
    append_rows(state.folder / "runs.csv", [row], RUN_COLUMNS)
    state.curves[run.run_id] = {check["round"]: check for check in output["curve"]}
    state.results[run.run_id] = row
    remember_speed(state, run)


def save_matrices(state):
    """Write to a second file first, so that a crash cannot damage the existing one."""
    partial = state.folder / "confusion_partial.npz"
    np.savez_compressed(partial, **state.matrices)
    os.replace(partial, state.folder / "confusion.npz")


def save_error(state, run, error):
    append_rows(state.folder / "errors.csv", [{
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "run_id": run.run_id,
        "experiment": run.experiment, "error": f"{type(error).__name__}: {error}",
        "settings": json.dumps(run.settings), "details": traceback.format_exc(),
    }], ERROR_COLUMNS)


def make_choices(state, experiment, runs):
    """After E0, E7 tuning or the E11 trial: choose the best values and save them."""
    if experiment == "E0":
        make_e0_choices(state, runs)
        return
    path = state.folder / "chosen_tuning.json"
    chosen = read_json(path)
    if experiment == "E11 trial" and "cnn_learning_rate" not in state.chosen:
        best, averages = scoring.pick_best(runs, state.results, lambda s: s["learning_rate"])
        if best is not None:
            chosen["cnn_learning_rate"] = best
            chosen["cnn_scores"] = averages
            print(f"E11 will use learning rate {best}.")
    if experiment == "E7 tuning":
        for algorithm in experiments.TUNING_VALUES:
            if algorithm in state.chosen:
                continue
            values = {}
            for beta in experiments.BOTH_BETAS:
                chosen_runs = [run for run in runs if run.settings["algorithm"] == algorithm
                               and run.settings["beta"] == beta]
                best, averages = scoring.pick_best(chosen_runs, state.results,
                                                   lambda s: s["algorithm_setting"])
                values[experiments.beta_name(beta)] = best
                chosen[f"{algorithm} scores, {experiments.beta_name(beta)}"] = averages
            if None not in values.values():
                chosen[algorithm] = values
                print(f"{algorithm} will use {values}.")
    state.chosen.update(chosen)
    write_json(path, chosen)


def make_e0_choices(state, runs):
    """Choose the learning rate and the number of rounds. A saved choice never changes."""
    path = state.folder / "chosen_settings.json"
    if path.exists():
        return
    best, averages = scoring.pick_best(runs, state.results, lambda s: s["learning_rate"])
    if best is None:
        return
    curves = {name: list(points.values()) for name, points in state.curves.items()}
    rounds, changes = scoring.pick_rounds(runs, curves, best)
    n_failed = sum(run.run_id not in state.results for run in runs)
    write_json(path, {
        "learning_rate": best, "rounds": rounds,
        "average_validation_accuracy_per_learning_rate": averages,
        "tail_f1_change_before_round_200": changes, "failed_runs": n_failed,
    })
    state.chosen.update(learning_rate=best, rounds=rounds)
    print(f"E0 chose learning rate {best} and {rounds} rounds.")
    if n_failed:
        print(f"Note: {n_failed} runs of E0 failed, so this choice uses the others only.")


def train_experiment(state, experiment, live, later_seconds, failures_in_a_row):
    """Do all unfinished runs of one experiment.

    Returns the number of failures in a row, and the reason to stop (or None).
    """
    runs = planned_runs(state, experiment, choices(state))
    new_runs = experiments.without_repeats(runs, state.results)
    for run in runs:
        if run.run_id in state.results:
            remember_speed(state, run)

    for number, run in enumerate(new_runs):
        if not fits_in_time(state, run):
            return failures_in_a_row, "the time limit is reached"
        later = later_seconds + sum(expected_seconds(state, other.settings)
                                    for other in new_runs[number + 1:])
        live.begin(run, later)
        try:
            output = training.train_run(run.settings, state.datasets[run.settings["dataset"]],
                                        split_for(state, run.settings), state.quick, live.update)
            save_run(state, run, output)
            failures_in_a_row = 0
        except KeyboardInterrupt:
            return failures_in_a_row, "you stopped the cell"
        except Exception as error:
            save_error(state, run, error)
            failures_in_a_row += 1
            print(f"A run of {experiment} failed: {type(error).__name__}: {error}")
            if state.device == "cuda":
                torch.cuda.empty_cache()
            if failures_in_a_row == MAX_FAILURES_IN_A_ROW:
                return failures_in_a_row, "three runs in a row failed"

    if experiment in experiments.TRIAL_EXPERIMENTS:
        make_choices(state, experiment, runs)
    if new_runs:
        backup(state, experiment)
    return failures_in_a_row, None


def train(state):
    """Cell 3: do all unfinished runs, with one live display."""
    if state.mode == "combine":
        print("Combining does not train anything.")
        return
    expected = all_new_runs(state)
    if not any(expected.values()):
        print("All runs of this session are already finished.")
        return
    live = LiveDisplay(state, sum(len(runs) for runs in expected.values()))
    n_before, failures, reason = len(state.results), 0, None
    for place, experiment in enumerate(state.experiments):
        missing = experiments.missing_choice(experiment, choices(state))
        if missing:
            reason = f"{experiment} needs a choice ({missing}) that earlier runs could not make"
            break
        # Choices may have changed the later runs, so list them again.
        later = all_new_runs(state, state.experiments[place + 1:]) \
            if place + 1 < len(state.experiments) else {}
        later_seconds = sum(expected_seconds(state, run.settings)
                            for runs in later.values() for run in runs)
        n_this = len(all_new_runs(state, [experiment])[experiment])
        live.n_runs = live.run_number + n_this + sum(len(runs) for runs in later.values())
        failures, reason = train_experiment(state, experiment, live, later_seconds, failures)
        if reason:
            break
    show_training_summary(state, len(state.results) - n_before, reason)


def show_training_summary(state, n_done, reason):
    n_left = sum(len(runs) for runs in all_new_runs(state).values())
    print(f"\nFinished {n_done} runs in this session. Time used: {time_text(time_used(state))}.")
    if reason:
        print(f"Training stopped because {reason}. {n_left} runs are left.")
        if not state.quick:
            print("Nothing is lost. Continue with cells 4 and 5, upload the results to GitHub, "
                  "and run the same session again to do the rest.")
    # A run that failed earlier but worked this time no longer counts.
    failed = {row["run_id"] for row in read_table(state.folder / "errors.csv")}
    n_failed = len(failed - set(state.results))
    if n_failed:
        print(f"{n_failed} runs have failed. Send the file errors.csv from the zip to the coding "
              "agent. Running the session again tries them once more.")


# ---------------------------------------------------------------------------
# Cell 4: results
# ---------------------------------------------------------------------------

def show_results(state):
    """Cell 4: tables, figures and the verdict on each prediction that can be tested."""
    if state.mode == "combine":
        save_combined_files(state)
    current = choices(state)
    runs_by_experiment = {}
    for experiment in state.experiments:
        missing = experiments.missing_choice(experiment, current)
        if missing:
            print(f"{experiment} cannot be shown yet: the choice of {missing} is not known.")
            continue
        runs = planned_runs(state, experiment, current)
        if state.mode == "combine" or any(run.run_id in state.results for run in runs):
            runs_by_experiment[experiment] = runs
    if not runs_by_experiment:
        print("No run has finished yet, so there is nothing to show.")
        return
    figures.show_everything(runs_by_experiment, state.results, state.random_splits,
                            state.folder, state.quick,
                            homes=home_experiments(state, current))


def home_experiments(state, current):
    """Run ID -> the first experiment that needs the run, to name missing runs in figures."""
    homes = {}
    for experiment in experiments.EXPERIMENTS:
        if experiments.missing_choice(experiment, current) is None:
            for run in planned_runs(state, experiment, current):
                homes.setdefault(run.run_id, experiment)
    return homes


def save_combined_files(state):
    """Write the runs, curves and matrices of all sessions into one folder."""
    pd.DataFrame(list(state.results.values()), columns=RUN_COLUMNS).to_csv(
        state.folder / "runs.csv", index=False)
    curve_rows = [{**check, "run_id": run_id} for run_id, points in state.curves.items()
                  for check in points.values()]
    pd.DataFrame(curve_rows, columns=CURVE_COLUMNS).to_csv(state.folder / "curves.csv",
                                                           index=False)
    save_matrices(state)
    write_json(state.folder / "chosen_settings.json",
               read_json(state.repo / "results" / "session_A" / "chosen_settings.json"))
    write_json(state.folder / "chosen_tuning.json",
               {name: value for name, value in state.chosen.items()
                if name not in ("learning_rate", "rounds")})


# ---------------------------------------------------------------------------
# Cell 5: zip files and downloads
# ---------------------------------------------------------------------------

def make_zip(state, zip_name):
    """Zip the session folder, with the folder itself inside the zip."""
    path = state.folder.parent / zip_name
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(state.folder.rglob("*")):
            if file.is_file() and "partial" not in file.name:
                archive.write(file, file.relative_to(state.folder.parent))
    return path


def zip_base_name(state):
    if state.quick:
        return "quick_test"
    return "combined_results" if state.mode == "combine" else f"session_{state.mode}_results"


def backup(state, experiment):
    """Save and download a zip after every experiment. A problem here never stops training."""
    try:
        path = make_zip(state, f"{zip_base_name(state)}_backup_after_"
                               f"{experiment.replace(' ', '_')}.zip")
        if state.auto_download and in_colab():
            download_while_running(path)
        else:
            print(f"Backup saved: {path}")
    except Exception as error:
        print(f"The backup after {experiment} did not work ({error}). Training continues, and "
              "the results are still saved in this Colab session.")


def download_while_running(path):
    """Download a file while the training cell is still busy.

    Colab's own files.download() waits until the cell has finished. This version puts
    the file into the page itself, so that the browser can save it at once.
    """
    content = base64.b64encode(path.read_bytes()).decode()
    # The code is wrapped in a function, so that the next backup can use the same names again.
    handle = display(Javascript(f"""(() => {{
        const bytes = Uint8Array.from(atob("{content}"), c => c.charCodeAt(0));
        const link = document.createElement("a");
        link.href = URL.createObjectURL(new Blob([bytes], {{type: "application/zip"}}));
        link.download = "{path.name}";
        document.body.appendChild(link);
        link.click();
        link.remove();
    }})();"""), display_id=True)
    time.sleep(3)
    # Replace the file content by one line of text, to keep the notebook small.
    handle.update(HTML(f"Backup downloaded: {path.name}"))


def download(state):
    """Cell 5: zip the results and download them."""
    path = make_zip(state, f"{zip_base_name(state)}.zip")
    size = path.stat().st_size / 1e6
    print(f"{path.name} is ready ({size:.1f} MB).")
    if state.auto_download and in_colab():
        from google.colab import files
        files.download(str(path))
        print("If no download starts, open the folder icon on the left, go to the folder "
              "'output', right-click the zip file and choose Download.")
    else:
        print(f"You find it here: {path}")
    if state.quick:
        print("This was a quick test. Do not upload this zip to GitHub.")
    elif state.mode != "combine":
        print(f"Next: unzip it and upload the folder {state.folder.name} into results/ on GitHub.")
