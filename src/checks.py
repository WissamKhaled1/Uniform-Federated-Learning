"""The eleven safety checks of section 11. Cell 2 runs them every time.

They use small made-up data, plus the real splits when these are loaded.
"""

from types import SimpleNamespace

import numpy as np
import torch

from src import experiments, influence, splits, training
from src.data import FEATURE_SIZE
from src.splits import PlainStop

DEFAULTS = experiments.PLACEHOLDER_CHOICES
TOLERANCE = 0.00001


# ---------------------------------------------------------------------------
# Made-up data and small helpers
# ---------------------------------------------------------------------------

def made_up_candidates(n_classes=10, per_class=2000):
    """Image numbers per class, as if a dataset had this many images per class."""
    return [np.arange(per_class) + c * per_class for c in range(n_classes)]


def made_up_features(n_images, device, n_classes=10):
    """Random features and labels."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(n_images, FEATURE_SIZE, generator=generator)
    labels = torch.arange(n_images) // (n_images // n_classes)
    return features.to(device), labels.to(device)


def starting_params(settings, device):
    return training.get_params(training.starting_model(settings, 10).to(device))


def train_clients(settings, params, features, labels, batches):
    """Train the clients of one run together, all starting from the same model."""
    n_clients = batches.shape[1]
    rates = torch.full((n_clients,), settings["learning_rate"], device=labels.device)
    return training.train_together(training.one_copy_per_client(params, n_clients), features,
                                   labels, batches, rates, settings["weight_decay"])


def one_round(settings, params, features, labels, split, round_number, server=None):
    """One full round with the same functions that real runs use."""
    clients = influence.pick_clients(settings, round_number)
    weights = influence.weights_of_run(settings, split["table"][clients])
    batches, steps = training.make_round_batches(settings, split["images"], clients, round_number)
    client_params = train_clients(settings, params, features, labels, batches)
    server = server or training.Server(settings, params)
    return server.combine(params, client_params, weights, steps)


def largest_difference(first, second):
    return max(float((a - b).abs().max()) for a, b in zip(first, second))


def require(is_true, message):
    if not is_true:
        raise PlainStop(message)


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def check_1_images(context):
    """Every training image belongs to exactly one client and none is held out"""

    def check(split, candidates, held_out):
        used = np.concatenate(split["images"])
        require(len(np.unique(used)) == len(used), "An image belongs to two clients.")
        require(len(used) == split["table"].sum(), "Some training images have no client.")
        require(np.isin(used, np.concatenate(candidates)).all()
                and not np.isin(used, held_out).any(),
                "A validation or test image is used for training.")

    # Made-up data: the images after the first 450 of each class may be used for training.
    all_images = made_up_candidates()
    held_out = np.concatenate([images[:450] for images in all_images])
    candidates = [images[450:] for images in all_images]
    for scenario in ("Proportional", "Strong Focus", "Distributed Tails", "Tail on Large"):
        settings = experiments.make_settings(DEFAULTS, scenario, 1, 1.0)
        check(splits.make_split(settings, candidates), candidates, held_out)
    # The real splits of this session.
    for key, split in context["splits"].items():
        data = context["datasets"][key[0]]
        require(not np.isin(data.validation_ids, data.test_ids).any(),
                f"In {data.name}, an image is in both the validation and the test set.")
        check(split, data.candidates, np.concatenate([data.validation_ids, data.test_ids]))


def check_2_tables(context):
    """Every scenario table has the right totals, for every setting in the study"""
    seen = set()
    for experiment in experiments.EXPERIMENTS:
        for run in experiments.runs_for(experiment, DEFAULTS, context["random_splits"]):
            settings, key = run.settings, splits.split_key(run.settings)
            if key in seen:
                continue
            seen.add(key)
            table, heads, tails = splits.make_table(settings)
            counts = np.zeros(table.shape[1], dtype=int)
            counts[heads], counts[tails] = settings["images_per_head"], settings["images_per_tail"]
            require(np.array_equal(table.sum(axis=0), counts)
                    and len(table) == settings["n_large"] + settings["n_small"]
                    and (table >= 0).all(),
                    f"A table of {experiment} ({settings['scenario']}) has wrong totals.")
            if settings["scenario"] != "Pooled":
                sizes = splits.client_sizes(counts.sum(), settings["n_large"],
                                            settings["n_small"], settings["size_ratio"])
                require(np.array_equal(table.sum(axis=1), sizes),
                        f"A client of {experiment} ({settings['scenario']}) has a wrong size.")


def check_3_same_large_clients(context):
    """Strong Focus and Distributed Tails give the large clients the same images"""
    candidates = made_up_candidates()
    for seed in (*experiments.TEN_SEEDS, *experiments.TRIAL_SEEDS):
        first, second = [
            splits.make_split(experiments.make_settings(DEFAULTS, scenario, seed, 1.0), candidates)
            for scenario in ("Strong Focus", "Distributed Tails")]
        for client in range(8):
            require(np.array_equal(np.sort(first["images"][client]),
                                   np.sort(second["images"][client])),
                    "The large clients differ between Strong Focus and Distributed Tails.")


def check_4_tail_share(context):
    """Tail share in Strong Focus is 2.0%, 6.5%, 6.2% and 27.4%"""
    expected = {("One epoch", 1.0): 2.0, ("One epoch", 0.0): 6.5,
                ("8 fixed steps", 1.0): 6.2, ("8 fixed steps", 0.0): 27.4}
    for (part, beta), percent in expected.items():
        settings = experiments.make_settings(DEFAULTS, "Strong Focus", 1, beta,
                                             **experiments.LOCAL_KINDS[part])
        table, _, tails = splits.make_table(settings)
        found, _ = influence.tail_share_of_run(settings, table, tails)
        require(abs(found - percent) <= 0.1,
                f"The tail share with {part} and beta {beta:g} is {found:.2f}% and not {percent}%.")


def check_5_equal_clients(context):
    """With 10 equal clients, weighted and uniform averaging give the same model"""
    device = context["device"]
    features, labels = made_up_features(20_000, device)
    results = []
    for beta in experiments.BOTH_BETAS:
        settings = experiments.make_settings(DEFAULTS, "Proportional", 1, beta, n_large=10,
                                             n_small=0)
        split = splits.make_split(settings, made_up_candidates())
        require((split["sizes"] == 800).all(), "The 10 equal clients do not have 800 images.")
        params = starting_params(settings, device)
        for round_number in (1, 2):
            params = one_round(settings, params, features, labels, split, round_number)
        results.append(params)
    difference = largest_difference(*results)
    require(difference < TOLERANCE, f"Weighted and uniform differ by {difference:.6f}.")


def check_6_one_full_step(context):
    """One step on all images gives the same model in Strong Focus and Distributed Tails"""
    device = context["device"]
    features, labels = made_up_features(20_000, device)
    for beta in experiments.BOTH_BETAS:
        results = []
        for scenario in ("Strong Focus", "Distributed Tails"):
            # A batch size of 1,000 puts all images of the largest client into one batch.
            settings = experiments.make_settings(DEFAULTS, scenario, 1, beta, batch_size=1000)
            split = splits.make_split(settings, made_up_candidates())
            params = starting_params(settings, device)
            results.append(one_round(settings, params, features, labels, split, 1))
        difference = largest_difference(*results)
        require(difference < TOLERANCE, f"The two scenarios differ by {difference:.6f}.")


def check_7_together_or_alone(context):
    """Training clients together equals training each one alone with PyTorch's SGD"""
    device = context["device"]
    features, labels = made_up_features(20_000, device)
    for part, local in experiments.LOCAL_KINDS.items():
        settings = experiments.make_settings(DEFAULTS, "Strong Focus", 1, 1.0, **local)
        split = splits.make_split(settings, made_up_candidates())
        batches, _ = training.make_round_batches(settings, split["images"], range(13), 1)
        model = training.starting_model(settings, 10).to(device)
        params = training.get_params(model)
        together = train_clients(settings, params, features, labels, batches)
        alone = training.train_one_by_one(model, params, features, labels, batches,
                                          settings["learning_rate"], settings["weight_decay"])
        difference = largest_difference(together, alone)
        require(difference < TOLERANCE, f"With {part}, the results differ by {difference:.6f}.")


def check_8_swap(context):
    """In E5, version C gets the class shares of B, and version D those of A"""
    for run in experiments.runs_for("E5", DEFAULTS, context["random_splits"]):
        settings = run.settings
        if run.category not in ("C", "D"):
            continue
        table, _, _ = splits.make_table(settings)
        swapped = influence.shares_for_settings(
            settings, table, multipliers=influence.loss_multipliers(settings, table))
        other = influence.shares_for_settings(settings, table, beta=1 - settings["beta"])
        require(np.allclose(swapped, other, atol=1e-9),
                f"Version {run.category} does not copy the class influence correctly.")


def check_9_run_counts(context):
    """The run list gives the counts of section 10"""
    found = experiments.count_new_runs(DEFAULTS, context["random_splits"])
    for experiment, count in experiments.EXPECTED_NEW_RUNS.items():
        require(found[experiment] == count,
                f"{experiment} has {found[experiment]} new runs and not {count}.")


def check_10_same_start(context):
    """Both betas get the same starting model, batches and picked clients"""
    plans = []
    for beta in experiments.BOTH_BETAS:
        settings = experiments.make_settings(DEFAULTS, "Strong Focus", 1, beta,
                                             clients_per_round=6, picking="equal")
        split = splits.make_split(settings, made_up_candidates())
        clients = [influence.pick_clients(settings, number) for number in (1, 2, 3)]
        batches = [training.make_round_batches(settings, split["images"], picked, number)[0]
                   for number, picked in enumerate(clients, start=1)]
        plans.append((starting_params(settings, "cpu"), clients, batches))
    (params_1, clients_1, batches_1), (params_2, clients_2, batches_2) = plans
    require(largest_difference(params_1, params_2) == 0, "The starting models differ.")
    require(all(np.array_equal(a, b) for a, b in zip(clients_1, clients_2)),
            "The picked clients differ.")
    require(all(np.array_equal(a, b) for a, b in zip(batches_1, batches_2)),
            "The batches differ.")


def check_11_side_by_side(context):
    """Runs that train side by side give the same results as runs that train alone"""
    features, labels = made_up_features(20_000, context["device"])
    made_up = SimpleNamespace(
        features=features, label_rows=labels, n_classes=10, rows=lambda ids: ids,
        validation_ids=np.arange(0, 20_000, 50), test_ids=np.arange(25, 20_000, 50))
    # Different splits, seeds, betas, algorithms, learning rates and numbers of steps.
    runs = [experiments.make_settings(DEFAULTS, scenario, seed, beta, rounds=3, **changes)
            for scenario, seed, beta, changes in (
                ("Strong Focus", 11, 1.0, {}),
                ("Tail on Large", 12, 0.0, {"algorithm": "FedLC", "algorithm_setting": 2.0}),
                ("Strong Focus", 11, 0.0, {"size_ratio": 2, "learning_rate": 0.3}),
                ("Distributed Tails", 13, 1.0, {"class_influence": "uniform"}),
                ("Strong Focus", 11, 0.0, {"clients_per_round": 3, "picking": "small often"}))]
    run_splits = [splits.make_split(settings, made_up_candidates()) for settings in runs]
    together = training.train_group(runs, made_up, run_splits)
    for settings, split, result in zip(runs, run_splits, together):
        alone = training.train_group([settings], made_up, [split])[0]
        for name, value in alone["results"].items():
            if name.startswith(("val_", "test_")):
                # Rounding can move a few images across a class border, but not more.
                require(abs(value - result["results"][name]) <= 1,
                        f"The score {name} is {result['results'][name]:.2f} side by side and "
                        f"{value:.2f} alone.")


ALL_CHECKS = (check_1_images, check_2_tables, check_3_same_large_clients, check_4_tail_share,
              check_5_equal_clients, check_6_one_full_step, check_7_together_or_alone,
              check_8_swap, check_9_run_counts, check_10_same_start, check_11_side_by_side)


def run_all(random_splits, datasets, real_splits, device):
    """Run all checks and stop with a plain message if one fails."""
    context = {"random_splits": random_splits, "datasets": datasets, "splits": real_splits,
               "device": device}
    print("\nSafety checks")
    for number, check in enumerate(ALL_CHECKS, start=1):
        try:
            check(context)
        except PlainStop as problem:
            raise PlainStop(f"Check {number} failed: {check.__doc__}.\n{problem}\nDo not start "
                            "the training. Please send this message to the coding agent.") from None
        print(f"  passed  {number}. {check.__doc__}")
    print("All checks passed. Training can start.")
