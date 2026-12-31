"""How much each client and each class counts in the combined training.

Words used here:
  table    whole numbers, one row per client and one column per class
  weights  how much say each client gets (they add up to 1)
  steps    how many training updates each client makes in one round
  share    the part of the combined training influence that belongs to a class
"""

import numpy as np


# ---------------------------------------------------------------------------
# Who takes part, how much say they get, and how many steps they take
# ---------------------------------------------------------------------------

def pick_clients(settings, round_number):
    """Return the numbers of the clients that take part in this round.

    The choice depends on the seed and the round only, never on beta, so both
    averaging methods always work with the same clients.
    """
    n_large, n_small = settings["n_large"], settings["n_small"]
    n_clients = n_large + n_small
    n_picked = settings["clients_per_round"]
    if n_picked == n_clients:
        return np.arange(n_clients)

    chance_large, chance_small = {
        "equal": (1, 1),
        "small rarely": (4, 1),
        "small often": (1, 4),
    }[settings["picking"]]
    chances = np.array([chance_large] * n_large + [chance_small] * n_small, dtype=float)
    generator = np.random.default_rng([16, settings["seed"], round_number])
    picked = generator.choice(n_clients, size=n_picked, replace=False, p=chances / chances.sum())
    return np.sort(picked)


def client_weights(sizes, beta):
    """Weight = (number of images)^beta, scaled so that the weights add up to 1."""
    raw = np.asarray(sizes, dtype=float) ** beta
    return raw / raw.sum()


# The values recommended by the authors of FedDisco (Ye et al., ICML 2023).
DISCO_A, DISCO_B = 0.5, 0.1


def disco_weights(base_weights, table):
    """FedDisco: less say for clients whose class mix is far from an equal mix.

    new weight = base weight - 0.5 * distance + 0.1, and never below 0. The distance is the
    KL divergence between the client's class mix and an equal mix, divided by the sum of the
    distances of all clients, as in the authors' own code.
    """
    mix = table / table.sum(axis=1, keepdims=True)
    # A class without images adds nothing to the distance.
    distances = (mix * np.log(np.where(mix > 0, mix, 1) * table.shape[1])).sum(axis=1)
    if distances.sum() > 0:
        distances = distances / distances.sum()
    raw = np.maximum(base_weights - DISCO_A * distances + DISCO_B, 0)
    return raw / raw.sum() if raw.sum() > 0 else base_weights


def weights_of_run(settings, table, beta=None):
    """How much say each client gets. table holds only the clients that take part."""
    weights = client_weights(table.sum(axis=1), settings["beta"] if beta is None else beta)
    if settings["algorithm"] == "FedDisco":
        weights = disco_weights(weights, table)
    return weights


def local_steps(sizes, local_kind, local_amount, batch_size):
    """Number of training updates each client makes in one round."""
    sizes = np.asarray(sizes)
    if local_kind == "steps":
        return np.full(len(sizes), local_amount)
    steps_per_epoch = np.ceil(sizes / batch_size).astype(int)
    return steps_per_epoch * local_amount


# ---------------------------------------------------------------------------
# Class shares and tail share
# ---------------------------------------------------------------------------

def class_shares(table, weights, steps, multipliers=None):
    """Share of the combined training influence that belongs to each class.

    share(c) = sum(weight * steps * fraction of the client's images in c)
               divided by sum(weight * steps)
    """
    table = np.asarray(table, dtype=float)
    fractions = table / table.sum(axis=1, keepdims=True)
    influence = np.asarray(weights) * np.asarray(steps)
    shares = (influence[:, None] * fractions).sum(axis=0) / influence.sum()
    if multipliers is not None:
        shares = shares * multipliers
    return shares


def shares_for_settings(settings, table, beta=None, clients=None, multipliers=None):
    """Class shares for one run's settings, optionally with another beta or fewer clients."""
    if clients is not None:
        table = table[clients]
    sizes = table.sum(axis=1)
    weights = weights_of_run(settings, table, beta)
    if settings["algorithm"] == "FedNova":
        # FedNova cancels the effect of taking more steps, so steps are left out.
        steps = np.ones(len(sizes))
    else:
        steps = local_steps(sizes, settings["local_kind"], settings["local_amount"],
                            settings["batch_size"])
    return class_shares(table, weights, steps, multipliers)


def swap_multipliers(settings, table):
    """Loss multiplier per class for E5: copy the class influence of the other method.

    Version C (weighted averaging): share under uniform / share under weighted.
    Version D (uniform averaging):  share under weighted / share under uniform.
    """
    target_beta = {"uniform": 0.0, "weighted": 1.0}[settings["class_influence"]]
    own = shares_for_settings(settings, table)
    target = shares_for_settings(settings, table, beta=target_beta)
    return target / own


def class_balanced_multipliers(table):
    """All images / (number of classes * images of this class), over all clients."""
    images_per_class = table.sum(axis=0)
    return table.sum() / (table.shape[1] * images_per_class)


def loss_multipliers(settings, table):
    """The number each image's loss is multiplied by, per class. None means no change."""
    if settings["class_influence"] != "own":
        return swap_multipliers(settings, table)
    if settings["algorithm"] == "Class-balanced loss":
        return class_balanced_multipliers(table)
    return None


def multipliers_per_client(settings, table):
    """The loss multipliers as a table with one row per client. None means no change."""
    multipliers = loss_multipliers(settings, table)
    return None if multipliers is None else np.tile(multipliers, (len(table), 1))


def fedlc_margins(settings, table):
    """What FedLC subtracts from each class score while a client trains.

    A client subtracts more for classes it has few images of.
    """
    if settings["algorithm"] != "FedLC":
        return None
    return settings["algorithm_setting"] * np.maximum(table, 1).astype(float) ** -0.25


def tail_share_of_run(settings, table, tail_classes):
    """Return the run's tail share in percent, and a note on how to read it."""
    multipliers = None
    if settings["class_influence"] != "own":
        multipliers = swap_multipliers(settings, table)

    if settings["clients_per_round"] == settings["n_large"] + settings["n_small"]:
        shares = shares_for_settings(settings, table, multipliers=multipliers)
    else:
        # With partial participation the share changes every round, so average it.
        shares = np.mean([
            shares_for_settings(settings, table, clients=pick_clients(settings, round_number),
                                multipliers=multipliers)
            for round_number in range(1, settings["rounds"] + 1)
        ], axis=0)

    note = ""
    if settings["algorithm"] in ("FedLC", "Class-balanced loss"):
        note = "before loss correction"
    return 100 * float(shares[tail_classes].sum()), note
