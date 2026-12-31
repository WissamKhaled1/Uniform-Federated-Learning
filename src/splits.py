"""Who holds which images: client sizes, the four main scenarios and the random splits.

Everything starts with a table of whole numbers: one row per client (large clients
first) and one column per class. Only at the end are the numbers turned into images.
"""

import math

import numpy as np

from src import influence


class PlainStop(Exception):
    """Stops the notebook with a message in plain words instead of a long error report."""

    def _render_traceback_(self):
        # Jupyter and Colab show these lines in place of the usual error report.
        return ["", "STOPPED", str(self), ""]


# images_per_head, images_per_tail and validation_per_class are counts for each class.
# test_per_class is None when the whole official test set is used.
DATASETS = {
    "EuroSAT": {
        "classes": 10, "tail_classes": 5, "images_per_head": 1500, "images_per_tail": 100,
        "validation_per_class": 150, "test_per_class": 300,
    },
    "CIFAR-10": {
        "classes": 10, "tail_classes": 5, "images_per_head": 1500, "images_per_tail": 100,
        "validation_per_class": 150, "test_per_class": None,
    },
    "CIFAR-100": {
        "classes": 100, "tail_classes": 50, "images_per_head": 440, "images_per_tail": 40,
        "validation_per_class": 50, "test_per_class": None,
    },
    "EMNIST Balanced": {
        "classes": 47, "tail_classes": 23, "images_per_head": 600, "images_per_tail": 40,
        "validation_per_class": 150, "test_per_class": None,
    },
}

# Large clients hold this many times more images than small clients, unless a run says otherwise.
DEFAULT_SIZE_RATIO = 8

RANDOM_SPLIT_NUMBERS = range(2000, 2300)
# Changes in tail share that count for prediction P1: uniform / weighted.
RAISES_FROM, LOWERS_TO = 1.5, 0.8
REPEATS_PER_SPLIT = 3
MAX_RESCALE_REPEATS = 20_000


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def round_half_up(value):
    """Round to the nearest whole number; halves go up.

    The tiny extra amount protects against results such as 13.499999999 that
    should have been exactly 13.5.
    """
    return int(math.floor(value + 0.5 + 1e-9))


def even_parts(total, n_parts):
    """Split a number into parts that differ by at most 1. The first parts are larger."""
    base, extra = divmod(total, n_parts)
    return [base + 1] * extra + [base] * (n_parts - extra)


def client_sizes(n_images, n_large, n_small, size_ratio):
    """Number of images per client, large clients first."""
    small = round_half_up(n_images / (n_large * size_ratio + n_small)) if n_small else 0
    large = even_parts(n_images - small * n_small, n_large)
    return np.array(large + [small] * n_small)


def head_and_tail_classes(dataset, seed):
    """Two seeds of a pair, such as 1 and 2, swap the head and the tail classes."""
    info = DATASETS[dataset]
    order = np.random.default_rng([11, (seed - 1) // 2]).permutation(info["classes"])
    n_tail = info["tail_classes"]
    if seed % 2 == 1:
        return order[n_tail:], order[:n_tail]
    return order[:-n_tail], order[-n_tail:]


# ---------------------------------------------------------------------------
# The evenly mixed list
# ---------------------------------------------------------------------------

def positions_in_list(classes, images_per_class):
    """Give every image a position between 0 and 1, so that classes alternate evenly."""
    n_classes = len(classes)
    positions, class_of_image = [], []
    for rank, class_number in enumerate(classes):
        if images_per_class > 0:
            places = np.arange(images_per_class) + (rank + 0.5) / n_classes
            positions.append(places / images_per_class)
            class_of_image.append(np.full(images_per_class, class_number))
    if not positions:
        return np.array([]), np.array([], dtype=int)
    return np.concatenate(positions), np.concatenate(class_of_image)


def sort_by_position(positions, class_of_image):
    """Order the images by position. Images at equal positions keep their given order."""
    # Rounding makes positions that are equal on paper also equal in the computer.
    return class_of_image[np.argsort(np.round(positions, 12), kind="stable")]


def evenly_mixed_list(classes, images_per_class):
    """A list of class numbers in which any consecutive stretch has a balanced mix."""
    return sort_by_position(*positions_in_list(classes, images_per_class))


def deal(class_list, stretch_lengths, n_classes):
    """Cut the list into consecutive stretches and count the classes in each one."""
    if sum(stretch_lengths) != len(class_list):
        raise PlainStop("The images do not fit the client sizes exactly. This is a mistake in "
                        "the code: please send this message to the coding agent.")
    rows, start = [], 0
    for length in stretch_lengths:
        rows.append(np.bincount(class_list[start:start + length], minlength=n_classes))
        start += length
    return np.array(rows).reshape(len(stretch_lengths), n_classes)


# ---------------------------------------------------------------------------
# The main scenarios
# ---------------------------------------------------------------------------

def proportional_table(heads, tails, settings, sizes, n_classes):
    """Every client gets the same class mix, as closely as whole images allow."""
    head_positions, head_classes = positions_in_list(heads, settings["images_per_head"])
    tail_positions, tail_classes = positions_in_list(tails, settings["images_per_tail"])
    class_list = sort_by_position(np.concatenate([head_positions, tail_positions]),
                                  np.concatenate([head_classes, tail_classes]))
    return deal(class_list, sizes, n_classes)


def specialized_small_clients(tails, images_per_class, n_small, seed, n_classes):
    """Strong Focus: each small client specializes in as few tail classes as possible."""
    rows = np.zeros((n_small, n_classes), dtype=int)
    shuffled = np.random.default_rng([12, seed]).permutation(tails)
    if len(shuffled) >= n_small:
        for number, class_number in enumerate(shuffled):
            rows[number % n_small, class_number] = images_per_class
    else:
        for number, class_number in enumerate(shuffled):
            holders = range(number, n_small, len(shuffled))
            rows[list(holders), class_number] = even_parts(images_per_class, len(holders))
    return rows


def table_with_placed_tails(heads, tails, settings, sizes, n_classes):
    """Strong Focus, Distributed Tails and Tail on Large: place tails first, then fill up."""
    n_large, n_small = settings["n_large"], settings["n_small"]
    scenario = settings["scenario"]
    tails_on_small = 0
    if scenario != "Tail on Large":
        tails_on_small = round_half_up(settings["focus"] * settings["images_per_tail"])

    if scenario == "Strong Focus":
        small_rows = specialized_small_clients(tails, tails_on_small, n_small,
                                               settings["seed"], n_classes)
    else:
        tail_list = evenly_mixed_list(tails, tails_on_small)
        small_rows = deal(tail_list, even_parts(len(tail_list), n_small), n_classes)

    rest = evenly_mixed_list(tails, settings["images_per_tail"] - tails_on_small)
    large_rows = deal(rest, even_parts(len(rest), n_large), n_classes)
    table = np.vstack([large_rows, small_rows])

    still_needed = sizes - table.sum(axis=1)
    if (still_needed < 0).any():
        raise PlainStop(f"The tail images do not fit on the clients in the scenario {scenario} "
                        f"with a focus of {settings['focus']}. Choose a lower focus.")
    # Heads fill the small clients first. Strong Focus and Distributed Tails therefore
    # leave exactly the same head images for the large clients.
    small_first = np.r_[n_large:n_large + n_small, 0:n_large]
    head_list = evenly_mixed_list(heads, settings["images_per_head"])
    table[small_first] += deal(head_list, still_needed[small_first], n_classes)
    return table


def check_table(table, sizes, class_counts, name):
    """Stop if a row or a column does not add up."""
    if (table < 0).any() or not np.array_equal(table.sum(axis=1), sizes):
        raise PlainStop(f"In the scenario {name}, a client does not have the right number of "
                        "images. Please send this message to the coding agent.")
    if not np.array_equal(table.sum(axis=0), class_counts):
        raise PlainStop(f"In the scenario {name}, a class does not have the right number of "
                        "images. Please send this message to the coding agent.")


def class_counts(settings, heads, tails):
    """Number of training images of each class."""
    counts = np.zeros(DATASETS[settings["dataset"]]["classes"], dtype=int)
    counts[heads] = settings["images_per_head"]
    counts[tails] = settings["images_per_tail"]
    return counts


def make_table(settings):
    """Build the table for one run. Returns the table, the head and the tail classes."""
    scenario = settings["scenario"]
    n_classes = DATASETS[settings["dataset"]]["classes"]
    if scenario == "Random":
        split_number = split_of_seed(settings["seed"])
        heads, tails, table = random_split_table(split_number)
        if table is None:
            raise PlainStop(f"Random split {split_number} cannot be built. Delete "
                            "random_splits.csv from the results folder and run session A again.")
    else:
        heads, tails = head_and_tail_classes(settings["dataset"], settings["seed"])

    counts = class_counts(settings, heads, tails)
    sizes = np.array([counts.sum()])
    if scenario != "Pooled":
        sizes = client_sizes(counts.sum(), settings["n_large"], settings["n_small"],
                             settings["size_ratio"])

    if scenario == "Pooled":
        table = counts.reshape(1, -1)
    elif scenario == "Proportional":
        table = proportional_table(heads, tails, settings, sizes, n_classes)
    elif scenario != "Random":
        table = table_with_placed_tails(heads, tails, settings, sizes, n_classes)
    check_table(table, sizes, counts, scenario)
    return table, heads, tails


# ---------------------------------------------------------------------------
# The random splits (E2)
# ---------------------------------------------------------------------------

def seeds_of_split(split_number):
    """Every random split is trained three times. Split 2034 uses seeds 20341, 20342, 20343."""
    return [10 * int(split_number) + repeat for repeat in range(1, REPEATS_PER_SPLIT + 1)]


def split_of_seed(seed):
    return seed // 10


def rescale(mix, row_totals, column_totals):
    """Rescale rows and columns in turn until both match. Returns None if this fails."""
    for _ in range(MAX_RESCALE_REPEATS):
        mix = mix * (row_totals / mix.sum(axis=1))[:, None]
        mix = mix * (column_totals / mix.sum(axis=0))
        if np.abs(mix.sum(axis=1) - row_totals).max() <= 0.001:
            return mix
    return None


def to_whole_images(mix, row_totals, column_totals):
    """Round down, then hand out the missing images to the largest leftover fractions."""
    table = np.floor(mix + 1e-9).astype(int)
    leftover = mix - table
    while table.sum() < row_totals.sum():
        rows_open = table.sum(axis=1) < row_totals
        columns_open = table.sum(axis=0) < column_totals
        allowed = np.where(rows_open[:, None] & columns_open[None, :], leftover, -np.inf)
        cell = np.unravel_index(np.argmax(allowed), allowed.shape)
        table[cell] += 1
        leftover[cell] -= 1
    return table


def random_split_table(split_number):
    """Build random split number s. The table is None when the split must be skipped."""
    info = DATASETS["EuroSAT"]
    generator = np.random.default_rng([13, split_number])
    order = generator.permutation(info["classes"])
    tails, heads = order[:info["tail_classes"]], order[info["tail_classes"]:]

    column_totals = np.zeros(info["classes"], dtype=int)
    column_totals[heads] = info["images_per_head"]
    column_totals[tails] = info["images_per_tail"]
    row_totals = client_sizes(column_totals.sum(), 8, 5, DEFAULT_SIZE_RATIO)

    mix = generator.dirichlet(np.full(info["classes"], 0.1), size=len(row_totals))
    mix = rescale(np.maximum(mix, 1e-8), row_totals, column_totals)
    if mix is None:
        return heads, tails, None
    return heads, tails, to_whole_images(mix, row_totals, column_totals)


def choose_random_splits():
    """Choose the 40 splits of E2 before any training.

    15 splits where uniform multiplies the tail share by 1.5 or more, 15 where it multiplies
    it by 0.8 or less, and 10 in between. All with 8 fixed steps.
    """
    candidates = {"raises": [], "lowers": [], "in between": []}
    for split_number in RANDOM_SPLIT_NUMBERS:
        _, tails, table = random_split_table(split_number)
        if table is None:
            continue
        sizes = table.sum(axis=1)
        steps = influence.local_steps(sizes, "steps", 8, 64)
        weighted, uniform = [
            influence.class_shares(table, influence.client_weights(sizes, beta), steps)[tails].sum()
            for beta in (1.0, 0.0)
        ]
        change = float(uniform / weighted)
        row = {
            "split": split_number, "group": "", "change": change,
            "tail_share_weighted_percent": 100 * float(weighted),
            "tail_share_uniform_percent": 100 * float(uniform),
            "tail_classes": " ".join(str(c) for c in sorted(tails)),
        }
        if change >= RAISES_FROM:
            candidates["raises"].append(row)
        elif change <= LOWERS_TO:
            candidates["lowers"].append(row)
        else:
            candidates["in between"].append(row)

    generator = np.random.default_rng([18])
    chosen = []
    for group, how_many in (("raises", 15), ("lowers", 15), ("in between", 10)):
        rows = candidates[group]
        if len(rows) < how_many:
            raise PlainStop(f"Only {len(rows)} random splits belong to the group '{group}', but "
                            f"{how_many} are needed. Please tell the coding agent.")
        for place in generator.choice(len(rows), size=how_many, replace=False):
            chosen.append({**rows[place], "group": group})
    return chosen


# ---------------------------------------------------------------------------
# From numbers to images
# ---------------------------------------------------------------------------

def assign_images(table, candidates, seed):
    """Turn the table into images: client k gets the k-th stretch of each class list.

    candidates holds, for every class, the image numbers that may be used for training.
    Large clients come first in the table, so they also take their images first.
    """
    images_of_client = [[] for _ in range(len(table))]
    for class_number, class_images in enumerate(candidates):
        needed = int(table[:, class_number].sum())
        if needed > len(class_images):
            raise PlainStop(f"Class {class_number} has only {len(class_images)} training images, "
                            f"but {needed} are needed. Please tell the coding agent.")
        generator = np.random.default_rng([14, seed, class_number])
        chosen = generator.permutation(class_images)[:needed]
        ends = np.cumsum(table[:, class_number])
        for client, end in enumerate(ends):
            images_of_client[client].append(chosen[end - table[client, class_number]:end])
    return [np.concatenate(parts) for parts in images_of_client]


def make_split(settings, candidates):
    """Everything a run needs to know about who holds what."""
    table, heads, tails = make_table(settings)
    return {
        "table": table, "sizes": table.sum(axis=1), "heads": heads, "tails": tails,
        "images": assign_images(table, candidates, settings["seed"]),
    }


SPLIT_SETTINGS = ("dataset", "scenario", "seed", "focus", "size_ratio", "n_large", "n_small",
                  "images_per_head", "images_per_tail")


def split_key(settings):
    """Runs with the same key use exactly the same split."""
    return tuple(settings[name] for name in SPLIT_SETTINGS)
