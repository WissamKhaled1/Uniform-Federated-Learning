"""Models, local training, combining the client models, and one full run.

A model is handled as a plain list of number arrays ("params"). When many models train
at the same time, every array gets one extra dimension in front: one copy per model.

Several runs are trained side by side, for example weighted and uniform averaging in all
scenarios. This gives the same results as training them one after another, but it takes far
less time, because the GPU is busy instead of waiting.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src import influence, scoring
from src.data import FEATURE_SIZE
from src.splits import SPLIT_SETTINGS

CHECK_EVERY = 10
QUICK_ROUNDS = 2
QUICK_MAX_STEPS = 2


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def make_classifier(n_classes):
    """The small trainable part on top of the frozen ResNet-18."""
    return nn.Sequential(nn.LayerNorm(FEATURE_SIZE), nn.Linear(FEATURE_SIZE, 256), nn.GELU(),
                         nn.Linear(256, n_classes))


class SmallCNN(nn.Module):
    """The small network of E11, trained from scratch on images of 32 x 32 pixels.

    It uses GroupNorm and not BatchNorm, because the averages that BatchNorm stores
    would get mixed across clients and add a separate effect.
    """

    def __init__(self, n_classes):
        super().__init__()
        layers, channels_in = [], 3
        for channels in (32, 64, 128, 128):
            layers += [nn.Conv2d(channels_in, channels, 3, padding=1),
                       nn.GroupNorm(8, channels), nn.ReLU(), nn.MaxPool2d(2)]
            channels_in = channels
        self.blocks = nn.Sequential(*layers)
        self.output = nn.Linear(channels_in, n_classes)

    def forward(self, images):
        scaled = images.float() / 127.5 - 1      # from 0..255 to -1..1
        return self.output(self.blocks(scaled).mean(dim=(2, 3)))


def starting_model(settings, n_classes):
    """The same seed always gives the same starting model."""
    torch.manual_seed(1000 + settings["seed"])
    if settings["model"] == "Small CNN":
        return SmallCNN(n_classes)
    return make_classifier(n_classes)


def get_params(model):
    return [param.detach().clone() for param in model.parameters()]


def set_params(model, params):
    with torch.no_grad():
        for own, new in zip(model.parameters(), params):
            own.copy_(new)


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

def batches_for_client(rows, generator, local_kind, local_amount, batch_size):
    """One client's batches for one round: steps x batch size, with -1 for empty places."""
    n_images = len(rows)
    if local_kind == "steps":
        # Join enough separate shuffles to fill every batch completely.
        n_places = local_amount * batch_size
        n_shuffles = -(-n_places // n_images)
        order = np.concatenate([generator.permutation(n_images) for _ in range(n_shuffles)])
        return rows[order[:n_places]].reshape(local_amount, batch_size)

    # Whole epochs: a new shuffle each time, and the smaller last batch is kept.
    steps_per_epoch = -(-n_images // batch_size)
    batches = np.full((local_amount, steps_per_epoch * batch_size), -1, dtype=np.int64)
    for epoch in range(local_amount):
        batches[epoch, :n_images] = rows[generator.permutation(n_images)]
    return batches.reshape(-1, batch_size)


def make_round_batches(settings, client_rows, clients, round_number, max_steps=None):
    """All batches of one round: steps x clients x batch size, with -1 for empty places.

    The shuffles depend on the seed, the round and the client only, never on beta.
    """
    per_client = []
    for client in clients:
        generator = np.random.default_rng([15, settings["seed"], round_number, client])
        batches = batches_for_client(client_rows[client], generator, settings["local_kind"],
                                     settings["local_amount"], settings["batch_size"])
        per_client.append(batches[:max_steps])
    steps = np.array([len(batches) for batches in per_client])
    together = np.full((steps.max(), len(clients), settings["batch_size"]), -1, dtype=np.int64)
    for place, batches in enumerate(per_client):
        together[:len(batches), place] = batches
    return together, steps


# ---------------------------------------------------------------------------
# Local training
# ---------------------------------------------------------------------------

def classifier_scores(params, features):
    """Class scores when every client uses its own classifier. features: clients x images x 512."""
    scale, shift, weight1, bias1, weight2, bias2 = params
    x = F.layer_norm(features, (features.shape[-1],))
    x = x * scale.unsqueeze(1) + shift.unsqueeze(1)
    x = torch.bmm(x, weight1.transpose(1, 2)) + bias1.unsqueeze(1)
    x = F.gelu(x)
    return torch.bmm(x, weight2.transpose(1, 2)) + bias2.unsqueeze(1)


def one_copy_per_client(params, n_clients):
    """Copy one model for every client, so that each client starts from the global model."""
    return [param.unsqueeze(0).repeat(n_clients, *[1] * param.dim()) for param in params]


def train_together(params, features, labels, batches, learning_rates, weight_decay,
                   multipliers=None, margins=None):
    """Train the classifiers of all clients at the same time with plain SGD.

    params          the starting models, one copy per model: first all clients of run 1,
                    then all clients of run 2, and so on
    batches         steps x models x batch size, with -1 for empty places
    learning_rates  one number per model
    multipliers     models x classes; each image's loss is multiplied by it
    margins         models x classes; subtracted from the class scores (FedLC)
    """
    n_steps = len(batches)
    batches = torch.from_numpy(batches).to(labels.device)      # one trip to the GPU per round
    filled = batches >= 0
    images_in_batch = filled.sum(dim=2)
    still_training = images_in_batch > 0                       # False once a client is finished
    batches = batches.clamp(min=0)

    params = [param.clone().requires_grad_() for param in params]
    for step in range(n_steps):
        targets = labels[batches[step]]
        scores = classifier_scores(params, features[batches[step]])
        if margins is not None:
            scores = scores - margins.unsqueeze(1)
        losses = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
        losses = losses.view_as(targets)
        if multipliers is not None:
            losses = losses * multipliers.gather(1, targets)
        # Divide by the number of images, not by the sum of the multipliers.
        client_losses = (losses * filled[step]).sum(dim=1) / images_in_batch[step].clamp(min=1)
        # Adding up the separate losses gives each client exactly its own gradient.
        gradients = torch.autograd.grad(client_losses.sum(), params)
        with torch.no_grad():
            # A rate of 0 keeps finished clients unchanged, also by weight decay.
            rates = learning_rates * still_training[step]
            for param, gradient in zip(params, gradients):
                rate = rates.view(-1, *[1] * (param.dim() - 1))
                param -= rate * (gradient + weight_decay * param)
    return [param.detach() for param in params]


def train_one_by_one(model, global_params, inputs, labels, batches, learning_rate, weight_decay):
    """Train the clients one after another with ordinary PyTorch. Used for the small CNN."""
    images_in_batch = (batches >= 0).sum(axis=2)
    batches = torch.from_numpy(batches).to(labels.device)
    trained = []
    model.train()
    for client in range(batches.shape[1]):
        set_params(model, global_params)
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                    weight_decay=weight_decay)
        for step, n_images in enumerate(images_in_batch[:, client]):
            if n_images == 0:
                break
            batch = batches[step, client, :n_images]
            optimizer.zero_grad()
            F.cross_entropy(model(inputs[batch]), labels[batch]).backward()
            optimizer.step()
        trained.append(get_params(model))
    return [torch.stack(copies) for copies in zip(*trained)]


# ---------------------------------------------------------------------------
# Combining the client models
# ---------------------------------------------------------------------------

def weighted_sum(weights, arrays):
    """Add up the clients' arrays, each multiplied by the client's weight."""
    return torch.tensordot(weights, arrays, dims=1)


class Server:
    """Combines the client models once per round. Remembers m and v for FedAdam."""

    def __init__(self, settings, params):
        self.algorithm = settings["algorithm"]
        self.server_rate = settings["algorithm_setting"]
        self.m = [torch.zeros_like(param) for param in params]
        self.v = [torch.zeros_like(param) for param in params]

    def combine(self, global_params, client_params, weights, steps):
        """weights and steps are NumPy arrays with one number per picked client."""
        device = global_params[0].device
        w = torch.tensor(weights, dtype=torch.float32, device=device)
        if self.algorithm == "FedNova":
            # sum(w * s) * sum(w * d / s)
            w = torch.tensor((weights * steps).sum() * weights / steps,
                             dtype=torch.float32, device=device)
        changes = [weighted_sum(w, clients - old.unsqueeze(0))
                   for clients, old in zip(client_params, global_params)]
        if self.algorithm == "FedAdam":
            changes = self.fedadam(changes)
        return [old + change for old, change in zip(global_params, changes)]

    def fedadam(self, changes):
        self.m = [0.9 * m + 0.1 * change for m, change in zip(self.m, changes)]
        self.v = [0.99 * v + 0.01 * change ** 2 for v, change in zip(self.v, changes)]
        return [self.server_rate * m / (v.sqrt() + 0.001) for m, v in zip(self.m, self.v)]


# ---------------------------------------------------------------------------
# Checking the model
# ---------------------------------------------------------------------------

@torch.no_grad()
def count_guesses(model, inputs, labels, rows, n_classes):
    """Confusion matrix: rows are the true classes, columns the predicted classes.

    Also says whether all class scores are normal numbers.
    """
    model.eval()
    counts = torch.zeros(n_classes * n_classes, dtype=torch.int64, device=labels.device)
    all_normal = torch.ones((), dtype=torch.bool, device=labels.device)
    for part in rows.split(2000):
        scores = model(inputs[part])
        all_normal &= torch.isfinite(scores).all()
        counts += torch.bincount(labels[part] * n_classes + scores.argmax(dim=1),
                                 minlength=n_classes * n_classes)
    return counts.view(n_classes, n_classes).cpu().numpy(), bool(all_normal)


# ---------------------------------------------------------------------------
# One full run
# ---------------------------------------------------------------------------

def rounds_with_checks(rounds, check_every):
    """Check every few rounds and always after the last round."""
    return [number for number in range(1, rounds + 1)
            if number % check_every == 0 or number == rounds]


def scored_checks(check_rounds):
    """The checks that make the early score and the final score.

    The final score uses the last three checks. The early score uses the last three checks
    of the first quarter of the training. Both are fixed before training starts, so the
    best round is never picked.
    """
    quarter = max(check_rounds[-1] // 4, check_rounds[0])
    early = [number for number in check_rounds if number <= quarter][-3:]
    return early, check_rounds[-3:]


# Runs that agree on all of these get exactly the same batches.
BATCH_SETTINGS = (*SPLIT_SETTINGS, "local_kind", "local_amount", "batch_size",
                  "clients_per_round", "picking")


def batch_key(settings):
    return tuple(settings[name] for name in BATCH_SETTINGS)


def join_batches(batches_per_run):
    """Put the batches of several runs next to each other: steps x models x batch size."""
    n_steps = max(len(batches) for batches in batches_per_run)
    # Runs with fewer steps get empty batches at the end, which change nothing.
    longer = [np.pad(batches, ((0, n_steps - len(batches)), (0, 0), (0, 0)), constant_values=-1)
              for batches in batches_per_run]
    return np.concatenate(longer, axis=1)


def numbers_per_model(tables, clients_per_run, neutral, n_classes, device):
    """Stack the rows of all picked clients of all runs. None if no run needs such numbers.

    tables holds one table per run (clients x classes), or None for runs without one.
    """
    if all(table is None for table in tables):
        return None
    rows = [np.full((len(clients), n_classes), neutral) if table is None else table[clients]
            for table, clients in zip(tables, clients_per_run)]
    return torch.tensor(np.concatenate(rows), dtype=torch.float32, device=device)


def train_group(runs, data, run_splits, quick=False, on_check=None):
    """Train and score several runs side by side.

    runs is a list of settings and run_splits holds the split of each run. All runs must have
    the same dataset, model, number of rounds and weight decay. Returns one dictionary per
    run, with its results, its curve and its test matrices.
    """
    started = time.time()
    shared = runs[0]
    rounds = QUICK_ROUNDS if quick else shared["rounds"]
    max_steps = QUICK_MAX_STEPS if quick else None
    check_rounds = rounds_with_checks(rounds, 1 if quick else CHECK_EVERY)
    early_checks, final_checks = scored_checks(check_rounds)

    device = data.label_rows.device
    is_cnn = shared["model"] == "Small CNN"
    if is_cnn and len(runs) > 1:
        raise ValueError("The small CNN trains one run at a time.")
    inputs = data.image_rows if is_cnn else data.features
    labels = data.label_rows
    # A quick test scores every tenth image only, which is enough to go through all the code.
    keep = slice(None, None, 10 if quick else 1)
    validation_rows = torch.from_numpy(data.rows(data.validation_ids[keep])).to(device)
    test_rows = torch.from_numpy(data.rows(data.test_ids[keep])).to(device)

    keys = [batch_key(settings) for settings in runs]
    client_rows = {key: [data.rows(images) for images in split["images"]]
                   for key, split in zip(keys, run_splits)}
    model = starting_model(shared, data.n_classes).to(device)
    global_params = [get_params(starting_model(settings, data.n_classes).to(device))
                     for settings in runs]
    servers = [Server(settings, params) for settings, params in zip(runs, global_params)]
    multipliers = [influence.multipliers_per_client(settings, split["table"])
                   for settings, split in zip(runs, run_splits)]
    margins = [influence.fedlc_margins(settings, split["table"])
               for settings, split in zip(runs, run_splits)]
    n_picked = [settings["clients_per_round"] for settings in runs]
    rates = torch.tensor(np.repeat([settings["learning_rate"] for settings in runs], n_picked),
                         dtype=torch.float32, device=device)

    curves, diverged = [[] for _ in runs], [False for _ in runs]
    test_matrices = [{} for _ in runs]
    for round_number in range(1, rounds + 1):
        plans = {}
        for key, settings in zip(keys, runs):
            if key not in plans:
                clients = influence.pick_clients(settings, round_number)
                plans[key] = clients, *make_round_batches(settings, client_rows[key], clients,
                                                          round_number, max_steps)
        if is_cnn:
            client_params = [train_one_by_one(model, global_params[0], inputs, labels,
                                              plans[keys[0]][1], shared["learning_rate"],
                                              shared["weight_decay"])]
        else:
            picked = [plans[key][0] for key in keys]
            starts = [one_copy_per_client(params, count)
                      for params, count in zip(global_params, n_picked)]
            trained = train_together(
                [torch.cat(copies) for copies in zip(*starts)], inputs, labels,
                join_batches([plans[key][1] for key in keys]), rates, shared["weight_decay"],
                numbers_per_model(multipliers, picked, 1.0, data.n_classes, device),
                numbers_per_model(margins, picked, 0.0, data.n_classes, device))
            client_params = list(zip(*[param.split(n_picked) for param in trained]))
        for number, settings in enumerate(runs):
            clients, _, steps = plans[keys[number]]
            weights = influence.weights_of_run(settings, run_splits[number]["table"][clients])
            global_params[number] = servers[number].combine(
                global_params[number], client_params[number], weights, steps)

        if round_number in check_rounds:
            for number, (settings, split) in enumerate(zip(runs, run_splits)):
                set_params(model, global_params[number])
                matrix, all_normal = count_guesses(model, inputs, labels, validation_rows,
                                                   data.n_classes)
                diverged[number] = diverged[number] or not all_normal
                scores = scoring.scores_from_matrix(matrix, split["heads"], split["tails"])
                curves[number].append({"round": round_number, **scores})
                # Trial and tuning runs never get a test score.
                if settings["scored_on"] == "test" and round_number in early_checks + final_checks:
                    test_matrices[number][round_number] = count_guesses(
                        model, inputs, labels, test_rows, data.n_classes)[0]
            if on_check is not None:
                on_check(round_number, rounds, [curve[-1] for curve in curves])

    outputs = []
    for number, split in enumerate(run_splits):
        results = scoring.final_scores(curves[number], test_matrices[number], early_checks,
                                       final_checks, split["heads"], split["tails"])
        results.update(diverged=diverged[number], rounds_trained=rounds, runs_together=len(runs),
                       seconds=(time.time() - started) / len(runs))
        outputs.append({"results": results, "curve": curves[number],
                        "test_matrices": list(test_matrices[number].values())})
    return outputs
