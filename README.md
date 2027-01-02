# When and why uniform averaging helps rare classes

This repo holds the code for a study of federated learning. In federated learning, several
participants ("clients") train on their own private images, and a server combines their models.

The study compares two ways of combining:

- **Weighted averaging** gives clients with more images more say.
- **Uniform averaging** gives every client the same say.

The question: when does weighting clients by their number of images hurt rare classes, and why?

**The study is finished.** All runs are done, their results are in `results`, and the figures and tables for the
paper are in `paper`.

---

## Main results

Rare classes are called "tail" classes and common ones "head" classes. **Tail F1** is the score for the rare
classes. **Gain** is the uniform score minus the weighted score, in points. Square brackets show the 95%
confidence interval.

**Uniform averaging helps when small clients hold the rare classes, and not when large clients hold them.**

![Gain of uniform averaging in the four scenarios](paper/figures/F04_main_gains.png)

### The three predictions

| Prediction | Result | Verdict |
| --- | --- | --- |
| 1. Uniform wins when it gives rare classes more influence ("tail share") | Right in 28 of 30 random splits, correlation 0.86 | Supported |
| 2. This influence is the main reason for the gain | It explains 73% of the gain (8 local steps, average of two scenarios). It is larger than the other part by 2.3 points [1.8, 2.7] | Supported |
| 3. Clients that specialize add a second effect, which grows with more local training | It grows by 1.03 points [0.48, 1.58]. At least 1 point was needed | Supported, but only just |

![The change in tail share predicts the winner](paper/figures/F12_tail_share_predicts.png)

### When the gain is small or large

All rows are for the scenario **Strong Focus**, where small clients hold most of the rare images. The default is
EuroSAT with large clients 8 times bigger than small ones, 80% of the rare images on small clients, 15 times
fewer images for rare classes, and 400 rounds.

| Setting | Gain in tail F1 |
| --- | --- |
| Default, one epoch of local training | 3.7 [3.1, 4.4] |
| Default, after only 100 rounds | 9.0 [7.3, 10.7] |
| Rare classes have 100 times fewer images | 9.3 [7.6, 11.0] |
| All rare images on small clients | 6.0 [5.2, 6.8] |
| CIFAR-10 | 4.9 [4.4, 5.4] |
| CIFAR-100 | 10.6 [9.7, 11.6] |
| EMNIST Balanced | 12.5 [11.8, 13.3] |
| Small network trained from scratch (4 seeds, still improving at the end) | 33.9 [30.1, 37.7] |

- **The cost is small:** common classes lose about 0.3 points in the default setting.
- **It repairs the damage:** on all four datasets, uniform averaging scores within about 1 point of a model
  trained on all data in one place. Weighted averaging scores 3.5 to 13.4 points lower.
- **It can also hurt:** when large clients hold all rare images, uniform averaging loses up to 1 point, and
  11.6 points with the small network.
- **Other algorithms:** it also helps FedDisco, FedNova, FedAdam and a class-balanced loss. For FedLC the gain is
  not clear.

### Figures and tables for the paper

The folder `paper` holds 39 figures and 25 tables. GitHub cannot show the overview page, so download
`paper/gallery.html` and open it in a browser. More in [paper/README.md](paper/README.md).

### What was run

| Session | Runs | What happened |
| --- | --- | --- |
| A, B and C | 2,280 | All experiments |
| custom | 320 | E5 was repeated with a learning rate of 0.1, because training broke down in 19 runs at 0.3. FedAdam and FedLC got more tuning values, because their best values were at the edge of the list |

The study uses 2,432 of these 2,600 runs. The other 168 were replaced by the custom session.

---

## How to repeat the study, click by click

You only need to open **one notebook**, `run_experiments.ipynb`. It has five cells: settings, data,
training, results and download.

### Step 1. Check GitHub

The code is on <https://github.com/WissamKhaled1/Uniform-Federated-Learning>. Finished runs in `results` are
skipped, so at the moment nothing is left to run. To start from zero, first move the folders `session_A`, `session_B`, `session_C` and
`session_custom` out of `results`.

### Step 2. Do the quick tests (no GPU needed)

1. Go to <https://colab.research.google.com> and choose **File > Open notebook > GitHub**.
2. Paste the address of the repo, press Enter, and click `run_experiments.ipynb`.
3. Leave `QUICK_TEST = True` and `SESSION = "A"` in the first cell.
4. Choose **Runtime > Run all**. If Colab warns that the notebook comes from GitHub, choose
   **Run anyway**. If the browser asks to allow several downloads, choose **Allow**.
5. Wait until the last cell has finished and `quick_test.zip` has downloaded.
6. Do the same with `SESSION = "B"` and then with `SESSION = "C"`. Session B takes longest, because it
   downloads four datasets.

**What you should see:** eleven lines that start with `passed` in cell 2, a table that changes while cell
3 runs, and figures marked "QUICK TEST: numbers mean nothing" in cell 4. Cell 3 must not say that runs
have failed.

Do **not** upload `quick_test.zip` to GitHub. If anything fails, send the message to the coding agent
before you go on.

### Step 3. Run session A (account 1, about 1 h 15 min)

1. Open the notebook from GitHub as in step 2.
2. Choose **Runtime > Change runtime type > T4 GPU > Save**.
3. In the first cell set `QUICK_TEST = False` and keep `SESSION = "A"`.
4. Choose **Runtime > Run all**.
5. Keep the browser tab open, and keep the computer awake, until `session_A_results.zip` has
   downloaded. A backup zip also downloads after every experiment, and every 20 minutes during a long one.

**What you should see:** cell 1 says `GPU found: Tesla T4`. Cell 3 shows which runs are training, the
average scores of the weighted and the uniform runs, and the time left. Up to 12 runs train side by side,
so the run number jumps. After the trial run it says which learning rate E0 chose.

The times in this README are estimates. The time
left in cell 3 becomes reliable after the first few groups of runs.

### Step 4. Put the results of session A on GitHub

1. Unzip `session_A_results.zip`. You get a folder `session_A`.
2. On GitHub, open the folder `results` and choose **Add file > Upload files**.
3. Drag in the folder `session_A` and choose **Commit changes**.
4. Check that `results/session_A/chosen_settings.json` now exists on GitHub. Sessions B and C cannot
   start without it.

### Step 5. Run sessions B and C

Do steps 3 and 4 again with `SESSION = "B"` on account 2 and `SESSION = "C"` on account 3. They can run
at the same time. Session B takes about 1 h 45 min and session C about 1 h 30 min. Upload the folders
`session_B` and `session_C` into `results` as well.

In session B, E11 comes last and is the slowest part, because its small network trains one client after
another. If Colab stops before the end, upload the newest backup and run session B again (see the table
below). Finished runs are skipped.

### Step 6. Combine everything (no GPU needed)

1. Open the notebook once more. No GPU is needed.
2. Set `QUICK_TEST = False` and `SESSION = "combine"`, and choose **Runtime > Run all**.
3. You get `combined_results.zip` with all tables, all figures and `verdicts.png`, one page with the
   verdicts on the three predictions.

> **Between sessions, only the folder `results` may change, never the code.** Otherwise the sessions
> cannot be compared.

---

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `STOPPED` with a message | Do what the message says. Nothing is broken. |
| `No GPU found` | **Runtime > Change runtime type > T4 GPU > Save**, then **Run all**. |
| `chosen_settings.json is not in the GitHub repo` | Do step 4 first. |
| `could not be downloaded` | The website is busy. Wait a few minutes, then **Run all** again. |
| `Check ... failed` | Do not train. Send the message to the coding agent. |
| `Training stopped because the time limit is reached` | Normal. Let cells 4 and 5 finish, upload the results, and run the same session again later. Finished runs are skipped. |
| `E11 will not start` | The small network learned no rare classes in its trial. Send the message to the coding agent. Running it again does not help. |
| `A group of ... runs failed` | Nothing to do. The notebook tries these runs again one by one. |
| `runs have failed` | Send `errors.csv` from the zip to the coding agent. Running the session again tries them once more. |
| Colab disconnected | Unzip the newest backup zip and upload its folder into `results`, as in step 4. Then run the same session again. It continues where the backup ends. |
| No download starts | Click the folder icon on the left in Colab, open `output`, right-click the zip file and choose **Download**. |
| `errors.csv` or `runs.csv` looks strange in Excel | Do not save the file from Excel, because Excel can change the numbers. |

When you upload a session a second time, drag in the whole folder again. GitHub replaces the old files.

---

## The settings in the first cell

| Setting | Default | Meaning |
| --- | --- | --- |
| `SESSION` | `"A"` | `"A"`, `"B"`, `"C"`, `"combine"` or `"custom"` |
| `EXPERIMENTS` | `[]` | Only for `"custom"`, for example `["E1", "E5"]` |
| `SEEDS` | `None` | `None` uses the seeds of the study plan. A list replaces them |
| `ROUNDS`, `LEARNING_RATE` | `None` | `None` uses 400 rounds and the learning rate chosen by E0. A number replaces them |
| `TIME_LIMIT_HOURS` | `3.0` | Counted from the first cell |
| `QUICK_TEST` | `True` | A short test for errors |
| `CODE_VERSION` | `"main"` | Branch or commit to copy |
| `AUTO_DOWNLOAD` | `True` | Downloads zip files without asking |

For the study itself, change only `SESSION` and `QUICK_TEST`.

## The experiments

| Session | Experiment | What it changes |
| --- | --- | --- |
| A | E0 | Trial run that picks the learning rate |
| A | E1 | Four scenarios and five ways to weight the clients |
| A | E2 | 40 random splits, three times each (tests prediction 1) |
| A | E5 | Swaps the class influence of the two methods (tests prediction 2) |
| A | E3 | How unequal the clients are, and how focused the small ones |
| B | E6 | Amount of local training (tests prediction 3) |
| B | E11 | A small network trained from scratch, after a short trial |
| C | E7 | Six algorithms, after tuning two of them |
| C | E4 | How rare the tail classes are |
| C | E8 | How many clients take part in each round |
| C | E9 | Number of clients |
| C | E10 | CIFAR-10, CIFAR-100 and EMNIST |

Large clients hold 8 times as many images as small clients in every experiment, except where E3 and the
random splits say otherwise.

## The files

| File | Contents |
| --- | --- |
| `run_experiments.ipynb` | The notebook |
| `src/data.py` | Downloads, fixed validation and test split, image features |
| `src/splits.py` | Client sizes, scenarios, random splits |
| `src/influence.py` | Class shares, tail share, the swap of E5 |
| `src/training.py` | Models, local training, combining, one full run |
| `src/experiments.py` | The list of runs of every experiment and session |
| `src/scoring.py` | Scores, gains, intervals, labels, predictions |
| `src/figures.py` | Tables and figures |
| `src/checks.py` | The eleven safety checks |
| `src/session.py` | Run loop, live display, time limit, saving, zip files |
| `results/` | The uploaded result folders |
| `paper/` | Figures and tables for the paper, and the scripts that make them |
| `results/pilot/` | The results of the first version of the study. The code never reads them |

### What a result folder contains

| File | Contents |
| --- | --- |
| `runs.csv` | One row per run: all settings, tail share, final scores, scores after a quarter of the rounds (`early_...`) and time |
| `curves.csv` | Validation scores every 10 rounds |
| `confusion.npz` | Test confusion matrices by run ID: three early checks, then the last three |
| `chosen_settings.json` | The learning rate chosen by E0 (session A) |
| `chosen_tuning.json` | The choices for E7 and E11, in the folder of the session that ran them |
| `random_splits.csv` | The 40 random splits of E2 (session A) |
| `errors.csv` | Only there if a run failed |
| `figures/`, `tables/` | Figures as PNG and tables as CSV |

All scores are percentages. "Gain" is the uniform score minus the weighted score, in points.

---

## Choices I made

The study plan left these points open. In each case the code uses the simplest option.

**Data and splits**

- Rounds are counted from 1. Clients are counted from 0, large clients first.
- In the evenly mixed list, the rank of a class is its place in the shuffled class list. When two images
  get exactly the same position, head classes come first, and then the lower rank.
- When small clients share a tail class or images cannot be divided equally, the first clients get the
  extra images.
- All 40 random splits run once before the second repeat starts, in the order in which they were chosen:
  first the 15 that raise the tail share, then the 15 that lower it, then the 10 in between.

**Training and scoring**

- The batch shuffles of several epochs or steps come one after another from the same generator of that
  round and client.
- Weight decay applies to all trained numbers, including the biases, as in ordinary PyTorch SGD.
- Up to 160 client models train side by side. A pooled model counts as 13, because of its large batch.
- `seconds` in `runs.csv` is the time of the whole group divided by its number of runs.
- FedDisco with beta 1 is the method of its authors, with their recommended values (0.5 and 0.1). With
  beta 0 it starts from equal weights instead.
- In E11, one learning rate is chosen for both betas together.
- E11 finishes Strong Focus for all seeds before Tail on Large. If time runs out, the main comparison is
  complete.
- If the small network has not learned the rare classes at the end of the E11 trial, E11 does not start.
  The limit is 10% tail recall, the same as for the label "inconclusive".
- A run is also checked after its last round if that is not a multiple of 10. This only matters if you
  set `ROUNDS` yourself.
- The column `diverged` in `runs.csv` marks runs whose numbers became infinite.
- "Between -2 and +2 points" includes exactly -2 and +2.

**Choosing settings**

- If a trial or tuning run fails, the comparison uses only the conditions that every candidate value has
  finished. A tie goes to the smaller value.
- A choice that has been saved is never changed later, except when the list of values for E7 grows.
- `SEEDS` does not change the trial seeds 901 and 902 or the random splits of E2.
- `ROUNDS` replaces the default of 400 rounds. It does not change the fixed rounds of E0, E6 and the E11
  trial. If you use `ROUNDS` or `LEARNING_RATE`, use the same values in every session and in
  `"combine"`.
- E5 always uses a learning rate of 0.1, also if you set `LEARNING_RATE`.
- E7 is tuned again when values are added to its list. Finished tuning runs are reused.
- If training broke down in the main runs of E5, prediction 2 gets no verdict.
- `"custom"` with E7 or E11 also includes the tuning runs they need.

**Running**

- When a group of runs no longer fits in the time limit, training stops. It does not look for a shorter one.
- P1 counts a split when all its three repeats are finished. It gets a verdict as soon as the finished
  splits decide it, even if some of the 30 are missing. P2 and
  P3 need at least two complete seeds. The text always says how many seeds were used.
- In a quick test, E2 uses one split that raises the tail share and one that lowers it.
- A quick test marks everything it saves. The pictures in cell 2 are not marked, because they show the
  real images and the real splits.
- A quick test scores every tenth validation and test image only, to stay short without a GPU.
- `QUICK_TEST` has no effect in `"combine"`, because nothing is trained there.
- `src/__init__.py` is an extra file with one line. It makes sure that Python finds this `src` folder and
  not another one with the same name.
- Backup zips are placed in the page itself, because the normal Colab download waits until the training
  cell has finished.
