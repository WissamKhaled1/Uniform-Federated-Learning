# Figures and tables for the paper

Open `gallery.html` in a browser to see everything and tick what you want to use. GitHub shows this file as
code, so download it first.

- `figures/`: every figure as PDF (for LaTeX) and PNG (300 dpi, for Word)
- `tables/`: every table as LaTeX and as CSV with the exact numbers
- `make_gallery.py`: makes everything again from `results/session_*` (no training, no GPU)

All numbers come from the finished runs in `results`. Every caption in the gallery names the setting.

## Shortlist for the main paper

| File | What it shows |
| --- | --- |
| [F01](figures/F01_scenarios.png) | Who holds which images in the four scenarios |
| [F04](figures/F04_main_gains.png) | Gain of uniform averaging in the four scenarios |
| [F08](figures/F08_curves_one_epoch.png) | Scores during training |
| [F12](figures/F12_tail_share_predicts.png) | The change in tail share predicts the winner |
| [F15](figures/F15_tail_share_ranks_methods.png) | Tail share also ranks nine methods |
| [F17](figures/F17_size_and_focus_map.png) | Effect of client size and specialization |
| [F19](figures/F19_imbalance.png) | Effect of how rare the tail classes are |
| [F21](figures/F21_cause_of_the_gain.png) | Most of the gain comes from class influence |
| [F30](figures/F30_datasets.png) | Four datasets |
| [F33](figures/F33_small_cnn_curves.png) | A small network trained from scratch |
| T01, T04, T17, T22, T25 | Setup, main result, six algorithms, four datasets, three predictions |

## Good to know

The LaTeX tables need `\usepackage{booktabs,graphicx}`. Blue is always weighted averaging and
orange is always uniform averaging.
