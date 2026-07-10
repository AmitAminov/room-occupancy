# Room Occupancy Estimation

Multiclass estimation of the number of people in a room (0–3) from a low-cost
wireless sensor network, evaluated the way a deployed system would actually be
used: **train on the past, predict the future**.

[![CI](https://github.com/amitaminov/room-occupancy/actions/workflows/ci.yml/badge.svg)](https://github.com/amitaminov/room-occupancy/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Problem

Estimating occupancy without cameras enables demand-driven HVAC and lighting
control. The [UCI Room Occupancy Estimation dataset](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)
(Singh & Chaudhari, 2018) provides 10,129 readings, sampled every ~30 seconds
over 7 recording days spread across a ~20-day calendar window (Dec 22 2017 –
Jan 11 2018), from 7 sensor nodes in a 6 m × 4.6 m room: 4 temperature,
4 light and 4 sound sensors, one CO2 sensor (value + slope) and 2 PIR motion
sensors — 16 features. The ground-truth occupancy count (0–3 people) is heavily
imbalanced: 81% of rows are an empty room.

**Context.** The study accompanying the dataset (Singh et al., 2018, cited
below) reports high occupancy-estimation accuracy across several classifiers,
but the evaluation it describes uses neither a chronological past/future
holdout nor feature normalization. That protocol gap motivates this project:
under a chronological holdout with scaled features, the best model (QDA)
reaches macro-F1 0.769 (~77%) on the held-out future window.

**[Interactive dashboard](https://amitaminov.github.io/Room-Occupancy-Machine-Learning-Estimation/Room_Occupancy/data/Room%20Occupancy%20Signal%20Dashboard.html)**
— sensor traces, model predictions and ground truth, explorable in the browser.

![Sensor traces](figures/sensor_traces.png)

*Light level against ground-truth occupancy over the first two recording days —
the sensors track the occupancy count almost step-for-step.*

## Approach

- **Chronological 75/25 split.** With 30-second sampling, a shuffled split
  places near-duplicates of every test row in the training set. Training on the
  first 75% of the timeline and testing on the final 25% removes that leakage.
  The split logic is guarded by tests (`tests/test_split.py`).
- **Macro-F1 over classes present in the test window.** All 1-person intervals
  were recorded in the first two days, so no past/future split can place class 1
  in the test window; averaging in its guaranteed-zero F1 would distort the
  metric, so macro-F1 is computed over the classes that occur in the test
  labels (0, 2 and 3 people).
- **Three classifiers, identical preprocessing** (`StandardScaler` inside each
  pipeline): Random Forest, histogram gradient boosting and quadratic
  discriminant analysis (QDA), plus a SMOTE-oversampled variant of each.

## Results

Chronological split, test window = Dec 26 2017 – Jan 11 2018 (2,532 rows).
All numbers below are from an actual run of `room-occupancy` (seed 42).

| Model                   | Macro-F1  | Accuracy | F1 (0 people) | F1 (2 people) | F1 (3 people) |
| ----------------------- | --------- | -------- | ------------- | ------------- | ------------- |
| **QDA**                 | **0.769** | 0.958    | 0.989         | 0.576         | 0.741         |
| Random Forest           | 0.544     | 0.904    | 0.961         | 0.561         | 0.110         |
| Hist. Gradient Boosting | 0.371     | 0.891    | 0.961         | 0.042         | 0.111         |

SMOTE oversampling does not rescue the tree models (Random Forest 0.548,
gradient boosting 0.431) and hurts the best model (QDA drops to 0.658).

The honest protocol shows the simple generative model transferring across
recording sessions while the tree ensembles do not: the January test session is
statistically different from the December training sessions (e.g. a 3-person
room averages 973 ppm CO2 in training but 554 ppm in the test window), so tree
ensembles built on absolute December thresholds fail to carry over, while QDA —
which models each class as a Gaussian in the scaled feature space — degrades
gracefully under the shift. The result is not an artifact of one boundary:
holding out 20%, 25% or 30% of the timeline gives QDA 0.807 / 0.769 / 0.769,
well clear of both tree ensembles at every boundary.

### Finding 1 — a shuffled split leaks near-duplicate rows and inflates macro-F1 by 21–62 points

Evaluating the same pipelines with scikit-learn's default `shuffle=True` yields
near-perfect scores of 0.977–0.996 macro-F1 for *all* models. The mechanism is
leakage: under the shuffled split the median test row lies 30 seconds — one
sampling tick — from a training row, versus ~16 days under the chronological
split, so every model is effectively interpolating between near-duplicates.
The chronological split gives the honest picture. Full measurement in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

![Split leakage](figures/split_leakage.png)

### Finding 2 — the two cheapest sensor modalities give 98% of performance, and the CO2 sensor hurts

A greedy sensor-group ablation (QDA, same chronological protocol) shows PIR
motion + light sensors alone — 6 of the 16 features — reach macro-F1 0.755 =
98.2% of the full model, while the best CO2-free subset
(PIR + light + temperature + sound) scores 0.859, *above* the full model: the
CO2 sensor's occupied-room statistics drift between sessions, so the most
expensive sensor in the node is the one that hurts. This is not a QDA quirk:
dropping the CO2 features improves all three models (+0.004 to +0.090 macro-F1).

![Sensor ablation](figures/sensor_ablation.png)

### Best model at a glance

![Model comparison](figures/model_comparison.png)

![Confusion matrix](figures/confusion_matrix_best.png)

## How to run

```bash
pip install -e ".[dev]"
room-occupancy --data data/Occupancy_Estimation.csv --smote   # metrics + figures
pytest                                                        # 22 tests
```

The analysis notebook (leakage quantification + sensor ablation) is
re-executable end to end: `jupyter nbconvert --execute notebooks/analysis.ipynb`.

## Repository layout

```
├── src/room_occupancy/     # data loading, features, models, evaluation, plotting, CLI
├── tests/                  # data schema, leakage-free split, metrics, end-to-end pipeline
├── notebooks/analysis.ipynb  # executed analysis with the two findings above
├── figures/                # publication-style PNG (300 dpi) + SVG
├── data/                   # UCI dataset (CSV, committed for reproducibility)
└── .github/workflows/      # ruff + pytest on every push
```

## Limitations

- Single room, single 20-day period; no cross-building generalisation claim.
- The chronological test window contains no 1-person intervals, so class 1 is
  only ever assessed indirectly (see Approach).
- Hyperparameters are sensible defaults, not tuned; the point of this project
  is the evaluation protocol, not leaderboard optimisation.

## Citation

Data and task from:

> A. P. Singh, V. Jain, S. Chaudhari, F. A. Kraemer, S. Werner and V. Garg,
> "Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes,"
> *2018 IEEE Globecom Workshops (GC Wkshps)*, Abu Dhabi, UAE, 2018, pp. 1–6,
> doi: [10.1109/GLOCOMW.2018.8644432](https://ieeexplore.ieee.org/document/8644432)

Dataset: Singh, A. & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset].
UCI Machine Learning Repository. <https://doi.org/10.24432/C5P605>

## License

[MIT](LICENSE)

## Tests

Run the suite with `pytest`. CI runs on every push via GitHub Actions and is currently green.

The suite checks:
- data loading and integrity
- the **shuffled-vs-chronological split** logic (the leakage guard)
- evaluation metrics and the **end-to-end pipeline**
