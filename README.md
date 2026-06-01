# Driving-Event Detection from Phone Telemetry

Detect **braking**, **acceleration** and **cornering** events from raw iOS phone
sensor data (accelerometer, gyroscope, GPS). Each trip is classified window-by-window
into one of four classes: `Normal`, `Braking`, `Acceleration`, `Cornering`.

## Quick start

```bash
uv sync                 # install dependencies (or: pip install -e .)
uv run main.py          # build features -> train -> evaluate
```

`main.py` runs the whole pipeline:

1. **Feature extraction** — every trip JSON under `data/ios_raw_dataset/` (and
   `…/testing_data/`) is turned into a windowed feature table in `data/csv/`.
2. **Training** — a `StandardScaler → RandomForest` pipeline (with SMOTE to counter
   class imbalance) is trained and saved to `models/`.
3. **Evaluation** — metrics + plots (`outputs/confusion_matrix.png`,
   `outputs/sample_confidences.png`) on the held-out test trips.

## Data

Each JSON is one trip. The payload lives under `RawTrackData`:

| Field | What it is | Used for |
|---|---|---|
| `HFInputData` | ~66 Hz raw stream: `AccelerationX/Y/Z`, `GyroX/Y/Z`, `Speed`, `TimestampMs` | **sensor signal** (primary) |
| `AutobiographyPoints` | ~1 Hz processed points | fallback signal |
| `HFOutputEvents` | detected events: `Type`, `TimeStart`, `PureDuration` | **labels** |

> ⚠️ The processed `OutputPoint` fields (`Acceleration`, `Lateral`, `GyroscopeZ`, …)
> are **zeroed out** in this dataset, so the pipeline works from the raw
> `AccelerationX/Y/Z` and `GyroX/Y/Z` axes instead.

## How it works (`services/data_prep.py`)

- **Sensor stream**: read the 66 Hz `HFInputData`, sort by time, drop non-monotonic
  ticks, and interpolate invalid GPS speeds (`-1`).
- **Gravity removal**: the accelerometer includes gravity (|a| ≈ 9.8) at an arbitrary
  phone orientation. Gravity is estimated as a slow rolling mean per axis and
  subtracted, leaving the *dynamic* acceleration while preserving a sustained ~3 s
  braking/acceleration offset.
- **Windowing**: 3 s windows, 1 s stride → 15 features per window
  (speed statistics + regression slope, dynamic-acceleration magnitude & per-axis
  spread, gyroscope magnitude).
- **Labelling**: each window is tagged with the `HFOutputEvent` that covers it most
  (≥ 30 %), breaking ties toward the shortest/most-specific event. `PureDuration`
  is used (not `Duration`, which bundles ±20 s of context) with a 1 s floor.

All tunables live in `config.py`.

## Results (held-out test trips)

| Metric | This model | Notes |
|---|---|---|
| Balanced accuracy | **0.47** | mean per-class recall |
| Macro F1 | **0.41** | unweighted mean F1 |

Plain accuracy (~0.90) is **not** a meaningful target here — 95 % of windows are
`Normal`, so always guessing `Normal` already scores ~0.95 while detecting nothing.
Balanced accuracy and macro-F1 are the metrics that reflect the actual task.

Settings (label extent, imbalance strategy) were chosen by **grouped, by-trip
cross-validation** on the training trips, so the reported test scores are not tuned
on the test set (CV macro-F1 ≈ 0.40 ≈ test macro-F1 0.41).

## Known limitations

The achievable accuracy is capped by the data itself, not the pipeline:

- **Single driver / device** — train and test trips share one user, so the model
  may not generalise to other drivers.
- **Mostly very-low-speed driving** (median ≈ 6 km/h) — at near-stop speeds, GPS
  cannot reliably tell braking from acceleration.
- **No vehicle-frame orientation** — the processed longitudinal/lateral channels are
  zeroed, so braking vs. acceleration must be inferred from coarse GPS speed; they
  are the hardest pair to separate.
- **Weak, overlapping labels** — events frequently overlap in time and have
  unreliable durations.

Event-vs-`Normal` separation is strong; distinguishing *which* event type is the
hard part, for the reasons above.

## Project layout

```
config.py              # all tunable parameters
main.py                # pipeline entry point
services/
  data_prep.py         # JSON -> windowed feature CSV (+ feature/label schema)
  model_trainer.py     # train / save / load / predict
utils/
  metrics.py           # classification report, confusion matrix, confidence plots
data/
  ios_raw_dataset/     # training trips (*.json), testing_data/ for held-out trips
  csv/                 # generated feature tables
models/                # saved model (.joblib)
outputs/               # evaluation plots
```
