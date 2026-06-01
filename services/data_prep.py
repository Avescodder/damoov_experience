"""Turn raw iOS telemetry trips into a windowed, labelled feature table.

Each trip is a JSON file under ``data/<folder>/``.  The relevant payload lives in
``RawTrackData``:

* ``HFInputData``      – high-frequency (~66 Hz) raw sensor stream. Primary source.
* ``AutobiographyPoints`` – ~1 Hz processed points. Used only as a fallback.
* ``HFOutputEvents``   – detected driving events (Braking / Acceleration /
                         Cornering) with a start time and duration. Label source.

The processed accelerometer fields inside ``OutputPoint`` (``Acceleration``,
``Lateral``, ``GyroscopeZ`` …) are zeroed out in this dataset, so we work from the
raw ``AccelerationX/Y/Z`` and ``GyroX/Y/Z`` axes instead, removing gravity to get
the vehicle dynamics.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

# --- Label schema (single source of truth, imported by the model & metrics) ---
EVENT_LABELS = {"Braking": 1, "Acceleration": 2, "Cornering": 3}
CLASS_NAMES = ["Normal", "Braking", "Acceleration", "Cornering"]
TARGET_COLUMN = "target_label"

FEATURE_COLUMNS = [
    # GPS speed (m/s) -----------------------------------------------------------
    "speed_mean", "speed_std", "speed_min", "speed_max",
    "speed_delta",        # speed(end) - speed(start): sign separates brake/accel
    "speed_slope",        # robust regression slope (m/s^2); GPS-noise resistant
    # dynamic (gravity-removed) acceleration magnitude --------------------------
    "linacc_mean", "linacc_std", "linacc_max",
    # per-axis dynamic acceleration spread --------------------------------------
    "ax_std", "ay_std", "az_std",
    # gyroscope magnitude (rad/s): the key signal for cornering -----------------
    "gyro_mean", "gyro_std", "gyro_max",
]

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


# ---------------------------------------------------------------------------
# Sensor stream extraction
# ---------------------------------------------------------------------------
def _stream_from_hf(hf_points):
    """Build a sensor DataFrame from the high-frequency input stream."""
    rows = {
        "t": [], "ax": [], "ay": [], "az": [],
        "gx": [], "gy": [], "gz": [], "speed": [],
    }
    for p in hf_points:
        rows["t"].append(p.get("TimestampMs", 0.0))          # already milliseconds
        rows["ax"].append(p.get("AccelerationX", 0.0))
        rows["ay"].append(p.get("AccelerationY", 0.0))
        rows["az"].append(p.get("AccelerationZ", 0.0))
        rows["gx"].append(p.get("GyroX", 0.0))
        rows["gy"].append(p.get("GyroY", 0.0))
        rows["gz"].append(p.get("GyroZ", 0.0))
        rows["speed"].append(p.get("Speed", np.nan))
    return pd.DataFrame(rows)


def _stream_from_autobiography(points):
    """Fallback stream from the ~1 Hz AutobiographyPoints (raw InputData axes)."""
    rows = {
        "t": [], "ax": [], "ay": [], "az": [],
        "gx": [], "gy": [], "gz": [], "speed": [],
    }
    for p in points:
        inp = p.get("InputData", {})
        out = p.get("OutputPoint", {})
        rows["t"].append(inp.get("TickTimestamp", 0.0) * 1000.0)  # seconds -> ms
        rows["ax"].append(inp.get("AccelerationX", 0.0))
        rows["ay"].append(inp.get("AccelerationY", 0.0))
        rows["az"].append(inp.get("AccelerationZ", 0.0))
        rows["gx"].append(inp.get("GyroX", 0.0))
        rows["gy"].append(inp.get("GyroY", 0.0))
        rows["gz"].append(inp.get("GyroZ", 0.0))
        rows["speed"].append(out.get("MidSpeed", np.nan))
    return pd.DataFrame(rows)


def _load_stream(raw_track_data):
    """Prefer the high-frequency stream; fall back to AutobiographyPoints."""
    hf = raw_track_data.get("HFInputData", [])
    if hf:
        return _stream_from_hf(hf)
    return _stream_from_autobiography(raw_track_data.get("AutobiographyPoints", []))


def _clean_stream(df):
    """Sort by time, drop non-monotonic/duplicate ticks, sanitise speed."""
    df = df.sort_values("t").reset_index(drop=True)
    df = df[df["t"].diff().fillna(1) > 0].reset_index(drop=True)  # strictly increasing

    # GPS speed uses -1 (and other negatives) as "invalid" -> interpolate.
    df.loc[df["speed"] < 0, "speed"] = np.nan
    df["speed"] = df["speed"].interpolate(limit_direction="both")
    df["speed"] = df["speed"].fillna(0.0).clip(lower=0.0)
    return df


def _add_dynamics(df, gravity_sec, dt_sec):
    """Remove gravity from the accelerometer and add magnitude channels.

    Gravity (and the arbitrary phone orientation) is estimated as a slow rolling
    mean per axis, so a sustained ~3 s braking/acceleration offset is preserved
    while the static tilt is cancelled.
    """
    grav_pts = max(1, int(round(gravity_sec / dt_sec)))
    for axis in ("ax", "ay", "az"):
        gravity = df[axis].rolling(grav_pts, center=True, min_periods=1).mean()
        df[axis] = df[axis] - gravity                      # linear (dynamic) accel

    df["linacc"] = np.sqrt(df["ax"] ** 2 + df["ay"] ** 2 + df["az"] ** 2)
    df["gyro"] = np.sqrt(df["gx"] ** 2 + df["gy"] ** 2 + df["gz"] ** 2)
    return df


# ---------------------------------------------------------------------------
# Event labelling
# ---------------------------------------------------------------------------
def _event_intervals(raw_track_data, min_event_sec, max_event_sec):
    """Return [(start_ms, end_ms, label, duration_ms)] from HFOutputEvents.

    Uses ``PureDuration`` (the tight event extent) rather than ``Duration``,
    which also covers ~20 s of leading/trailing context, then clamps it to
    [min_event_sec, max_event_sec] so labels stay on the actual manoeuvre.
    """
    lo, hi = min_event_sec * 1000.0, max_event_sec * 1000.0
    intervals = []
    for ev in raw_track_data.get("HFOutputEvents", []):
        label = EVENT_LABELS.get(ev.get("Type"))
        if label is None:
            continue
        start = ev.get("TimeStart")
        if start is None:
            continue
        dur = float(ev.get("PureDuration") or ev.get("Duration") or 0.0)
        dur = min(max(dur, lo), hi)
        intervals.append((float(start), float(start) + dur, label, dur))
    return intervals


def _label_window(w_start, w_end, intervals, min_coverage):
    """Label a window by the event covering it the most.

    Among events overlapping the window we keep those covering at least
    ``min_coverage`` of it, then pick the largest coverage, breaking ties toward
    the shortest (most specific) event. Windows with no qualifying event are
    "Normal" (0).
    """
    window_len = max(w_end - w_start, 1e-9)
    best_label, best_cov, best_dur = 0, min_coverage, np.inf
    for start, end, label, dur in intervals:
        overlap = min(w_end, end) - max(w_start, start)
        if overlap <= 0:
            continue
        cov = overlap / window_len
        if cov > best_cov or (np.isclose(cov, best_cov) and dur < best_dur):
            best_label, best_cov, best_dur = label, cov, dur
    return best_label


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _window_features(win, dt_sec):
    speed = win["speed"].to_numpy()
    # Regression slope over the window: robust signed acceleration estimate that,
    # unlike a per-sample derivative, ignores the 1 Hz GPS update steps.
    t_rel = np.arange(len(speed)) * dt_sec
    speed_slope = np.polyfit(t_rel, speed, 1)[0] if len(speed) > 1 else 0.0
    return {
        "speed_mean": speed.mean(),
        "speed_std": speed.std(),
        "speed_min": speed.min(),
        "speed_max": speed.max(),
        "speed_delta": speed[-1] - speed[0],
        "speed_slope": speed_slope,
        "linacc_mean": win["linacc"].mean(),
        "linacc_std": win["linacc"].std(),
        "linacc_max": win["linacc"].max(),
        "ax_std": win["ax"].std(),
        "ay_std": win["ay"].std(),
        "az_std": win["az"].std(),
        "gyro_mean": win["gyro"].mean(),
        "gyro_std": win["gyro"].std(),
        "gyro_max": win["gyro"].max(),
    }


def _process_trip(raw_track_data, trip_id, window_size_sec, stride_sec,
                  gravity_sec, min_coverage, min_event_sec, max_event_sec):
    df = _clean_stream(_load_stream(raw_track_data))
    if len(df) < 2:
        return []

    dt_sec = float(df["t"].diff().median()) / 1000.0
    if not np.isfinite(dt_sec) or dt_sec <= 0:
        return []

    df = _add_dynamics(df, gravity_sec, dt_sec)
    intervals = _event_intervals(raw_track_data, min_event_sec, max_event_sec)

    points_per_window = max(2, int(round(window_size_sec / dt_sec)))
    stride = max(1, int(round(stride_sec / dt_sec)))
    if len(df) < points_per_window:
        return []

    t = df["t"].to_numpy()
    rows = []
    for start in range(0, len(df) - points_per_window + 1, stride):
        end = start + points_per_window
        win = df.iloc[start:end]
        feats = _window_features(win, dt_sec)
        feats["trip_id"] = trip_id
        feats[TARGET_COLUMN] = _label_window(t[start], t[end - 1], intervals, min_coverage)
        rows.append(feats)
    return rows


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def parse_driving_data(dataset_path, file_save_name, window_size_sec, stride_sec,
                       gravity_sec=5.0, min_coverage=0.30,
                       min_event_sec=1.0, max_event_sec=4.0):
    """Parse every trip under ``data/<dataset_path>/`` into one feature CSV."""
    folder = os.path.join(DATA_ROOT, dataset_path)
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    if not files:
        print(f"Error: no JSON files found in {folder}")
        return False

    all_rows = []
    for file_path in files:
        trip_id = os.path.basename(file_path).replace(".json", "")
        try:
            with open(file_path) as f:
                raw_track_data = json.load(f).get("RawTrackData", {})
            all_rows.extend(_process_trip(
                raw_track_data, trip_id, window_size_sec, stride_sec,
                gravity_sec, min_coverage, min_event_sec, max_event_sec,
            ))
        except Exception as e:  # one corrupt trip shouldn't abort the run
            print(f"Skipping {os.path.basename(file_path)}: {e}")

    if not all_rows:
        print("Error: no windows were generated.")
        return False

    final_df = pd.DataFrame(all_rows, columns=["trip_id", *FEATURE_COLUMNS, TARGET_COLUMN])
    final_df[FEATURE_COLUMNS] = final_df[FEATURE_COLUMNS].fillna(0.0)

    os.makedirs(os.path.join(DATA_ROOT, "csv"), exist_ok=True)
    out_path = os.path.join(DATA_ROOT, "csv", file_save_name)
    final_df.to_csv(out_path, index=False)

    counts = final_df[TARGET_COLUMN].value_counts().sort_index()
    print(f"\n{file_save_name}: {len(final_df)} windows from {len(files)} trips")
    for label, count in counts.items():
        print(f"  {CLASS_NAMES[label]:<12} {count:>6}  ({count / len(final_df) * 100:4.1f}%)")
    return True
