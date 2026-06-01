"""Central configuration for the driving-event detection pipeline.

All paths are relative to the ``data/`` directory (see ``data_prep.py``).
"""

# --- Data locations -----------------------------------------------------------
DATA_FOLDER = "ios_raw_dataset"                       # training trips (*.json)
TEST_DATA_FOLDER = "ios_raw_dataset/testing_data"     # held-out trips (*.json)

PROCESSED_DATA_SAVE_NAME = "processed_driving_data.csv"
PROCESSED_TEST_DATA_SAVE_NAME = "processed_driving_test_data.csv"

# --- Windowing ----------------------------------------------------------------
WINDOW_SIZE_SEC = 3.0   # length of each feature window
STRIDE_SEC = 1.0        # hop between consecutive windows

# --- Signal processing --------------------------------------------------------
# Gravity is estimated as a slow rolling mean of the accelerometer and removed
# so that sustained braking/acceleration (a ~3 s offset) is preserved while the
# arbitrary phone orientation (a much slower offset) is cancelled out.
GRAVITY_SEC = 5.0       # rolling window used to estimate the gravity vector

# A window is labelled with an event only if the event covers at least this much
# of the window; otherwise the window is "Normal". Resolves overlapping events
# by preferring the shortest (most specific) event that covers the window centre.
MIN_EVENT_COVERAGE = 0.30

# Effective event extent, clamped to [MIN, MAX] seconds. The floor guarantees even
# sub-second events yield at least one labelled window; the (generous) cap only
# trims the few absurd >60 s events. Grouped-by-trip cross-validation showed that
# keeping the full extent beats a tight cap here — the minority classes are
# data-starved, so every labelled window helps more than tighter label precision.
MIN_EVENT_SEC = 1.0
MAX_EVENT_SEC = 60.0
