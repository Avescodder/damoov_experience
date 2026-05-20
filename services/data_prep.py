import pandas as pd
import json
import glob
import os

def normalize_tick(tick):
    if tick == 0: return 0
    if tick < 1e11: 
        return tick * 1000.0
    return tick

def parse_driving_data(dataset_path, file_save_name, window_size_sec, stride_sec):
    full_path = os.path.join(f"data/{dataset_path}", "") 
    if not os.path.exists(full_path):
        print(f"Error: The path {full_path} does not exist.")
        return False

    file_pattern = os.path.join(full_path, "*.json")
    files = glob.glob(file_pattern)
    
    if not files:
        print(f"Error: No JSON files found in {full_path}")
        return False

    all_windows_features = []

    for file_path in files:
        try:
            file_name = os.path.basename(file_path)
            trip_id = file_name.replace(".json", "")

            with open(file_path, 'r') as f:
                data = json.load(f)
                raw_track_data = data.get("RawTrackData", {})
                
                events = raw_track_data.get("HFOutputEvents", [])
                event_intervals = []
                for ev in events:
                    start = normalize_tick(ev.get("TimeStart", 0))
                    duration = ev.get("Duration", 0)
                    etype = ev.get("Type", "Normal")
                    
                    label = 0
                    if etype == "Braking": label = 1
                    elif etype == "Acceleration": label = 2
                    elif etype == "Cornering": label = 3
                    
                    event_intervals.append({
                        "start": start,
                        "end": start + duration,
                        "label": label
                    })

                raw_sensor_points = []

                sources = [
                    raw_track_data.get("AutobiographyPoints", []),
                    data.get("HFInputData", [])
                ]
                
                for source in sources:
                    for p in source:
                        if "OutputPoint" in p: 
                            out = p.get("OutputPoint", {})
                            tick = p.get("InputData", {}).get("TickTimestamp", 0)
                        else: 
                            out = p
                            tick = p.get("TimestampMs", 0)
                        
                        raw_sensor_points.append({
                            "tick": normalize_tick(tick),
                            "accel": out.get("Acceleration", out.get("AccelerationX", 0)),
                            "lat": out.get("Lateral", out.get("AccelerationY", 0)),
                            "speed": out.get("MidSpeed", out.get("Speed", 0)),
                            "gyro": out.get("GyroscopeZ", out.get("GyroZ", 0))
                        })

                if not raw_sensor_points: continue
                
                df_trip = pd.DataFrame(raw_sensor_points).sort_values("tick")
                df_trip = df_trip[df_trip['tick'].diff() > 0].reset_index(drop=True)

                def assign_label(tick):
                    for ev in event_intervals:
                        if ev["start"] <= tick <= ev["end"]:
                            return ev["label"]
                    return 0
                
                df_trip['target_label'] = df_trip['tick'].apply(assign_label)

                time_diffs = df_trip['tick'].diff().dropna()
                avg_diff = time_diffs.mean()
                if avg_diff == 0: continue
                
                actual_diff_sec = avg_diff / 1000.0
                hz = 1.0 / actual_diff_sec
                points_per_window = max(1, int(window_size_sec * hz))
                stride = max(1, int(stride_sec * hz))

                if len(df_trip) < points_per_window: continue

                for start in range(0, len(df_trip) - points_per_window, stride):
                    end = start + points_per_window
                    window = df_trip.iloc[start:end]
                    
                    all_windows_features.append({
                        "trip_id": trip_id,
                        "accel_mean": window["accel"].mean(),
                        "accel_max": window["accel"].max(),
                        "accel_min": window["accel"].min(),
                        "accel_std": window["accel"].std(),
                        "lat_mean": window["lat"].mean(),
                        "lat_max": abs(window["lat"]).max(),
                        "lat_std": window["lat"].std(),
                        "speed_mean": window["speed"].mean(),
                        "speed_delta": window["speed"].iloc[-1] - window["speed"].iloc[0],
                        "gyro_mean": window["gyro"].mean(),
                        "gyro_max": abs(window["gyro"]).max(),
                        "target_label": window["target_label"].mode()[0] if not window["target_label"].mode().empty else 0
                    })

        except Exception as e:
            print(f"Skipping file {file_path} due to error: {e}")
            continue

    if not all_windows_features:
        print("Error: No windows were generated.")
        return False

    final_df = pd.DataFrame(all_windows_features)
    os.makedirs("data/csv", exist_ok=True)
    final_df.to_csv(f"data/csv/{file_save_name}", index=False)
    
    print("\nLabel Distribution in Windows:")
    print(final_df['target_label'].value_counts().sort_index())
    return True
