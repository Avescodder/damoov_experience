import json
import os
import glob

def enrich_jsons_with_labels(input_folder):
    # Define Thresholds
    BRAKE_THRESH = -2.5      # m/s^2
    ACCEL_THRESH = 2.0       # m/s^2
    LATERAL_THRESH = 1.5      # m/s^2
    GYRO_THRESH = 0.5         # rad/s
    MIN_SPEED = 1.0          # m/s

    json_files = glob.glob(os.path.join(f"data/{input_folder}", "*.json"))
    print(f"Processing {len(json_files)} files...")

    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            points = data.get("RawTrackData", {}).get("AutobiographyPoints", [])
            
            for p in points:
                out = p.get("OutputPoint", {})
                
                # Extract metrics
                accel_long = out.get("Acceleration", 0)
                lateral = out.get("Lateral", 0)
                speed = out.get("MidSpeed", 0)
                gyro_z = out.get("GyroscopeZ", 0)
                
                # Labeling Logic
                label = 0  # Normal
                if speed > MIN_SPEED:
                    if accel_long < BRAKE_THRESH:
                        label = 1  # Braking
                    elif accel_long > ACCEL_THRESH:
                        label = 2  # Acceleration
                    elif abs(lateral) > LATERAL_THRESH or abs(gyro_z) > GYRO_THRESH:
                        label = 3  # Cornering
                
                # Add the new field to the OutputPoint object
                out["event_label"] = label
            
            # Overwrite the original file with the updated JSON
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            print(f"Error updating {file_path}: {e}")

    print("All JSON files have been updated with 'event_label'.")
