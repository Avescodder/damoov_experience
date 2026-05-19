import pandas as pd
import json
import glob
import os

def parse_driving_data(dataset_path, file_save_name):
    full_path = os.path.join(f"data/{dataset_path}", "") 
    if not os.path.exists(full_path):
        print(f"Error: The path {full_path} does not exist.")
        return False

    file_pattern = os.path.join(full_path, "*.json")
    files = glob.glob(file_pattern)
    
    if not files:
        print(f"Error: No JSON files found in {full_path}")
        return False

    all_trips_data = []
    print(f"Found {len(files)} files. Starting parsing...")

    for file_path in files:
        try:
            file_name = os.path.basename(file_path)
            trip_id = file_name.replace(".json", "")

            with open(file_path, 'r') as f:
                data = json.load(f)
                
                points = data.get("RawTrackData", {}).get("AutobiographyPoints", [])
                
                for point in points:
                    input_data = point.get("InputData", {})
                    output_data = point.get("OutputPoint", {})
                    
                    combined_point = {
                        "trip_id": trip_id,
                        **input_data,
                        **output_data
                    }
                    all_trips_data.append(combined_point)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Skipping file {file_path} due to error: {e}")
            continue

    try:
        if not all_trips_data:
            print("Error: No valid data points were extracted from the files.")
            return False

        df = pd.DataFrame(all_trips_data)
        
        if 'TickTimestamp' in df.columns:
            df = df.sort_values(by=['trip_id', 'TickTimestamp'])
        
        os.makedirs("data/csv", exist_ok=True)
        df.to_csv(f"data/csv/{file_save_name}", index=False)

        return True

    except Exception as e:
        print(f"A critical error occurred while processing the DataFrame: {e}")
        return False