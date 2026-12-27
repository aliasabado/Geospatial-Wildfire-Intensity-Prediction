import pandas as pd
import glob
import os

# HARDCODED FOLDER PATH
WILDFIRE_PATH = r'C:\Users\alias\Documents\Code\Projects\Wildfire Risk\Wildfire-Risk-Prediction\datasets\NASA'
WEATHER_PATH = r'C:\Users\alias\Documents\Code\Projects\Wildfire Risk\Wildfire-Risk-Prediction\datasets\weather\daily'
OUTPUT_PATH = r'C:\Users\alias\Documents\Code\Projects\Wildfire Risk\Wildfire-Risk-Prediction\datasets\output'

# combine all NASA wildfire files
file_pattern = os.path.join(WILDFIRE_PATH, "*.csv")
csv_files = glob.glob(file_pattern)

if csv_files:
    print(f"Found {len(csv_files)} CSV files. Combining Wildfire Data...")
    
    df_list = [pd.read_csv(file) for file in csv_files]
    wildfire_df = pd.concat(df_list, ignore_index=True)

    output_file = os.path.join(OUTPUT_PATH, "wildfire_data.csv")
    wildfire_df.to_csv(output_file, index=False)
else:
    print("No CSV files found in the specified folder.")


# combine all BC Weather data
file_pattern = os.path.join(WEATHER_PATH, "*.csv")
csv_files = glob.glob(file_pattern)

if csv_files:
    print(f"Found {len(csv_files)} CSV files. Combining Weather Data...")
    
    df_list = [pd.read_csv(file) for file in csv_files]
    weather_df = pd.concat(df_list, ignore_index=True)

    output_file = os.path.join(OUTPUT_PATH, "weather_data.csv")
    weather_df.to_csv(output_file, index=False)
else:
    print("No CSV files found in the specified folder.")