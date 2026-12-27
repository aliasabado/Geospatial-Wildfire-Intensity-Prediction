import numpy as np
import pandas as pd
import os
from sklearn.neighbors import BallTree


OUTPUT_PATH = r'C:\Users\alias\Documents\Code\Projects\Wildfire Risk\Wildfire-Risk-Prediction\datasets\output'

wildfire_bc = pd.read_csv('datasets/output/wildfires_bc.csv')
weather_bc = pd.read_csv('datasets/output/weather_data.csv', dtype={'CLIMATE_IDENTIFIER': 'string'})
weather_bc = weather_bc.rename(columns={'x': 'LONGITUDE', 'y': 'LATITUDE'})

weather_bc = weather_bc.dropna(
    subset=['LONGITUDE', 'LATITUDE', 'CLIMATE_IDENTIFIER']
).copy()

##################################### NEAREST WEATHER STATION #####################################

# Create one row per weather station
stations = (
    weather_bc[
        ["CLIMATE_IDENTIFIER", "LATITUDE", "LONGITUDE"]
    ]
    .drop_duplicates()
    .reset_index(drop=True)
)
# Build a tree using latitude and longitude in radians
station_coords = np.radians(
    stations[["LATITUDE", "LONGITUDE"]].to_numpy()
)

fire_coords = np.radians(
    wildfire_bc[["latitude", "longitude"]].to_numpy()
)

tree = BallTree(station_coords, metric="haversine")

# Find the nearest station for each fire
distances, indices = tree.query(fire_coords, k=1)

wildfire_bc["CLIMATE_IDENTIFIER"] = (
    stations.iloc[indices.ravel()]["CLIMATE_IDENTIFIER"]
    .to_numpy()
)

# Convert distance from radians to kilometres
wildfire_bc["station_distance_km"] = (
    distances.ravel() * 6371
)

# Merge both datasets
weather_bc['LOCAL_DATE'] = pd.to_datetime(weather_bc['LOCAL_DATE']).dt.date
wildfire_bc['acq_date'] = pd.to_datetime(wildfire_bc['acq_date']).dt.date


##################################### MERGE WEATHER TO WILDFIRE #####################################
# contains entire columns from both datasets
# may eventually exclude rows where the distance is > 50km
# some dates unmatched because a closest station did not exist yet at the wildfire acquisition date
# - have to decide wether to exclude these rows or take the second closest station. if latter, i will have to modify closest station and merging rule

"""
merged_df = wildfire_bc.merge(
    weather_bc,
    left_on=["CLIMATE_IDENTIFIER", "acq_date"],
    right_on=["CLIMATE_IDENTIFIER", "LOCAL_DATE"],
    how="left",
    suffixes=("_fire", "_weather")
)

#print(merged_df.shape)
#print(merged_df["station_distance_km"].describe())
merged_df[merged_df["LOCAL_DATE"].isna()] # some dates unmatched because this station did not exist yet at the wildfire date
"""

##################################### MERGE WILDFIRE TO WEATHER #####################################
# used to predict if a wildfire will occur based on weather.
# has a binary column if a fire occured


fires_bc = wildfire_bc[['CLIMATE_IDENTIFIER', 'acq_date', 'station_distance_km']]
fires_bc = fires_bc[fires_bc['station_distance_km'] <= 50]
merged_df = weather_bc.merge(
    fires_bc,
    left_on=["CLIMATE_IDENTIFIER", "LOCAL_DATE"],
    right_on=["CLIMATE_IDENTIFIER", "acq_date"],
    how="left"
)
merged_df["fire_occurred"] = (
    merged_df["acq_date"].notna().astype(int)
)

print(merged_df['station_distance_km'].describe())
print(merged_df['fire_occurred'].sum())
print(len(merged_df))

output_file = os.path.join(OUTPUT_PATH, "binary_wildfire_occurence.csv")
merged_df.to_csv(output_file, index=False)
# NEXT STEPS: decide on which prediction model to do and choose dataset