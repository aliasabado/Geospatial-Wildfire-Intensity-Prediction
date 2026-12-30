import numpy as np
import pandas as pd
import os
from sklearn.neighbors import BallTree
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_PATH = BASE_DIR / 'datasets' / 'output'

wildfire_bc = pd.read_csv('datasets/output/wildfires_bc.csv')
weather_bc = pd.read_csv('datasets/output/weather_data.csv', dtype={'CLIMATE_IDENTIFIER': 'string'})
weather_bc = weather_bc.rename(columns={'x': 'LONGITUDE', 'y': 'LATITUDE'})

weather_bc = weather_bc.dropna(
    subset=['LONGITUDE', 'LATITUDE', 'CLIMATE_IDENTIFIER']
).copy()

# Convert dates
weather_bc['LOCAL_DATE'] = pd.to_datetime(weather_bc['LOCAL_DATE']).dt.date
wildfire_bc['acq_date'] = pd.to_datetime(wildfire_bc['acq_date']).dt.date

##################################### NEAREST WEATHER STATION #####################################

# Create one row per weather station
stations = (
    weather_bc[["CLIMATE_IDENTIFIER", "LATITUDE", "LONGITUDE"]]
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
    stations.iloc[indices.ravel()]["CLIMATE_IDENTIFIER"].to_numpy()
)

# Convert distance from radians to kilometres
wildfire_bc["station_distance_km"] = distances.ravel() * 6371

# Keep detections within 50 km of their nearest station
fires_bc = wildfire_bc[
    wildfire_bc['station_distance_km'] <= 50
].copy()


##################################### PREPARE FRP PREDICTION DATA #####################################

# Merge each fire detection with its nearest station's weather record
frp_df = fires_bc.merge(
    weather_bc,
    left_on=['CLIMATE_IDENTIFIER', 'acq_date'],
    right_on=['CLIMATE_IDENTIFIER', 'LOCAL_DATE'],
    how='inner',
    suffixes=('_fire', '_weather')
)

print('FRP dataset:')
print(frp_df['frp'].describe())
print(frp_df.shape)

frp_df.to_csv(
    os.path.join(OUTPUT_PATH, 'wildfire_frp_prediction.csv'),
    index=False
)
