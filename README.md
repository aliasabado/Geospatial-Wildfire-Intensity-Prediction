# Geospatial Wildfire Intensity Prediction in British Columbia

A machine learning project that predicts wildfire intensity in British Columbia (BC) using NASA fire detection data and historical weather observations. A Random Forest regression model is trained to estimate Fire Radiative Power (FRP), measured in megawatts (MW), using fire characteristics, geographic coordinates, and weather conditions.

## Project Overview

This project combines NASA wildfire detection data with historical weather records from Environment and Climate Change Canada to explore relationships between weather conditions and wildfire intensity.

The main objective is to predict Fire Radiative Power (FRP) for wildfire detections in 2025 using historical data from 2020–2024.

The project includes:

- Combining individual NASA wildfire and BC weather datasets.
- Filtering NASA fire detections to British Columbia using provincial boundaries.
- Matching wildfire detections with their nearest weather stations.
- Exploring wildfire patterns and relationships between FRP and weather conditions.
- Training and evaluating Random Forest and Linear Regression models.
- Comparing actual and predicted FRP values for 2025.

## Data Sources

**NASA Fire Information for Resource Management System (FIRMS)**

Provides satellite-based fire detection records, including:

- Latitude and longitude
- Fire Radiative Power (FRP)
- Brightness and temperature measurements
- Detection date and time
- Detection confidence

**Environment and Climate Change Canada**

Provides historical daily weather observations, including:

- Mean, minimum, and maximum temperature
- Total precipitation
- Cooling and heating degree days
- Minimum relative humidity

## Project Workflow

The project is organized into four main processing and modeling scripts.

### 1. Combine Datasets (`combine_data.py`)

Combines individual CSV files from the NASA wildfire and BC weather datasets into two consolidated datasets:

- `wildfire_data.csv`
- `weather_data.csv`

### 2. Filter Wildfires to British Columbia (`bc_wildfires.py`)

Uses the British Columbia provincial boundary dataset to identify wildfire detections within BC.

- Converts wildfire coordinates into geographic points.
- Loads the BC terrestrial boundary.
- Filters fire detections that intersect the provincial boundary.
- Saves the filtered dataset as `wildfires_bc.csv`.

### 3. Preprocess Data (`preprocess_data.py`)

Combines wildfire detections with historical weather observations to prepare the dataset for FRP prediction.

- Identifies the nearest weather station to each wildfire detection using a BallTree with the Haversine distance metric.
- Assigns the nearest station to each fire detection.
- Retains detections within 50 km of a weather station.
- Matches wildfire detections with weather observations from the same station and date.
- Saves the resulting dataset as `wildfire_frp_data.csv`.

### 4. Train Models (`train_frp_model.py`)

Trains and evaluates two regression models:

**Random Forest Regressor (Main Model)**

- Uses 300 decision trees.
- Maximum tree depth of 20.
- Uses KNN imputation to handle missing feature values.
- Trains on data from 2020–2024.
- Evaluates predictions on 2025 data.
- Saves the trained model and imputer using Joblib.

**Linear Regression (Baseline Model)**

- Uses the same training and testing datasets.
- Applies StandardScaler to the imputed features.
- Provides a baseline for comparison against the Random Forest model.

Both models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

The Random Forest model is the primary model used for the final predictions and visualizations.

## Exploratory Data Analysis

Two Jupyter notebooks are used to explore the datasets and identify patterns.

### `fires_eda.ipynb`

Explores NASA wildfire detection data within British Columbia, including:

- Number of fire detections by year.
- Monthly and daily fire detection distributions.
- Geographic distribution of wildfire detections.
- Geographic distribution of FRP across different years.
- Seasonal FRP distributions.
- FRP observations over time.

### `weather_eda.ipynb`

Explores relationships between wildfire intensity and weather conditions, including:

- FRP versus temperature measurements.
- FRP versus total precipitation.
- FRP versus minimum relative humidity.
- Correlation matrix of weather variables and FRP.
- FRP distributions across different temperature, precipitation, and humidity groups.

## Prediction Visualizations (`plot_predictions.py`)

Visualizes the Random Forest model's 2025 predictions and compares them against actual FRP observations.

Three visualizations are generated:

1. **Actual Fire Points vs. Daily Predicted FRP:** Compares individual actual FRP observations against daily average predicted FRP.
2. **Daily Average Actual vs. Predicted FRP:** Compares daily average actual and predicted FRP over 2025.
3. **Geographic Distribution of Actual vs. Predicted FRP:** Displays actual and predicted fire detections on side-by-side maps, with point opacity representing FRP intensity.

## Technologies & Libraries

- **Languages:** Python
- **Data Processing:** pandas, NumPy
- **Geospatial Analysis:** GeoPandas
- **Machine Learning:** scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook

## Project Structure

```text
Wildfire-Intensity-Prediction/
│
├── datasets/
│   ├── NASA/                             
│   ├── weather/
│   │   └── daily/                      
│   └── BC_Boundary_Terrestrial.gpkg.zip   # Compressed boundary dataset
│
├── predictions/
│   └── frp_predictions.csv
│
├── graphs/
│   ├── actual_points_vs_daily_predicted_frp_2025.png
│   ├── daily_average_actual_vs_predicted_frp_2025.png
│   └── actual_vs_predicted_frp_map_2025.png
│
├── README.md
├── combine_data.py
├── bc_wildfires.py
├── preprocess_data.py
├── train_frp_model.py
├── plot_predictions.py
├── fires_eda.ipynb
└── weather_eda.ipynb
```

**Note:** The `datasets/output/` and `models/` directories are excluded from GitHub because their contents are too large. The BC boundary dataset is included as a compressed ZIP file (`BC_Boundary_Terrestrial.gpkg.zip`) to reduce repository size. This should be extracted before running the project.

## Running the Project

Install the required Python libraries:

```bash
pip install pandas numpy geopandas scikit-learn matplotlib seaborn joblib
```

Run the scripts in the following order:

```bash
python combine_data.py
python bc_wildfires.py
python preprocess_data.py
python train_frp_model.py
python plot_predictions.py
```

The exploratory data analysis notebooks can be run separately after the relevant datasets have been generated.

## Analysis

The feature importance results and `weather_eda.ipynb` show that FRP has relatively low correlation with the selected weather features. To further investigate this, I trained two separate models to predict FRP: one using only weather features and another using only fire-related features.

The comparison produced the following results on the 2025 test data:

- **Fire features:** R² = 0.92
- **Weather features:** R² = 0.007

The results show that fire-related features provide substantially more predictive information for estimating FRP than weather features alone. The weather-only model achieved an R² of just 0.007, indicating that it explained very little of the variation in FRP. This result remained consistent even when the maximum distance between fire detections and their nearest weather stations was reduced, suggesting that station proximity was not the main limitation of the weather-only model.

Overall, satellite-observed fire characteristics, such as brightness and temperature, are the primary predictors of FRP in this dataset. Since these features are closely related to the FRP measurement itself, the model is better suited to estimating fire intensity from satellite observations than forecasting intensity using weather conditions alone.