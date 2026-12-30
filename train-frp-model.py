import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import KNNImputer

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('datasets/output/wildfire_frp_prediction.csv')

data['LOCAL_DATE'] = pd.to_datetime(data['LOCAL_DATE'])
data = data.sort_values(by='LOCAL_DATE').reset_index(drop=True)

data['year'] = data['LOCAL_DATE'].dt.year
data['month'] = data['LOCAL_DATE'].dt.month
data['day'] = data['LOCAL_DATE'].dt.day

def label_season(month):
    if month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    elif month in [9, 10, 11]:
        return 'Fall'
    else:
        return 'Winter'
    
data['season'] = data['LOCAL_DATE'].dt.month.apply(label_season)

# Train on data up to 2024
train_df = data[data['LOCAL_DATE'].dt.year <= 2024].copy()

# Test on 2025
test_df = data[data['LOCAL_DATE'].dt.year == 2025].copy()

# Keep only weather, location, and FRP columns
weather_cols = [
    'MEAN_TEMPERATURE', 'MIN_TEMPERATURE', 'MAX_TEMPERATURE',
    'TOTAL_PRECIPITATION', 'COOLING_DEGREE_DAYS',
    'HEATING_DEGREE_DAYS', 'MIN_REL_HUMIDITY',
]

fire_cols = ['latitude', 'longitude', 'brightness', 'scan', 'track',
            'acq_time', 'confidence',
            'bright_t31', 'type', 'year', 'month', 'day']

columns = weather_cols + fire_cols + ['frp']

train_df = train_df[columns].copy()
test_df = test_df[columns].copy()

# Remove rows with missing or invalid FRP
train_df = train_df.dropna(subset=['frp'])
test_df = test_df.dropna(subset=['frp'])

train_df = train_df[train_df['frp'] >= 0]
test_df = test_df[test_df['frp'] >= 0]

################################## TRAIN / TEST SPLIT ##################################

X_train = train_df.drop(columns=['frp'])
y_train = train_df['frp']

X_test = test_df.drop(columns=['frp'])
y_test = test_df['frp']

print("\nTraining:")
print(f"Number of observations: {len(X_train)}")

print("\nTesting:")
print(f"Number of observations: {len(X_test)}")

################################## IMPUTE MISSING DATA ##################################

imputer = KNNImputer(n_neighbors=5)

train_features = X_train.columns.tolist()

# Fit imputer using training data
X_train_imputed = imputer.fit_transform(X_train[train_features])

# Impute test data using training statistics
X_test_imputed = imputer.transform(X_test[train_features])

################################## EVALUATION FUNCTION ##################################

def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name} Results:")
    print(f"MAE:  {mae:.4f} MW")
    print(f"RMSE: {rmse:.4f} MW")
    print(f"R^2:   {r2:.4f}")

################################## RANDOM FOREST: RAW FRP ##################################

print("\nTraining Random Forest on raw FRP...")

rf_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_imputed, y_train)

# Predict
y_pred = rf_model.predict(X_test_imputed)

# Evaluate
evaluate_model(y_test, y_pred, 'Random Forest (Raw FRP)')

###################################### SAVE MODELS ##########################################

joblib.dump({
    'model': rf_model,
    'imputer': imputer,
    'features': train_features
}, 'models/frp_model_raw.pkl')

print("\nRandom Forest model saved.")

################################## LINEAR REGRESSION ##################################

print("\nTraining Linear Regression...")

# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Evaluation function
def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name} Results:")
    print(f"MAE:  {mae:.4f} MW")
    print(f"RMSE: {rmse:.4f} MW")
    print(f"R^2:   {r2:.4f}")

# Linear Regression: Raw FRP
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

y_pred_lr = lr_model.predict(X_test_scaled)

evaluate_model(
    y_test,
    y_pred_lr,
    'Linear Regression (Raw FRP)'
)

################################## FEATURE IMPORTANCE ##################################

importance_df = pd.DataFrame({
    'Feature': train_features,
    'Importance': rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print("\nRandom Forest Feature Importance:")
print(importance_df)

################################## PLOT ACTUAL VS PREDICTED FRP ##################################

test_df['LOCAL_DATE'] = pd.to_datetime(
    data[['year', 'month', 'day']]
)
# Combine actual and predicted values
plot_df = pd.DataFrame({
    'LOCAL_DATE': test_df['LOCAL_DATE'].values,
    'Actual FRP': y_test.values,
    'Predicted FRP': y_pred
})

# Calculate daily average FRP
daily_frp = (
    plot_df.groupby('LOCAL_DATE')[['Actual FRP', 'Predicted FRP']]
    .mean()
    .reset_index()
)

# Plot
plt.figure(figsize=(15, 6))

plt.plot(
    daily_frp['LOCAL_DATE'],
    daily_frp['Actual FRP'],
    label='Actual FRP',
    alpha=0.8
)

plt.plot(
    daily_frp['LOCAL_DATE'],
    daily_frp['Predicted FRP'],
    label='Predicted FRP',
    alpha=0.8
)

plt.title('Actual vs Predicted Daily Average FRP (2025)')
plt.xlabel('Date')
plt.ylabel('Average FRP (MW)')
plt.legend()
plt.xticks(rotation=45)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('graphs/actual_vs_predicted_daily_frp_2025.png', dpi=300, bbox_inches='tight')
plt.show()