import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer

print("Training model...")

data = pd.read_csv('datasets/output/binary_wildfire_occurence.csv')
data = data.sort_values(by='LOCAL_DATE')

data['LOCAL_DATE'] = pd.to_datetime(data['LOCAL_DATE'])
reference_date = pd.Timestamp('2020-01-01')

data['DATE_NUM'] = (
    data['LOCAL_DATE'] - reference_date
).dt.days

# Keep only columns related to weather and station
columns = ['LONGITUDE', 'LATITUDE', 'DATE_NUM',
       'MEAN_TEMPERATURE', 'MIN_TEMPERATURE', 'MAX_TEMPERATURE',
       'TOTAL_PRECIPITATION', 'COOLING_DEGREE_DAYS',
       'HEATING_DEGREE_DAYS', 'MIN_REL_HUMIDITY', 'fire_occurred']

#excluded_col = ['DIRECTION_MAX_GUST', 'SPEED_MAX_GUST','TOTAL_RAIN', 'TOTAL_SNOW', 'SNOW_ON_GROUND']

data = data[columns].copy()

# Split into training (70%) and remaining (30%)
train_df, temp_df = train_test_split(
    data,
    test_size=0.30,
    shuffle=False
)

# Split remaining data into validation and testing (15% each)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    shuffle=False
)

#Undersample training set to balance Y (fire_occurred)
fires = train_df[train_df['fire_occurred'] == 1]
no_fires = train_df[train_df['fire_occurred'] == 0]

no_fires_sampled = no_fires.sample(
    n = len(fires),
    random_state = 42
)

train_balanced = pd.concat(
    [fires, no_fires_sampled], 
    ignore_index=True).sample(frac=1, ignore_index=True, random_state=42) # shuffle data

X_train = train_balanced.drop(columns=['fire_occurred'])
y_train = train_balanced['fire_occurred']

X_val = val_df.drop(columns=['fire_occurred'])
y_val = val_df['fire_occurred']

X_test = test_df.drop(columns=['fire_occurred'])
y_test = test_df['fire_occurred']

# print("Training:")
# print(y_train.value_counts())

# print("\nValidation:")
# print(y_val.value_counts())

# print("\nTesting:")
# print(y_test.value_counts())

################################## IMPUTE MISSING DATA USING KNN IMPUTER ################################

scaler = StandardScaler()
imputer = KNNImputer(n_neighbors=5)

train_features = X_train.columns.tolist()
# train_features = ['LONGITUDE', 'LATITUDE', 'DATE_NUM',
#        'MEAN_TEMPERATURE', 'MIN_TEMPERATURE', 'MAX_TEMPERATURE',
#        'TOTAL_PRECIPITATION', 'COOLING_DEGREE_DAYS',
#        'HEATING_DEGREE_DAYS', 'MIN_REL_HUMIDITY']

# Fit scaler using training data
X_train_scaled = scaler.fit_transform(X_train[train_features])

# Scale validation and test data using training statistics
X_val_scaled = scaler.transform(X_val[train_features])
X_test_scaled = scaler.transform(X_test[train_features])

# Fit KNN imputer on training data
X_train_imputed = imputer.fit_transform(X_train_scaled)

# Impute validation and test data
X_val_imputed = imputer.transform(X_val_scaled)
X_test_imputed = imputer.transform(X_test_scaled)

# Reverse scaling
X_train[train_features] = scaler.inverse_transform(X_train_imputed)
X_val[train_features] = scaler.inverse_transform(X_val_imputed)
X_test[train_features] = scaler.inverse_transform(X_test_imputed)


####################################### RANDOM FOREST MODEL ##########################################

# Initialize model
rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    max_features='sqrt',
    class_weight='balanced_subsample', # previously 'balanced'
    random_state=42,
    n_jobs=-1
)

# Train
rf_model.fit(X_train, y_train)

# Predict
y_pred = rf_model.predict(X_val)

# Evaluate
print(classification_report(y_val, y_pred))

y_prob = rf_model.predict_proba(X_val)[:, 1]

print("ROC-AUC:", roc_auc_score(y_val, y_prob))

###################################### SAVE MODELS ##########################################

# Save model and preprocessing objects
joblib.dump({
    'model': rf_model,
    'scaler': scaler,
    'imputer': imputer,
    'features': train_features
}, 'models/wildfire_model.pkl')

print("Model saved.")

# NEXT STEPS: Do EDA on data