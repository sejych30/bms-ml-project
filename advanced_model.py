import pandas as pd
import numpy as np
from os import getenv
from dotenv import load_dotenv
from mssql_python import connect
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --------------------------
# Load data from SQL
# --------------------------
load_dotenv()

conn = connect(getenv("SQL_CONNECTION_STRING"))

train_query = """
SELECT
    Size,
    Cartons,
    MinSKUs,
    TeamSize,
    HasAddon_Cartons,
    HasAddon_Weight,
    HasAddon_SKU,
    LinearTime
FROM dbo.uv_ContainerSummary_Training
WHERE LinearTime IS NOT NULL
"""

test_query = """
SELECT
    ScenarioID,
    ContainerFT,
    SKU,
    CTNS
FROM dbo.TestData
ORDER BY ScenarioID
"""

train_df = pd.read_sql_query(train_query, conn)
test_df = pd.read_sql_query(test_query, conn)

print("Training data shape:", train_df.shape)
print("Test data shape:", test_df.shape)

# --------------------------
# Clean Size column
# --------------------------
train_df["Size"] = train_df["Size"].astype(str).str.replace("FT", "", regex=False)
train_df["Size"] = pd.to_numeric(train_df["Size"], errors="coerce")

test_df["ContainerFT"] = pd.to_numeric(test_df["ContainerFT"], errors="coerce")

# --------------------------
# Feature engineering
# --------------------------
train_df["MinSKUs"] = pd.to_numeric(train_df["MinSKUs"], errors="coerce")
train_df["TeamSize"] = pd.to_numeric(train_df["TeamSize"], errors="coerce")
train_df["Cartons"] = pd.to_numeric(train_df["Cartons"], errors="coerce")
train_df["LinearTime"] = pd.to_numeric(train_df["LinearTime"], errors="coerce")

train_df["Cartons_per_SKU"] = train_df["Cartons"] / train_df["MinSKUs"].replace(0, np.nan)
train_df["Cartons_per_worker"] = train_df["Cartons"] / train_df["TeamSize"].replace(0, np.nan)

test_df["SKU"] = pd.to_numeric(test_df["SKU"], errors="coerce")
test_df["CTNS"] = pd.to_numeric(test_df["CTNS"], errors="coerce")

# Build matching columns for test data
test_df["Size"] = test_df["ContainerFT"]
test_df["Cartons"] = test_df["CTNS"]
test_df["MinSKUs"] = test_df["SKU"]
test_df["TeamSize"] = np.nan
test_df["HasAddon_Cartons"] = 0
test_df["HasAddon_Weight"] = 0
test_df["HasAddon_SKU"] = 0
test_df["Cartons_per_SKU"] = test_df["Cartons"] / test_df["MinSKUs"].replace(0, np.nan)
test_df["Cartons_per_worker"] = np.nan

# --------------------------
# Select features
# --------------------------
feature_cols = [
    "Size",
    "Cartons",
    "MinSKUs",
    "TeamSize",
    "HasAddon_Cartons",
    "HasAddon_Weight",
    "HasAddon_SKU",
    "Cartons_per_SKU",
    "Cartons_per_worker"
]

X = train_df[feature_cols].copy()
y = train_df["LinearTime"].copy()
X_test = test_df[feature_cols].copy()

# --------------------------
# Fill missing values
# --------------------------
imputer = SimpleImputer(strategy="median")
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

# --------------------------
# Split training / validation
# --------------------------
X_train, X_valid, y_train, y_valid = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42
)

# --------------------------
# Build models
# --------------------------
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

et = ExtraTreesRegressor(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

ensemble = VotingRegressor(
    estimators=[("rf", rf), ("et", et)],
    weights=[0.5, 0.5]
)

# --------------------------
# Train models
# --------------------------
rf.fit(X_train, y_train)
et.fit(X_train, y_train)
ensemble.fit(X_train, y_train)

# --------------------------
# Evaluate models
# --------------------------
for name, model in [("RandomForest", rf), ("ExtraTrees", et), ("Ensemble", ensemble)]:
    preds = model.predict(X_valid)
    mae = mean_absolute_error(y_valid, preds)
    r2 = r2_score(y_valid, preds)
    print(f"{name} -> MAE: {mae:.4f}, R2: {r2:.4f}")

# --------------------------
# Retrain ensemble on full data
# --------------------------
ensemble.fit(X_imputed, y)

# --------------------------
# Predict test scenarios
# --------------------------
test_df["Predicted_LinearTime"] = ensemble.predict(X_test_imputed)

# --------------------------
# Save predictions
# --------------------------
output_cols = ["ScenarioID", "ContainerFT", "SKU", "CTNS", "Predicted_LinearTime"]
test_df[output_cols].to_csv("advanced_predictions.csv", index=False)

print("\nSaved file: advanced_predictions.csv")
print(test_df[output_cols])

# --------------------------
# Feature importance
# --------------------------
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": ensemble.estimators_[0].feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(feature_importance)

feature_importance.to_csv("feature_importance.csv", index=False)

conn.close()
