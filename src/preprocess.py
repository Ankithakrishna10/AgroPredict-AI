
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "crop_yield.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# Clean column names
df.columns = df.columns.str.strip()

# Clean categorical values
categorical = ["Crop", "Season", "State"]

for col in categorical:
    df[col] = df[col].str.strip()

# Remove missing and duplicate records
df = df.dropna().drop_duplicates()

# Remove invalid records
df = df[
    (df["Area"] > 0) &
    (df["Yield"] >= 0) &
    (df["Annual_Rainfall"] >= 0) &
    (df["Fertilizer"] >= 0) &
    (df["Pesticide"] >= 0)
].copy()

# Feature engineering
df["Fertilizer_per_ha"] = df["Fertilizer"] / df["Area"]
df["Pesticide_per_ha"] = df["Pesticide"] / df["Area"]

# Select features
numerical = [
    "Crop_Year",
    "Area",
    "Annual_Rainfall",
    "Fertilizer_per_ha",
    "Pesticide_per_ha"
]

features = categorical + numerical

# Remove non-finite values
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=features + ["Yield"])

# Chronological dataset splitting
train = df[df["Crop_Year"] <= 2016]
val = df[df["Crop_Year"].between(2017, 2018)]
test = df[df["Crop_Year"] >= 2019]

X_train = train[features]
X_val = val[features]
X_test = test[features]

y_train = train["Yield"].to_numpy()
y_val = val["Yield"].to_numpy()
y_test = test["Yield"].to_numpy()

# Encode categorical and scale numerical features
preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ),
        categorical
    ),
    (
        "numerical",
        StandardScaler(),
        numerical
    )
])

# Fit only on training data
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)
X_test = preprocessor.transform(X_test)

# Save preprocessing object
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.pkl"
)

# Save processed data
np.savez_compressed(
    MODEL_DIR / "processed_data.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

# Save cleaned dataset
df.to_csv(
    BASE_DIR / "dataset" / "cleaned_crop_yield.csv",
    index=False
)

# Display results
print("\n===== PREPROCESSING RESULTS =====")
print("Cleaned Dataset Shape:", df.shape)
print("Training Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)
print("Total Input Features:", X_train.shape[1])

print("\nPreprocessing Completed Successfully!")
