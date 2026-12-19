
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load processed dataset
data = np.load(MODEL_DIR / "processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

# Log transformation
y_train_log = np.log1p(y_train)

# Define comparison models
models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        n_jobs=4
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4
    ),

    "ANN": MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=256,
        max_iter=150,
        random_state=42
    )
}

# Load existing ANFIS results
results = pd.read_csv(
    MODEL_DIR / "anfis_metrics.csv"
).to_dict("records")

print("===== MODEL COMPARISON =====")

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    start = time.time()

    model.fit(X_train, y_train_log)

    # Predict crop yield
    predicted_log = model.predict(X_test)

    predicted = np.expm1(predicted_log)

    predicted = np.maximum(predicted, 0)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, predicted)

    mse = mean_squared_error(y_test, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, predicted)

    rmsle = np.sqrt(
        np.mean(
            (np.log1p(y_test) -
             np.log1p(predicted)) ** 2
        )
    )

    elapsed = time.time() - start

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "RMSLE": rmsle
    })

    # Save trained model
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        MODEL_DIR / f"{filename}_model.pkl"
    )

    # Save test predictions
    pd.DataFrame({
        "Actual_Yield": y_test,
        "Predicted_Yield": predicted
    }).to_csv(
        MODEL_DIR / f"{filename}_predictions.csv",
        index=False
    )

    print(f"MAE   : {mae:.6f}")
    print(f"RMSE  : {rmse:.6f}")
    print(f"R2    : {r2:.6f}")
    print(f"RMSLE : {rmsle:.6f}")
    print(f"Time  : {elapsed:.2f} seconds")

# Create comparison table
comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "RMSLE", ascending=True
)

# Save comparison results
comparison.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")

print(
    comparison.round(6).to_string(index=False)
)

print("\nLowest RMSLE Model:",
      comparison.iloc[0]["Model"])

print("\nModel Comparison Completed Successfully!")
