
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import copy
import random

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from anfis import ANFIS

# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load processed dataset
data = np.load(MODEL_DIR / "processed_data.npz")

X_train = torch.tensor(
    data["X_train"], dtype=torch.float32
)

X_val = torch.tensor(
    data["X_val"], dtype=torch.float32
)

X_test = torch.tensor(
    data["X_test"], dtype=torch.float32
)

# Log transformation of target values
y_train_log = np.log1p(data["y_train"])
y_val_log = np.log1p(data["y_val"])

# Normalize target using training statistics
target_mean = float(y_train_log.mean())
target_std = float(y_train_log.std()) + 1e-8

y_train = torch.tensor(
    (y_train_log - target_mean) / target_std,
    dtype=torch.float32
)

y_val = torch.tensor(
    (y_val_log - target_mean) / target_std,
    dtype=torch.float32
)

# Create training batches
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# Initialize ANFIS model
input_dim = X_train.shape[1]
num_rules = 32

model = ANFIS(
    input_dim=input_dim,
    num_rules=num_rules
)

# Training configuration
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=10
)

EPOCHS = 150
PATIENCE = 25

best_val_loss = float("inf")
best_model = None
wait = 0

history = []

print("===== ANFIS MODEL TRAINING =====")
print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))
print("Input Features:", input_dim)
print("Fuzzy Rules:", num_rules)
print("Maximum Epochs:", EPOCHS)

print("\nTraining Started...\n")

# Training loop
for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for inputs, targets in train_loader:

        optimizer.zero_grad()

        predictions = model(inputs)

        loss = criterion(predictions, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        total_loss += loss.item() * len(inputs)

    train_loss = total_loss / len(train_dataset)

    # Validation
    model.eval()

    with torch.no_grad():

        val_predictions = model(X_val)

        val_loss = criterion(
            val_predictions, y_val
        ).item()

    scheduler.step(val_loss)

    history.append({
        "Epoch": epoch + 1,
        "Training_Loss": train_loss,
        "Validation_Loss": val_loss
    })

    if (epoch + 1) % 10 == 0 or epoch == 0:

        print(
            f"Epoch {epoch+1:03d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

    # Save best model
    if val_loss < best_val_loss - 1e-6:

        best_val_loss = val_loss
        best_model = copy.deepcopy(model.state_dict())
        wait = 0

    else:

        wait += 1

    # Early stopping
    if wait >= PATIENCE:

        print("\nEarly stopping activated.")
        break

# Restore best model
if best_model is None:
    raise RuntimeError("Training failed to produce a valid model.")

model.load_state_dict(best_model)
model.eval()

# Test predictions
with torch.no_grad():

    predictions = model(X_test).numpy()

# Reverse target transformation
predictions = predictions * target_std + target_mean

predictions = np.expm1(predictions)

predictions = np.maximum(predictions, 0)

actual = data["y_test"]

# Evaluation metrics
mae = mean_absolute_error(actual, predictions)

mse = mean_squared_error(actual, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(actual, predictions)

rmsle = np.sqrt(
    np.mean(
        (np.log1p(actual) - np.log1p(predictions)) ** 2
    )
)

# Save trained model
torch.save({
    "model_state_dict": model.state_dict(),
    "input_dim": input_dim,
    "num_rules": num_rules,
    "target_mean": target_mean,
    "target_std": target_std
}, MODEL_DIR / "anfis_model.pth")

# Save training history
pd.DataFrame(history).to_csv(
    MODEL_DIR / "training_history.csv",
    index=False
)

# Save test predictions
pd.DataFrame({
    "Actual_Yield": actual,
    "Predicted_Yield": predictions
}).to_csv(
    MODEL_DIR / "anfis_predictions.csv",
    index=False
)

# Save evaluation metrics
pd.DataFrame([{
    "Model": "ANFIS",
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2,
    "RMSLE": rmsle
}]).to_csv(
    MODEL_DIR / "anfis_metrics.csv",
    index=False
)

# Display final results
print("\n===== ANFIS MODEL RESULTS =====")

print(f"MAE   : {mae:.6f}")
print(f"MSE   : {mse:.6f}")
print(f"RMSE  : {rmse:.6f}")
print(f"R2    : {r2:.6f}")
print(f"RMSLE : {rmsle:.6f}")

print("\nModel Saved Successfully!")
print("ANFIS Training Completed!")
