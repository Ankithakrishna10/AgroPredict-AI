
import torch
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

try:
    from .anfis import ANFIS
except ImportError:
    from anfis import ANFIS

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load preprocessor
preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

# Load trained ANFIS model
checkpoint = torch.load(
    MODEL_DIR / "anfis_model.pth",
    map_location="cpu",
    weights_only=True
)

model = ANFIS(
    input_dim=checkpoint["input_dim"],
    num_rules=checkpoint["num_rules"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

target_mean = checkpoint["target_mean"]
target_std = checkpoint["target_std"]


# Crop yield prediction function
def predict_yield(
    crop,
    year,
    season,
    state,
    area,
    rainfall,
    fertilizer,
    pesticide
):

    values = [
        year, area, rainfall,
        fertilizer, pesticide
    ]

    if not np.isfinite(values).all():
        raise ValueError("Enter valid numerical values.")

    if area <= 0:
        raise ValueError("Area must be greater than zero.")

    if min(rainfall, fertilizer, pesticide) < 0:
        raise ValueError("Inputs cannot be negative.")

    # Validate categorical inputs
    encoder = preprocessor.named_transformers_[
        "categorical"
    ]

    for value, allowed in zip(
        [crop, season, state],
        encoder.categories_
    ):
        if value not in allowed:
            raise ValueError(
                f"Unsupported input: {value}"
            )

    # Prepare agricultural inputs
    input_data = pd.DataFrame([{
        "Crop": crop,
        "Crop_Year": year,
        "Season": season,
        "State": state,
        "Area": area,
        "Annual_Rainfall": rainfall,
        "Fertilizer_per_ha": fertilizer / area,
        "Pesticide_per_ha": pesticide / area
    }])

    # Apply preprocessing
    processed = preprocessor.transform(input_data)

    tensor = torch.tensor(
        processed,
        dtype=torch.float32
    )

    # Generate prediction
    with torch.no_grad():

        output = model(tensor).item()

        rules = model.rule_strengths(
            tensor
        ).numpy()[0]

    # Reverse target normalization
    predicted_log = (
        output * target_std + target_mean
    )

    predicted_yield = float(
        np.maximum(np.expm1(predicted_log), 0)
    )

    if not np.isfinite(predicted_yield):
        raise ValueError("Prediction is outside valid range.")

    # Identify dominant fuzzy rule
    dominant_rule = int(np.argmax(rules)) + 1

    rule_strength = float(np.max(rules)) * 100

    return {
        "predicted_yield": predicted_yield,
        "dominant_rule": dominant_rule,
        "rule_strength": rule_strength,
        "all_rules": rules.tolist()
    }


# Test prediction using a real dataset record
if __name__ == "__main__":

    df = pd.read_csv(
        BASE_DIR / "dataset" /
        "cleaned_crop_yield.csv"
    )

    sample = df[
        (df["Crop"] == "Rice") &
        (df["State"] == "Karnataka") &
        (df["Crop_Year"] >= 2019)
    ].iloc[0]

    result = predict_yield(
        crop=sample["Crop"],
        year=int(sample["Crop_Year"]),
        season=sample["Season"],
        state=sample["State"],
        area=float(sample["Area"]),
        rainfall=float(sample["Annual_Rainfall"]),
        fertilizer=float(sample["Fertilizer"]),
        pesticide=float(sample["Pesticide"])
    )

    print("===== AGROPREDICT AI =====")

    print("Crop:", sample["Crop"])
    print("State:", sample["State"])
    print("Year:", sample["Crop_Year"])
    print("Season:", sample["Season"])

    print("\n===== PREDICTION RESULTS =====")

    print(
        "Actual Yield:",
        round(sample["Yield"], 4)
    )

    print(
        "Predicted Yield:",
        round(result["predicted_yield"], 4)
    )

    print(
        "Dominant Fuzzy Rule:",
        result["dominant_rule"]
    )

    print(
        "Rule Strength:",
        round(result["rule_strength"], 2),
        "%"
    )

    print("\nPrediction Engine Working Successfully!")
