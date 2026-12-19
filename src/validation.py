
from pathlib import Path
import math
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_crop_yield.csv"

METRICS_PATH = BASE_DIR / "models" / "crop_wise_metrics.csv"


def validate_inputs(
    crop, year, season, state,
    area, rainfall, fertilizer, pesticide
):

    df = pd.read_csv(DATA_PATH)

    errors = []
    warnings = []

    # Basic numerical validation
    values = {
        "Cultivation Area": area,
        "Annual Rainfall": rainfall,
        "Fertilizer": fertilizer,
        "Pesticide": pesticide
    }

    for name, value in values.items():

        if not math.isfinite(float(value)):
            errors.append(f"{name} must be a finite number.")

        elif value < 0:
            errors.append(f"{name} cannot be negative.")

    if area == 0:
        errors.append(
            "Cultivation area must be greater than zero."
        )

    # Validate year
    if year < 1997 or year > 2050:
        errors.append(
            "Enter a year between 1997 and 2050."
        )

    elif year > 2020:
        warnings.append(
            "Selected year is beyond the historical "
            "dataset period (1997-2020)."
        )

    # Validate categorical inputs
    categories = {
        "Crop": crop,
        "State": state,
        "Season": season
    }

    for column, value in categories.items():

        if value not in df[column].unique():

            errors.append(
                f"{column}: {value} is not available "
                "in the dataset."
            )

    # Find historical matching records
    matching = df[
        (df["Crop"] == crop) &
        (df["State"] == state) &
        (df["Season"] == season) &
        (df["Crop_Year"] < year)
    ]

    if matching.empty:

        warnings.append(
            "No earlier historical records are available "
            "for this crop, state and season combination."
        )

    else:

        if len(matching) < 5:

            warnings.append(
                "Very few matching historical records "
                "are available for this combination."
            )

        # Historical range validation
        parameters = {
            "Area": area,
            "Annual_Rainfall": rainfall,
            "Fertilizer": fertilizer,
            "Pesticide": pesticide
        }

        for column, value in parameters.items():

            minimum = matching[column].min()
            maximum = matching[column].max()

            if value < minimum or value > maximum:

                warnings.append(
                    f"{column.replace('_', ' ')} is "
                    f"outside the observed historical range "
                    f"({minimum:,.2f} - {maximum:,.2f})."
                )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "historical_records": len(matching)
    }


def get_historical_yield(crop, state, season, year):

    df = pd.read_csv(DATA_PATH)

    records = df[
        (df["Crop"] == crop) &
        (df["State"] == state) &
        (df["Season"] == season) &
        (df["Crop_Year"] < year)
    ]

    if records.empty:
        return None

    return {
        "records": len(records),
        "average_yield": float(records["Yield"].mean()),
        "minimum_yield": float(records["Yield"].min()),
        "maximum_yield": float(records["Yield"].max()),
        "historical_data": records.sort_values("Crop_Year")
    }


def get_crop_reliability(crop):

    metrics = pd.read_csv(METRICS_PATH)

    selected = metrics[metrics["Crop"] == crop]

    if selected.empty:
        return None

    row = selected.iloc[0]

    r2 = float(row["R2"])
    samples = int(row["Samples"])

    if samples < 10 or not math.isfinite(r2):

        status = "Insufficient Evaluation Data"

    elif r2 >= 0.75:

        status = "Strong Historical Model Fit"

    elif r2 >= 0.50:

        status = "Moderate Historical Model Fit"

    elif r2 >= 0:

        status = "Weak Historical Model Fit"

    else:

        status = "Poor Historical Model Fit"

    return {
        "crop": crop,
        "samples": samples,
        "r2": r2,
        "mae": float(row["MAE"]),
        "rmse": float(row["RMSE"]),
        "status": status
    }
