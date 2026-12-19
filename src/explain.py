
import pandas as pd
import plotly.express as px
import numpy as np


def explain_prediction(result):

    rules = np.array(result["all_rules"])

    # Create fuzzy rule dataframe
    rule_data = pd.DataFrame({
        "Fuzzy Rule": [
            f"Rule {i + 1}"
            for i in range(len(rules))
        ],
        "Activation": rules * 100
    })

    # Sort rules by activation
    rule_data = rule_data.sort_values(
        "Activation",
        ascending=False
    )

    # Select top five activated rules
    top_rules = rule_data.head(5).copy()

    # Create explanation graph
    fig = px.bar(
        top_rules,
        x="Activation",
        y="Fuzzy Rule",
        orientation="h",
        color="Activation",
        color_continuous_scale="Greens",
        text_auto=".2f",
        title="Top 5 Activated Fuzzy Rules"
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        height=400,
        xaxis_title="Rule Activation (%)",
        yaxis_title="Fuzzy Rules",
        yaxis=dict(autorange="reversed"),
        coloraxis_showscale=False
    )

    dominant_rule = result["dominant_rule"]
    strength = result["rule_strength"]

    explanation = (
        f"The ANFIS model evaluated "
        f"{len(rules)} adaptive fuzzy rules. "
        f"Rule {dominant_rule} received the "
        f"highest normalized activation "
        f"of {strength:.2f}%. "
        f"The final crop yield prediction "
        f"combines the outputs of all fuzzy rules."
    )

    return {
        "explanation": explanation,
        "top_rules": top_rules,
        "graph": fig
    }


# Test explanation engine
if __name__ == "__main__":

    from predict import predict_yield, BASE_DIR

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

    output = explain_prediction(result)

    print("===== NEURO-FUZZY EXPLANATION =====")

    print(output["explanation"])

    print("\n===== TOP 5 FUZZY RULES =====")

    print(
        output["top_rules"].to_string(index=False)
    )

    # Save graph as HTML
    asset_dir = BASE_DIR / "assets"

    asset_dir.mkdir(exist_ok=True)

    output["graph"].write_html(
        str(asset_dir / "fuzzy_explanation.html"),
        auto_open=True
    )

    print("\nGraph Saved Successfully!")

    print("\nExplanation Engine Working Successfully!")
