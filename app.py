
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from src.predict import predict_yield, preprocessor
from src.explain import explain_prediction
from src.database import save_prediction, get_history
from src.report_generator import generate_report
from src.validation import (
    validate_inputs,
    get_historical_yield,
    get_crop_reliability
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgroPredict AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    return pd.read_csv(
        BASE_DIR / "dataset" / "cleaned_crop_yield.csv"
    )


df = load_data()

metrics = pd.read_csv(
    BASE_DIR / "models" / "anfis_metrics.csv"
)

history = pd.read_csv(
    BASE_DIR / "models" / "training_history.csv"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.html("""
<style>

.stApp {
    background: #f4f8f2;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #123d2a, #09291c
    );
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: #41634d;
}

/* Homepage Banner */

.hero {
    background:
        linear-gradient(
            90deg,
            rgba(5,45,25,0.95),
            rgba(5,45,25,0.35)
        ),
        url('https://images.unsplash.com/photo-1500382017468-9049fed747ef');
    background-size: cover;
    background-position: center;
    padding: 55px 40px;
    border-radius: 24px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}

.hero h1 {
    font-size: 44px;
    color: white !important;
    font-weight: 800;
    line-height: 1.3;
    margin-top: 20px;
    margin-bottom: 20px;
}

.hero p {
    font-size: 18px;
    color: #dcfce7 !important;
    max-width: 650px;
    line-height: 1.8;
}

.hero-tag {
    background: rgba(255,255,255,0.18);
    padding: 8px 18px;
    border-radius: 30px;
    display: inline-block;
    font-size: 13px;
    letter-spacing: 2px;
    color: white;
}

/* Statistic Cards */

.stat-card {
    background: white;
    padding: 22px;
    border-radius: 18px;
    border-left: 5px solid #16a34a;
    box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    min-height: 150px;
    transition: 0.3s;
}

.stat-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}

.stat-card h2 {
    color: #14532d !important;
    font-size: 32px;
    margin: 8px 0;
}

.stat-card p {
    color: #64748b !important;
    font-size: 14px;
    margin: 0;
}

/* Feature Cards */

.feature-card {
    background: white;
    padding: 25px;
    border-radius: 18px;
    min-height: 230px;
    border: 1px solid #dce9dc;
    box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    transition: 0.3s;
}

.feature-card:hover {
    transform: translateY(-5px);
    border-color: #16a34a;
}

.feature-card h3 {
    color: #14532d !important;
}

.feature-card p {
    color: #64748b !important;
    line-height: 1.7;
}

.feature-icon {
    font-size: 42px;
    margin-bottom: 15px;
}

/* Section Headings */

.section-title {
    color: #14532d;
    font-size: 26px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Buttons */

.stButton > button {
    background: #15803d;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #14532d;
    color: white;
}

/* Charts */

[data-testid="stPlotlyChart"] {
    background: white;
    border-radius: 18px;
    padding: 10px;
}

/* Footer */

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
    border-top: 1px solid #dce9dc;
    margin-top: 35px;
}

@media (max-width: 700px) {

    .hero {
        padding: 30px 20px;
    }

    .hero h1 {
        font-size: 30px;
    }

    .hero p {
        font-size: 15px;
    }
}

</style>
""")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🌱 AgroPredict AI")

    st.markdown("SMART AGRICULTURE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "🏠 Dashboard",
            "🌾 Predict Yield",
            "📊 Crop Analytics",
            "🧠 Model Performance",
            "📋 Prediction History",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### 🟢 ANFIS Model Ready")

    st.markdown("**Technology**")

    st.markdown(
        "Adaptive Neuro-Fuzzy Inference System"
    )

    st.divider()

    st.caption("AgroPredict AI | Version 1.0")


# ==========================================
# STATISTIC CARD FUNCTION
# ==========================================

def stat_card(icon, title, value):

    st.html(f"""
        <div class="stat-card">
            <div style="font-size:28px;">
                {icon}
            </div>

            <h2>{value}</h2>

            <p>{title}</p>
        </div>
    """)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    # Homepage banner
    st.html("""
        <div class="hero">

            <div class="hero-tag">
                AI POWERED AGRICULTURE
            </div>

            <h1>
                Cultivating the Future<br>
                with Artificial Intelligence
            </h1>

            <p>
                Predict agricultural crop yield using
                advanced Adaptive Neuro-Fuzzy
                Inference System technology.
                Explore intelligent agricultural insights
                and data-driven farming.
            </p>

        </div>
    """)

    # Statistic cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:

        stat_card(
            "📚",
            "Agricultural Records",
            f"{len(df):,}"
        )

    with col2:

        stat_card(
            "🌾",
            "Crop Varieties",
            df["Crop"].nunique()
        )

    with col3:

        stat_card(
            "🧠",
            "Adaptive Fuzzy Rules",
            "32"
        )

    with col4:

        stat_card(
            "📈",
            "ANFIS R² Score",
            f"{metrics.iloc[0]['R2']:.4f}"
        )

    # Agricultural overview
    st.html("""
        <div class="section-title">
            📊 Agricultural Intelligence Overview
        </div>
    """)

    left, right = st.columns(2)

    # Crop distribution graph
    with left:

        crop_counts = (
            df["Crop"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        crop_counts.columns = [
            "Crop",
            "Records"
        ]

        fig = px.bar(
            crop_counts,
            x="Records",
            y="Crop",
            orientation="h",
            title="Top 10 Crop Varieties by Records",
            color="Records",
            color_continuous_scale="Greens"
        )

        fig.update_layout(
            template="plotly_white",
            height=420,
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
            paper_bgcolor="white",
            plot_bgcolor="white",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Training performance graph
    with right:

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=history["Epoch"],
            y=history["Training_Loss"],
            name="Training Loss",
            mode="lines",
            line=dict(
                color="#16a34a",
                width=3
            )
        ))

        fig.add_trace(go.Scatter(
            x=history["Epoch"],
            y=history["Validation_Loss"],
            name="Validation Loss",
            mode="lines",
            line=dict(
                color="#2563eb",
                width=3
            )
        ))

        fig.update_layout(
            title="ANFIS Learning Performance",
            template="plotly_white",
            height=420,
            xaxis_title="Epoch",
            yaxis_title="Loss",
            paper_bgcolor="white",
            plot_bgcolor="white",
            hovermode="x unified",
            legend=dict(
                orientation="h",
                y=1.05
            ),
            margin=dict(l=20, r=20, t=80, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Feature cards
    st.html("""
        <div class="section-title">
            🚀 Explore AgroPredict AI
        </div>
    """)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.html("""
            <div class="feature-card">

                <div class="feature-icon">🌾</div>

                <h3>Crop Yield Prediction</h3>

                <p>
                    Estimate crop yield using rainfall,
                    fertilizer, pesticide and
                    agricultural parameters.
                </p>

            </div>
        """)

    with c2:

        st.html("""
            <div class="feature-card">

                <div class="feature-icon">🧠</div>

                <h3>Explainable AI</h3>

                <p>
                    Explore adaptive fuzzy rules
                    and understand the internal
                    reasoning of the ANFIS model.
                </p>

            </div>
        """)

    with c3:

        st.html("""
            <div class="feature-card">

                <div class="feature-icon">📊</div>

                <h3>Agricultural Analytics</h3>

                <p>
                    Discover historical crop trends
                    and agricultural insights
                    through interactive visualizations.
                </p>

            </div>
        """)


# ==========================================
# PREDICTION PAGE
# ==========================================


elif page == "🌾 Predict Yield":

    st.html("""
        <div class="hero">
            <div class="hero-tag">
                ANFIS PREDICTION ENGINE
            </div>
            <h1>Intelligent Crop Yield Prediction</h1>
            <p>
                Enter your agricultural parameters
                and discover estimated crop yield
                using Neuro-Fuzzy Intelligence.
            </p>
        </div>
    """)

    # Supported model categories
    encoder = preprocessor.named_transformers_[
        "categorical"
    ]

    crops = sorted(encoder.categories_[0])
    seasons = sorted(encoder.categories_[1])
    states = sorted(encoder.categories_[2])

    st.subheader("🌱 Agricultural Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            crop = st.selectbox(
                "Select Crop",
                crops,
                index=crops.index("Rice")
                if "Rice" in crops else 0
            )

            state = st.selectbox(
                "Select State",
                states,
                index=states.index("Karnataka")
                if "Karnataka" in states else 0
            )

            season = st.selectbox(
                "Select Season",
                seasons
            )

            year = st.number_input(
                "Crop Year",
                min_value=1997,
                max_value=2050,
                value=2020,
                step=1
            )

        with col2:

            area = st.number_input(
                "Cultivation Area (hectares)",
                min_value=0.01,
                value=1000.0
            )

            rainfall = st.number_input(
                "Annual Rainfall (mm)",
                min_value=0.0,
                value=1000.0
            )

            fertilizer = st.number_input(
                "Total Fertilizer",
                min_value=0.0,
                value=100000.0,
                help="Use the same units as the dataset."
            )

            pesticide = st.number_input(
                "Total Pesticide",
                min_value=0.0,
                value=500.0,
                help="Use the same units as the dataset."
            )

        submitted = st.form_submit_button(
            "🌾 Predict Crop Yield",
            use_container_width=True
        )

    
    if submitted:

        st.session_state.pop(
            "prediction_output", None
        )

        try:

            with st.spinner(
                "ANFIS is analyzing agricultural inputs..."
            ):

                validation = validate_inputs(
                    crop,
                    int(year),
                    season,
                    state,
                    area,
                    rainfall,
                    fertilizer,
                    pesticide
                )

                if not validation["valid"]:

                    for error in validation["errors"]:
                        st.error(error)

                    st.stop()

                result = predict_yield(
                    crop=crop,
                    year=int(year),
                    season=season,
                    state=state,
                    area=area,
                    rainfall=rainfall,
                    fertilizer=fertilizer,
                    pesticide=pesticide
                )

                save_prediction(
                    crop,
                    int(year),
                    season,
                    state,
                    area,
                    rainfall,
                    fertilizer,
                    pesticide,
                    result
                )

                st.session_state["prediction_output"] = {
                    "result": result,
                    "crop": crop,
                    "state": state,
                    "season": season,
                    "year": int(year),
                    "area": area,
                    "rainfall": rainfall,
                    "fertilizer": fertilizer,
                    "pesticide": pesticide
                }

        except Exception as e:
            st.error(f"Prediction Error: {e}")



    if "prediction_output" in st.session_state:

        saved = st.session_state["prediction_output"]

        result = saved["result"]

        explanation = explain_prediction(result)

        st.success(
            "Prediction Completed and Saved Successfully!"
        )

        st.subheader("📊 Prediction Results")

        st.write(
            f"**Crop:** {saved['crop']} | "
            f"**State:** {saved['state']} | "
            f"**Year:** {saved['year']} | "
            f"**Season:** {saved['season']}"
        )

        if saved["year"] > 2020:

            st.warning(
                "This prediction is beyond the historical "
                "dataset period and may be less reliable."
            )

        c1, c2, c3 = st.columns(3)

        with c1:

            stat_card(
                "🌾",
                "Estimated Crop Yield",
                f"{result['predicted_yield']:.4f}"
            )

        with c2:

            stat_card(
                "🧠",
                "Dominant Fuzzy Rule",
                f"Rule {result['dominant_rule']}"
            )

        with c3:

            stat_card(
                "⚡",
                "Rule Activation",
                f"{result['rule_strength']:.2f}%"
            )

        st.caption(
            "Yield is expressed in the original dataset "
            "scale for the selected crop."
        )

        st.divider()

        st.subheader("🧠 Explainable Neuro-Fuzzy AI")

        st.info(explanation["explanation"])

        st.plotly_chart(
            explanation["graph"],
            use_container_width=True
        )

        st.subheader("Top Activated Fuzzy Rules")

        st.dataframe(
            explanation["top_rules"].round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Fuzzy rule activation represents normalized "
            "rule strength, not prediction confidence."
        )
        st.divider()

        st.subheader("🛡️ Prediction Reliability Analysis")

        validation = validate_inputs(
            saved["crop"],
            saved["year"],
            saved["season"],
            saved["state"],
            saved["area"],
            saved["rainfall"],
            saved["fertilizer"],
            saved["pesticide"]
        )

        if validation["warnings"]:

            for warning in validation["warnings"]:
                st.warning(warning)

        else:

            st.success(
                "Inputs are within the observed "
                "historical ranges."
            )

        st.write(
            "Matching earlier historical records:",
            validation["historical_records"]
        )

        st.divider()

        # Historical yield comparison
        st.subheader("🌾 Historical Yield Comparison")

        historical = get_historical_yield(
            saved["crop"],
            saved["state"],
            saved["season"],
            saved["year"]
        )

        if historical is not None:

            c1, c2, c3 = st.columns(3)

            with c1:
                stat_card(
                    "📊",
                    "Historical Average",
                    f"{historical['average_yield']:.4f}"
                )

            with c2:
                stat_card(
                    "📉",
                    "Historical Minimum",
                    f"{historical['minimum_yield']:.4f}"
                )

            with c3:
                stat_card(
                    "📈",
                    "Historical Maximum",
                    f"{historical['maximum_yield']:.4f}"
                )

            historical_df = historical["historical_data"]

            fig = px.line(
                historical_df,
                x="Crop_Year",
                y="Yield",
                markers=True,
                title="Historical vs Predicted Yield"
            )

            fig.add_hline(
                y=result["predicted_yield"],
                line_dash="dash",
                line_color="red",
                annotation_text="Predicted Yield"
            )

            fig.update_traces(
                line_color="#15803d"
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Year",
                yaxis_title="Crop Yield"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "No matching earlier historical yield "
                "records are available for comparison."
            )

        st.divider()

        # Crop-specific model performance
        st.subheader("🧠 Crop-Specific Model Reliability")

        reliability = get_crop_reliability(
            saved["crop"]
        )

        if reliability is not None:

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                stat_card(
                    "📋",
                    "Test Samples",
                    str(reliability["samples"])
                )

            with c2:
                stat_card(
                    "📈",
                    "Crop R²",
                    f"{reliability['r2']:.4f}"
                )

            with c3:
                stat_card(
                    "🎯",
                    "Crop MAE",
                    f"{reliability['mae']:.4f}"
                )

            with c4:
                stat_card(
                    "📉",
                    "Crop RMSE",
                    f"{reliability['rmse']:.4f}"
                )

            if reliability["status"] == "Strong Historical Model Fit":

                st.success(reliability["status"])

            else:

                st.warning(reliability["status"])

        else:

            st.info(
                "Crop-specific evaluation metrics "
                "are not available."
            )

        st.caption(
            "Historical evaluation metrics do not "
            "represent individual prediction confidence. "
            "Predictions should be interpreted carefully."
        )

        st.divider()


        st.subheader("📄 Download Prediction Report")

        st.write(
            "Download a professional PDF report containing "
            "agricultural inputs, prediction results "
            "and Neuro-Fuzzy AI explanations."
        )

        if all(key in saved for key in [
            "area", "rainfall", "fertilizer", "pesticide"
        ]):

            pdf_data = generate_report(
                saved,
                result,
                explanation
            )

            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_data,
                file_name=(
                    f"AgroPredict_{saved['crop']}_"
                    f"{saved['year']}.pdf"
                ),
                mime="application/pdf",
                use_container_width=True
            )

        else:

            st.info(
                "Generate a new prediction to download "
                "the complete PDF report."
            )



# ==========================================
# CROP ANALYTICS PAGE
# ==========================================


elif page == "📊 Crop Analytics":

    st.html("""
        <div class="hero">
            <div class="hero-tag">
                AGRICULTURAL DATA INTELLIGENCE
            </div>

            <h1>Agricultural Analytics</h1>

            <p>
                Explore historical agricultural trends,
                crop productivity, rainfall and
                farming resource utilization.
            </p>
        </div>
    """)

    st.subheader("🔍 Explore Agricultural Data")

    col1, col2, col3 = st.columns(3)

    with col1:

        selected_crop = st.selectbox(
            "Select Crop",
            sorted(df["Crop"].unique())
        )

    crop_df = df[
        df["Crop"] == selected_crop
    ]

    with col2:

        selected_state = st.selectbox(
            "Select State",
            ["All States"] +
            sorted(crop_df["State"].unique())
        )

    with col3:

        year_range = st.slider(
            "Select Year Range",
            min_value=int(df["Crop_Year"].min()),
            max_value=int(df["Crop_Year"].max()),
            value=(
                int(df["Crop_Year"].min()),
                int(df["Crop_Year"].max())
            )
        )

    # Filter dataset
    filtered = crop_df[
        (crop_df["Crop_Year"] >= year_range[0]) &
        (crop_df["Crop_Year"] <= year_range[1])
    ].copy()

    if selected_state != "All States":

        filtered = filtered[
            filtered["State"] == selected_state
        ]

    if filtered.empty:

        st.warning(
            "No agricultural records found "
            "for the selected filters."
        )

    else:

        # Statistics
        st.subheader("📊 Agricultural Overview")

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            stat_card(
                "🌾",
                "Average Recorded Yield",
                f"{filtered['Yield'].mean():.2f}"
            )

        with c2:

            stat_card(
                "🌍",
                "Total Area (ha)",
                f"{filtered['Area'].sum():,.0f}"
            )

        with c3:

            stat_card(
                "🌧️",
                "Average Rainfall (mm)",
                f"{filtered[['State', 'Crop_Year', 'Annual_Rainfall']].drop_duplicates()['Annual_Rainfall'].mean():.2f}"
            )

        with c4:

            stat_card(
                "📚",
                "Agricultural Records",
                f"{len(filtered):,}"
            )

        st.divider()

        # Yearly yield trends
        yearly = filtered.groupby(
            "Crop_Year",
            as_index=False
        ).agg({
            "Yield": "mean",
            "Production": "sum",
            "Fertilizer": "sum",
            "Pesticide": "sum"
        })

        rainfall_yearly = (
            filtered[
                ["State", "Crop_Year", "Annual_Rainfall"]
            ]
            .drop_duplicates()
            .groupby("Crop_Year", as_index=False)
            ["Annual_Rainfall"]
            .mean()
        )

        left, right = st.columns(2)

        with left:

            fig = px.line(
                yearly,
                x="Crop_Year",
                y="Yield",
                markers=True,
                title="Historical Crop Yield Trend",
                color_discrete_sequence=["#15803d"]
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Year",
                yaxis_title="Average Recorded Yield"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.area(
                rainfall_yearly,
                x="Crop_Year",
                y="Annual_Rainfall",
                title="Annual Rainfall Trend",
                color_discrete_sequence=["#2563eb"]
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Year",
                yaxis_title="Rainfall (mm)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Resource utilization
        st.subheader("🌱 Agricultural Resource Analysis")

        left, right = st.columns(2)

        with left:

            fig = px.bar(
                yearly,
                x="Crop_Year",
                y="Fertilizer",
                title="Fertilizer Usage",
                color_discrete_sequence=["#16a34a"]
            )

            fig.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            fig = px.bar(
                yearly,
                x="Crop_Year",
                y="Pesticide",
                title="Pesticide Usage",
                color_discrete_sequence=["#f59e0b"]
            )

            fig.update_layout(
                template="plotly_white",
                height=400
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Production analysis
        st.subheader("📈 Agricultural Production Trend")

        fig = px.line(
            yearly,
            x="Crop_Year",
            y="Production",
            markers=True,
            title=f"{selected_crop} Production Over Time",
            color_discrete_sequence=["#14532d"]
        )

        fig.update_traces(
            line=dict(width=3),
            fill="tozeroy"
        )

        fig.update_layout(
            template="plotly_white",
            height=420,
            xaxis_title="Year",
            yaxis_title="Recorded Production"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # Dataset preview
        st.subheader("📋 Filtered Agricultural Records")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        # Download dataset
        st.download_button(
            label="⬇️ Download Agricultural Data",
            data=filtered.to_csv(index=False),
            file_name="agricultural_analytics.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "Yield and resource quantities use the "
            "original dataset units. Average yield "
            "is the mean of selected records."
        )



# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================


elif page == "🧠 Model Performance":

    st.html("""
        <div class="hero">
            <div class="hero-tag">
                ARTIFICIAL INTELLIGENCE EVALUATION
            </div>
            <h1>Model Performance & Evaluation</h1>
            <p>
                Explore ANFIS learning performance,
                algorithm comparisons and crop-wise
                prediction results.
            </p>
        </div>
    """)

    # Load evaluation results
    comparison = pd.read_csv(
        BASE_DIR / "models" / "model_comparison.csv"
    )

    crop_metrics = pd.read_csv(
        BASE_DIR / "models" / "crop_wise_metrics.csv"
    )

    anfis = metrics.iloc[0]

    # ANFIS evaluation cards
    st.subheader("🧠 ANFIS Evaluation Metrics")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        stat_card(
            "📈",
            "R² Score",
            f"{anfis['R2']:.4f}"
        )

    with c2:
        stat_card(
            "🎯",
            "MAE",
            f"{anfis['MAE']:.4f}"
        )

    with c3:
        stat_card(
            "📉",
            "RMSE",
            f"{anfis['RMSE']:.4f}"
        )

    with c4:
        stat_card(
            "📊",
            "RMSLE",
            f"{anfis['RMSLE']:.4f}"
        )

    st.divider()

    # Training performance
    st.subheader("📈 ANFIS Learning Performance")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=history["Epoch"],
        y=history["Training_Loss"],
        name="Training Loss",
        mode="lines",
        line=dict(
            color="#16a34a",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=history["Epoch"],
        y=history["Validation_Loss"],
        name="Validation Loss",
        mode="lines",
        line=dict(
            color="#2563eb",
            width=3
        )
    ))

    fig.update_layout(
        title="Training and Validation Loss",
        template="plotly_white",
        height=450,
        xaxis_title="Epoch",
        yaxis_title="Loss",
        hovermode="x unified",
        legend=dict(orientation="h")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    best_epoch = history.loc[
        history["Validation_Loss"].idxmin()
    ]

    st.info(
        f"Lowest validation loss: "
        f"{best_epoch['Validation_Loss']:.6f} "
        f"at epoch {int(best_epoch['Epoch'])}."
    )

    st.divider()

    # Algorithm comparison
    st.subheader("🏆 Algorithm Comparison")

    colors = {
        "ANFIS": "#15803d",
        "Random Forest": "#2563eb",
        "XGBoost": "#f59e0b",
        "ANN": "#9333ea"
    }

    best = comparison.loc[
        comparison["R2"].idxmax()
    ]

    st.success(
        f"Highest Overall R²: "
        f"{best['Model']} "
        f"({best['R2']:.4f})"
    )

    # Comparison charts
    for pair in [
        ("R2", "MAE"),
        ("RMSE", "RMSLE")
    ]:

        columns = st.columns(2)

        for col, metric in zip(columns, pair):

            with col:

                ranked = comparison.sort_values(
                    metric,
                    ascending=(metric != "R2")
                )

                fig = px.bar(
                    ranked,
                    x="Model",
                    y=metric,
                    color="Model",
                    color_discrete_map=colors,
                    text_auto=".4f",
                    title=f"{metric} Comparison"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=400,
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    # Complete model comparison table
    st.subheader("📋 Complete Model Comparison")

    st.dataframe(
        comparison.sort_values(
            "R2",
            ascending=False
        ).round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="⬇️ Download Model Comparison",
        data=comparison.to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()

    # Crop-wise evaluation
    st.subheader("🌾 Crop-Wise ANFIS Performance")

    selected_metric = st.selectbox(
        "Select Evaluation Metric",
        ["R2", "MAE", "RMSE"]
    )

    minimum_samples = st.number_input(
        "Minimum Testing Samples",
        min_value=2,
        value=10,
        step=1
    )

    filtered = crop_metrics[
        crop_metrics["Samples"] >= minimum_samples
    ].dropna(subset=[selected_metric])

    if filtered.empty:

        st.warning(
            "No matching crop records."
        )

    else:

        fig = px.bar(
            filtered.sort_values(selected_metric),
            x=selected_metric,
            y="Crop",
            orientation="h",
            color=selected_metric,
            color_continuous_scale=(
                "RdYlGn"
                if selected_metric == "R2"
                else "Greens_r"
            ),
            hover_data=["Samples"],
            title=f"Crop-Wise {selected_metric}"
        )

        fig.update_layout(
            template="plotly_white",
            height=max(
                450,
                len(filtered) * 28
            )
        )

        if selected_metric == "R2":

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="red"
            )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            filtered.round(4),
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        label="⬇️ Download Crop-Wise Results",
        data=crop_metrics.to_csv(index=False),
        file_name="crop_wise_metrics.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()

    # Evaluation metric explanations
    st.subheader("📚 Understanding Evaluation Metrics")

    with st.expander("R² Score"):

        st.write("""
        R² measures how well the model explains
        variation in actual crop yield.

        A value closer to 1 indicates a better fit.
        Negative values indicate performance worse
        than a constant mean baseline.
        """)

    with st.expander("Mean Absolute Error (MAE)"):

        st.write("""
        MAE measures the average absolute difference
        between actual and predicted crop yield.
        Lower values are preferred.
        """)

    with st.expander("Mean Squared Error (MSE)"):

        st.write("""
        MSE measures the average squared prediction
        error and penalizes larger errors.
        """)

    with st.expander("Root Mean Squared Error (RMSE)"):

        st.write("""
        RMSE is the square root of MSE.
        Lower values indicate smaller prediction errors.
        """)

    with st.expander("RMSLE"):

        st.write("""
        RMSLE measures prediction errors using
        logarithmically transformed values.
        Lower values are preferred.
        """)

    st.divider()

    # Research findings
    st.subheader("🔬 Research Findings")

    st.info("""
        ANFIS combines neural network learning
        with adaptive fuzzy inference.

        Random Forest achieved the highest overall
        R² score, while ANFIS provides fuzzy rule
        activations for examining predictions.

        ANFIS is the primary model because this
        project focuses on neuro-fuzzy intelligence.
    """)

    st.warning("""
        Overall evaluation metrics combine crops
        with different yield scales. Some crops
        have low or negative R² scores.

        R² is not classification accuracy.
        Further crop-wise validation is required.
    """)

# ==========================================
# PREDICTION HISTORY PAGE
# ==========================================



elif page == "📋 Prediction History":

    st.html("""
        <div class="hero">
            <div class="hero-tag">
                AGRICULTURAL PREDICTION RECORDS
            </div>

            <h1>Prediction History</h1>

            <p>
                Explore previously saved crop yield
                predictions, analyze historical results
                and download agricultural records.
            </p>
        </div>
    """)

    # Retrieve records from SQLite
    records = get_history()

    if records.empty:

        st.info(
            "No predictions available. "
            "Generate your first crop yield prediction."
        )

    else:

        # Statistics
        st.subheader("📊 Prediction Overview")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            stat_card(
                "📋",
                "Total Predictions",
                len(records)
            )

        with c2:
            stat_card(
                "🌾",
                "Crops Predicted",
                records["crop"].nunique()
            )

        with c3:
            stat_card(
                "🌍",
                "States Covered",
                records["state"].nunique()
            )

        with c4:
            stat_card(
                "⚡",
                "Average Rule Activation",
                f"{records['rule_strength'].mean():.2f}%"
            )

        st.divider()

        # Filters
        st.subheader("🔍 Search and Filter Predictions")

        c1, c2, c3 = st.columns(3)

        with c1:

            filter_crop = st.selectbox(
                "Filter by Crop",
                ["All Crops"] +
                sorted(records["crop"].unique())
            )

        with c2:

            filter_state = st.selectbox(
                "Filter by State",
                ["All States"] +
                sorted(records["state"].unique())
            )

        with c3:

            filter_year = st.selectbox(
                "Filter by Year",
                ["All Years"] +
                sorted(
                    records["year"].unique(),
                    reverse=True
                )
            )

        filtered = records.copy()

        if filter_crop != "All Crops":

            filtered = filtered[
                filtered["crop"] == filter_crop
            ]

        if filter_state != "All States":

            filtered = filtered[
                filtered["state"] == filter_state
            ]

        if filter_year != "All Years":

            filtered = filtered[
                filtered["year"] == filter_year
            ]

        if filtered.empty:

            st.warning(
                "No predictions match the selected filters."
            )

        else:

            st.success(
                f"{len(filtered)} prediction records found."
            )

            # Prediction charts
            st.subheader("📈 Prediction History Analytics")

            left, right = st.columns(2)

            with left:

                crop_counts = (
                    filtered["crop"]
                    .value_counts()
                    .reset_index()
                )

                crop_counts.columns = [
                    "Crop", "Predictions"
                ]

                fig = px.bar(
                    crop_counts,
                    x="Crop",
                    y="Predictions",
                    title="Predictions by Crop",
                    color="Predictions",
                    color_continuous_scale="Greens"
                )

                fig.update_layout(
                    template="plotly_white",
                    height=400,
                    coloraxis_showscale=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with right:

                state_counts = (
                    filtered["state"]
                    .value_counts()
                    .reset_index()
                )

                state_counts.columns = [
                    "State", "Predictions"
                ]

                fig = px.pie(
                    state_counts,
                    names="State",
                    values="Predictions",
                    title="Predictions by State",
                    hole=0.5,
                    color_discrete_sequence=(
                        px.colors.sequential.Greens_r
                    )
                )

                fig.update_layout(
                    template="plotly_white",
                    height=400
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # Fuzzy rule analysis
            st.subheader("🧠 Dominant Fuzzy Rule Analysis")

            rule_counts = (
                filtered["dominant_rule"]
                .value_counts()
                .reset_index()
            )

            rule_counts.columns = [
                "Rule", "Frequency"
            ]

            rule_counts["Rule"] = (
                "Rule " +
                rule_counts["Rule"].astype(str)
            )

            fig = px.bar(
                rule_counts,
                x="Rule",
                y="Frequency",
                title="Most Frequently Dominant Fuzzy Rules",
                color="Frequency",
                color_continuous_scale="Greens",
                text_auto=True
            )

            fig.update_layout(
                template="plotly_white",
                height=400,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "Rule frequency indicates how often "
                "a fuzzy rule was dominant in saved "
                "predictions, not prediction accuracy."
            )

            st.divider()

            # Prediction history table
            st.subheader("📋 Saved Prediction Records")

            display_data = filtered.rename(columns={
                "id": "ID",
                "crop": "Crop",
                "year": "Year",
                "season": "Season",
                "state": "State",
                "area": "Area (ha)",
                "rainfall": "Rainfall (mm)",
                "fertilizer": "Fertilizer",
                "pesticide": "Pesticide",
                "predicted_yield": "Predicted Yield",
                "dominant_rule": "Dominant Rule",
                "rule_strength": "Rule Activation (%)",
                "prediction_date": "Prediction Date"
            })

            st.dataframe(
                display_data.round(4),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Predicted yield uses the original "
                "dataset scale for each selected crop."
            )

            # Download prediction history
            st.download_button(
                label="⬇️ Download Prediction History",
                data=display_data.to_csv(index=False),
                file_name="agropredict_history.csv",
                mime="text/csv",
                use_container_width=True
            )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.html("""
        <div class="hero">
            <div class="hero-tag">
                MCA RESEARCH PROJECT
            </div>
            <h1>About AgroPredict AI</h1>
            <p>
                Intelligent Crop Yield Prediction Using
                Adaptive Neuro-Fuzzy Inference System
                for Data-Driven Agriculture.
            </p>
        </div>
    """)

    # Project overview
    st.subheader("🌱 Project Overview")

    st.write("""
    AgroPredict AI is an intelligent agricultural
    decision-support prototype developed using
    an Adaptive Neuro-Fuzzy Inference System (ANFIS).

    The system estimates crop yield using historical
    agricultural information, including crop type,
    cultivation area, rainfall, fertilizer, pesticide,
    season, state and crop year.

    It combines neural network learning with adaptive
    fuzzy inference to model complex relationships
    between agricultural parameters and crop yield.
    """)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        stat_card("📚", "Dataset Records", "19,689")

    with c2:
        stat_card("🌾", "Crop Varieties", "55")

    with c3:
        stat_card("🧠", "Fuzzy Rules", "32")

    with c4:
        stat_card("📅", "Dataset Period", "1997-2020")

    st.divider()

    # Problem statement
    st.subheader("🎯 Problem Statement")

    st.write("""
    Crop yield estimation is challenging because
    agricultural production depends on multiple
    interconnected environmental and cultivation
    factors.

    Traditional estimation methods may struggle
    to capture nonlinear relationships and uncertainty
    in agricultural data.

    This project investigates an adaptive neuro-fuzzy
    approach to crop yield prediction and evaluates
    its performance against other machine learning
    algorithms.
    """)

    st.divider()

    # Project objectives
    st.subheader("📌 Project Objectives")

    objectives = [
        "Develop an ANFIS-based crop yield prediction model.",
        "Analyze historical Indian agricultural datasets.",
        "Learn nonlinear relationships between input parameters.",
        "Compare ANFIS with ANN, Random Forest and XGBoost.",
        "Display adaptive fuzzy rule activations.",
        "Provide historical yield comparison and reliability warnings.",
        "Develop an interactive agricultural analytics dashboard.",
        "Generate downloadable prediction reports."
    ]

    for objective in objectives:
        st.markdown(f"✅ {objective}")

    st.divider()

    # Proposed methodology
    st.subheader("⚙️ Proposed Methodology")

    st.graphviz_chart("""
    digraph Workflow {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            nodesep=0.4,
            ranksep=0.5
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#dcfce7",
            color="#15803d",
            fontcolor="#14532d",
            fontname="Arial",
            margin=0.2
        ]

        edge [
            color="#15803d",
            penwidth=2
        ]

        A [label="Agricultural Dataset"]
        B [label="Data Cleaning and EDA"]
        C [label="Feature Encoding and Scaling"]
        D [label="Chronological Data Splitting"]
        E [label="ANFIS Model Training"]
        F [label="Model Evaluation and Comparison"]
        G [label="Crop Yield Prediction"]
        H [label="Fuzzy Rule Analysis"]
        I [label="Reliability and Historical Comparison"]
        J [label="Streamlit Dashboard and PDF Report"]

        A -> B -> C -> D -> E -> F
        F -> G -> H -> I -> J
    }
    """)

    st.divider()

    # ANFIS architecture
    st.subheader("🧠 ANFIS Architecture")

    st.write("""
    The implemented ANFIS model uses 96 transformed
    input features and 32 adaptive fuzzy rules.
    The model learns its parameters using PyTorch.
    """)

    st.graphviz_chart("""
    digraph ANFIS {

        graph [
            rankdir=TB,
            bgcolor="transparent",
            ranksep=0.5
        ]

        node [
            shape=box,
            style="rounded,filled",
            color="#15803d",
            fontname="Arial",
            fontcolor="#14532d",
            margin=0.2
        ]

        edge [
            color="#15803d",
            penwidth=2
        ]

        A [
            label="Agricultural Inputs",
            fillcolor="#bbf7d0"
        ]

        B [
            label="Preprocessing: 96 Features",
            fillcolor="#dcfce7"
        ]

        C [
            label="Layer 1: Fuzzification",
            fillcolor="#dcfce7"
        ]

        D [
            label="Layer 2: Fuzzy Rule Activation",
            fillcolor="#dcfce7"
        ]

        E [
            label="Layer 3: Normalization",
            fillcolor="#dcfce7"
        ]

        F [
            label="Layer 4: Consequent Calculation",
            fillcolor="#dcfce7"
        ]

        G [
            label="Layer 5: Output Aggregation",
            fillcolor="#dcfce7"
        ]

        H [
            label="Predicted Crop Yield",
            fillcolor="#86efac"
        ]

        A -> B -> C -> D -> E -> F -> G -> H
    }
    """)

    with st.expander("Understand the Five ANFIS Layers"):

        st.markdown("""
        **Layer 1 - Fuzzification**

        Calculates membership values for transformed
        input features.

        **Layer 2 - Rule Activation**

        Determines the activation strength of fuzzy rules.

        **Layer 3 - Normalization**

        Normalizes rule strengths relative to one another.

        **Layer 4 - Consequent Calculation**

        Calculates weighted rule outputs.

        **Layer 5 - Output Aggregation**

        Combines the rule outputs to produce
        the final crop yield estimate.
        """)

    st.divider()

    # Dataset information
    st.subheader("📊 Dataset Information")

    dataset_details = pd.DataFrame({
        "Parameter": [
            "Dataset Source",
            "Total Records",
            "Crop Varieties",
            "Historical Period",
            "Original Attributes",
            "Prediction Target",
            "Training Samples",
            "Validation Samples",
            "Testing Samples"
        ],
        "Description": [
            "Kaggle - Crop Yield in Indian States",
            "19,689",
            "55",
            "1997-2020",
            "10",
            "Yield",
            "16,440",
            "2,133",
            "1,116"
        ]
    })

    st.dataframe(
        dataset_details,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        "[View Original Kaggle Dataset]"
        "(https://www.kaggle.com/datasets/"
        "akshatgupta7/crop-yield-in-indian-states-dataset)"
    )

    st.info("""
    Production is excluded from the prediction inputs
    to prevent target leakage because recorded yield
    is closely related to production and cultivation area.
    """)

    st.divider()

    # Technologies
    st.subheader("💻 Tools and Technologies")

    technologies = [
        ("🐍", "Python", "Core programming language"),
        ("🔥", "PyTorch", "ANFIS model development"),
        ("📊", "Pandas", "Dataset processing and analysis"),
        ("🔢", "NumPy", "Numerical computations"),
        ("🤖", "Scikit-learn", "Preprocessing and evaluation"),
        ("⚡", "XGBoost", "Comparative machine learning model"),
        ("🌐", "Streamlit", "Interactive web application"),
        ("📈", "Plotly", "Interactive data visualization"),
        ("🗄️", "SQLite", "Prediction history storage"),
        ("📄", "ReportLab", "PDF report generation"),
        ("📓", "Jupyter Notebook", "EDA and model evaluation"),
        ("💻", "VS Code", "Development environment")
    ]

    for i in range(0, len(technologies), 3):

        columns = st.columns(3)

        for col, tech in zip(
            columns,
            technologies[i:i+3]
        ):

            with col:

                icon, name, description = tech

                stat_card(icon, name, name)

                st.caption(description)

    st.divider()

    # Research results
    st.subheader("🏆 Experimental Results")

    comparison = pd.read_csv(
        BASE_DIR / "models" / "model_comparison.csv"
    )

    fig = px.bar(
        comparison.sort_values("R2", ascending=False),
        x="Model",
        y="R2",
        color="Model",
        text_auto=".4f",
        title="Overall Model R² Comparison",
        color_discrete_map={
            "ANFIS": "#15803d",
            "Random Forest": "#2563eb",
            "XGBoost": "#f59e0b",
            "ANN": "#9333ea"
        }
    )

    fig.update_layout(
        template="plotly_white",
        height=400,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.success("""
    Random Forest achieved the highest overall R²
    in the experimental comparison. ANFIS remains
    the primary research model because the project
    investigates adaptive neuro-fuzzy inference
    and fuzzy rule activation analysis.
    """)

    st.divider()

    # Research contributions
    st.subheader("🔬 Project Contributions")

    st.markdown("""
    - Adaptive neuro-fuzzy crop yield prediction.
    - Chronological model evaluation.
    - Comparative evaluation of four algorithms.
    - Visualization of normalized fuzzy rule activations.
    - Crop-specific model performance analysis.
    - Historical agricultural input range validation.
    - Historical yield comparison.
    - Integrated prediction history and PDF reporting.
    """)

    st.divider()

    # Limitations
    st.subheader("⚠️ Research Limitations")

    st.warning("""
    The dataset contains historical information
    from 1997 to 2020.

    Model performance varies across crops, and
    some crops have low or negative R² scores.

    Overall evaluation metrics combine crops
    with different yield scales.

    Predictions for unsupported crop combinations,
    unusual inputs or future years may be unreliable.

    Fuzzy rule activation is not a calibrated
    prediction confidence score or causal explanation.

    The system is an academic prototype and should
    not be used as the sole basis for farming decisions.
    """)

    st.divider()

    # Future enhancements
    st.subheader("🚀 Future Enhancements")

    enhancements = [
        "Real-time weather API integration",
        "Soil nutrient and soil moisture analysis",
        "Satellite imagery integration",
        "IoT-based agricultural monitoring",
        "Crop-specific ANFIS model optimization",
        "Calibrated prediction uncertainty estimation",
        "Multilingual agricultural assistance",
        "Cloud deployment and mobile accessibility"
    ]

    for item in enhancements:
        st.markdown(f"🌿 {item}")

    st.divider()

    # Developer information
    st.html("""
        <div style="
            background: linear-gradient(
                135deg, #14532d, #166534
            );
            padding: 35px;
            border-radius: 20px;
            text-align: center;
            color: white;
        ">
            <h1 style="color: white;">
                👩‍💻 Project Developer
            </h1>

            <h2 style="color: white;">
                Ankitha K
            </h2>

            <p>
                Master of Computer Applications (MCA)
            </p>

            <p>
                Artificial Intelligence |
                Machine Learning |
                Smart Agriculture
            </p>

            <hr style="border-color: #86efac;">

            <h3 style="color: white;">
                AgroPredict AI
            </h3>

            <p>
                Academic Research Project
            </p>
        </div>
    """)



    
# ==========================================
# FOOTER
# ==========================================

st.html("""
    <div class="footer">
        🌱 AgroPredict AI |
        Intelligent Agriculture |
        MCA Academic Project
    </div>
""")
