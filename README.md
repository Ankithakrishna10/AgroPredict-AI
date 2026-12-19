
# 🌱 AgroPredict AI

## Crop Yield Prediction Using Adaptive Neuro-Fuzzy Inference System (ANFIS)

AgroPredict AI is an intelligent agricultural decision-support
prototype developed as an MCA academic research project.

The system combines neural network learning and fuzzy inference
to estimate crop yield using historical agricultural data.

## 🚀 Project Features

- Interactive agricultural dashboard
- ANFIS-based crop yield prediction
- Adaptive fuzzy rule visualization
- Historical yield comparison
- Agricultural input validation
- Crop-specific model reliability analysis
- Interactive crop analytics
- Four-model performance comparison
- SQLite prediction history
- Downloadable PDF prediction reports

## 📊 Dataset Information

- Total records: 19,689
- Crop varieties: 55
- Historical period: 1997–2020
- Transformed input features: 96
- Adaptive fuzzy rules: 32

Dataset source:
https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset

## 🧠 System Architecture

```mermaid
graph TD
    A[Agricultural Dataset] --> B[Data Preprocessing]
    B --> C[Feature Encoding and Scaling]
    C --> D[Chronological Data Splitting]
    D --> E[ANFIS Model Training]
    E --> F[Model Evaluation]
    F --> G[Crop Yield Prediction]
    G --> H[Fuzzy Rule Analysis]
    H --> I[Reliability Analysis]
    I --> J[Streamlit Dashboard]
    J --> K[PDF Report]
    J --> L[SQLite Database]
```

## 📈 Experimental Results

| Model | R2 Score | MAE | RMSE |
|---|---:|---:|---:|
| ANFIS | 0.8598 | 24.3561 | 315.5633 |
| ANN | 0.9115 | 18.3869 | 250.6499 |
| XGBoost | 0.9270 | 15.6223 | 227.7630 |
| Random Forest | 0.9602 | 12.2507 | 168.1901 |

Random Forest achieved the highest overall R2 score.
ANFIS is the primary research model because of its
adaptive neuro-fuzzy inference and rule activation analysis.

## 💻 Technologies Used

- Python
- PyTorch
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- Streamlit
- Plotly
- SQLite
- ReportLab
- Jupyter Notebook
- Visual Studio Code

## 📁 Project Structure

```text
AgroPredict-AI/
├── .streamlit/
├── assets/
├── dataset/
├── models/
├── notebooks/
├── src/
│   ├── preprocess.py
│   ├── anfis.py
│   ├── train_model.py
│   ├── compare_models.py
│   ├── predict.py
│   ├── explain.py
│   ├── database.py
│   ├── validation.py
│   └── report_generator.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Execution
python src/preprocess.py
python src/train_model.py
python src/compare_models.py
Clone the repository:

```bash
git clone https://github.com/Sinchan102004/AgroPredict-AI.git
cd AgroPredict-AI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Obtain the required dataset from the original Kaggle source
if it is not included in the repository, and run preprocessing
to generate the cleaned dataset.

Run the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## ⚠️ Research Limitations

- Historical dataset covers 1997–2020.
- Model performance varies across crops.
- Future predictions may be unreliable.
- Overall metrics combine different crop yield scales.
- Fuzzy rule activation is not prediction confidence.
- This application is an academic research prototype.

## 🔮 Future Enhancements

- Real-time weather integration
- Satellite imagery analysis
- IoT-based agricultural monitoring
- Soil nutrient analysis
- Crop-specific ANFIS optimization
- Cloud deployment
- Multilingual agricultural assistance

## 👩‍💻 Developer

**Ankitha K**

Master of Computer Applications (MCA)

Artificial Intelligence | Machine Learning | Smart Agriculture

---

🌱 AgroPredict AI — Intelligent Agriculture
