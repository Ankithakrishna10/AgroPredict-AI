
import sqlite3
import pandas as pd

from pathlib import Path
from datetime import datetime

# Database path
BASE_DIR = Path(__file__).resolve().parent.parent

DB_DIR = BASE_DIR / "database"

DB_DIR.mkdir(exist_ok=True)

DB_PATH = DB_DIR / "agropredict.db"


# Create database table
def init_db():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                crop TEXT NOT NULL,
                year INTEGER,
                season TEXT,
                state TEXT,
                area REAL,
                rainfall REAL,
                fertilizer REAL,
                pesticide REAL,
                predicted_yield REAL,
                dominant_rule INTEGER,
                rule_strength REAL,
                prediction_date TEXT
            )
        """)


# Save prediction
def save_prediction(
    crop, year, season, state,
    area, rainfall, fertilizer,
    pesticide, result
):

    init_db()

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO predictions (
                crop, year, season, state,
                area, rainfall, fertilizer,
                pesticide, predicted_yield,
                dominant_rule, rule_strength,
                prediction_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            crop,
            year,
            season,
            state,
            area,
            rainfall,
            fertilizer,
            pesticide,
            result["predicted_yield"],
            result["dominant_rule"],
            result["rule_strength"],
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        ))


# Retrieve prediction history
def get_history():

    init_db()

    with sqlite3.connect(DB_PATH) as conn:

        history = pd.read_sql_query(
            """
            SELECT * FROM predictions
            ORDER BY id DESC
            """,
            conn
        )

    return history


# Delete individual prediction
def delete_prediction(prediction_id):

    init_db()

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute(
            "DELETE FROM predictions WHERE id = ?",
            (prediction_id,)
        )


# Test database
if __name__ == "__main__":

    init_db()

    print("===== AGROPREDICT AI DATABASE =====")

    print("Database Created Successfully!")

    print("Database Location:", DB_PATH)

    history = get_history()

    print("Total Saved Predictions:", len(history))

    print("\nDatabase Working Successfully!")
