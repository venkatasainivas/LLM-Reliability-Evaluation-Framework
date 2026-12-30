
import sqlite3
from pathlib import Path


DATABASE_PATH = Path("data/evaluation_history.db")


def get_database_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    return connection

def create_evaluation_table():
    connection = get_database_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            expected_answer TEXT,
            generated_answer TEXT,
            correctness REAL,
            relevance REAL,
            faithfulness REAL,
            latency REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()

    print("Evaluation table created successfully!")


def save_evaluation(
    question,
    expected_answer,
    generated_answer,
    correctness,
    relevance,
    faithfulness,
    latency
):
    connection = get_database_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO evaluations (
            question,
            expected_answer,
            generated_answer,
            correctness,
            relevance,
            faithfulness,
            latency
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        question,
        expected_answer,
        generated_answer,
        correctness,
        relevance,
        faithfulness,
        latency
    ))

    connection.commit()
    connection.close()

    print("Evaluation saved successfully!")


import pandas as pd


def get_evaluation_history():
    connection = get_database_connection()

    query = """
        SELECT *
        FROM evaluations
        ORDER BY created_at DESC
    """

    results_df = pd.read_sql_query(query, connection)

    connection.close()

    return results_df
