import os
import time
from typing import Optional

import psycopg2


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/ml_monitoring"
)


def get_connection():
    return psycopg2.connect(DATABASE_URL)


def wait_for_database(max_retries: int = 30, delay_seconds: int = 2):
    for attempt in range(1, max_retries + 1):
        try:
            connection = get_connection()
            connection.close()
            print("Konekcija sa PostgreSQL bazom je uspešna.")
            return
        except Exception as error:
            print(f"Baza još nije spremna. Pokušaj {attempt}/{max_retries}. Greška: {error}")
            time.sleep(delay_seconds)

    raise RuntimeError("Nije moguće povezati se sa PostgreSQL bazom.")


def init_database():
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS predictions (
        id SERIAL PRIMARY KEY,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        actual_class INTEGER NULL,
        predicted_class INTEGER NULL,
        is_correct BOOLEAN NULL,
        latency_ms DOUBLE PRECISION NOT NULL,
        status VARCHAR(20) NOT NULL,
        error_message TEXT NULL
    );
    """

    connection = get_connection()

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(create_table_sql)
        print("Tabela predictions je spremna.")
    finally:
        connection.close()


def insert_prediction(
    actual_class: Optional[int],
    predicted_class: Optional[int],
    is_correct: Optional[bool],
    latency_ms: float,
    status: str,
    error_message: Optional[str] = None
):
    insert_sql = """
    INSERT INTO predictions (
        actual_class,
        predicted_class,
        is_correct,
        latency_ms,
        status,
        error_message
    )
    VALUES (%s, %s, %s, %s, %s, %s);
    """

    connection = get_connection()

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    insert_sql,
                    (
                        actual_class,
                        predicted_class,
                        is_correct,
                        latency_ms,
                        status,
                        error_message
                    )
                )
    finally:
        connection.close()