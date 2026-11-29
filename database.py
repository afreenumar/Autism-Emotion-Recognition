
import sqlite3
from pathlib import Path
from datetime import datetime

# ==========================================================
# DATABASE LOCATION
# ==========================================================

PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER / "data"
DATABASE_PATH = DATA_FOLDER / "emotion_history.db"


# ==========================================================
# 1. CONNECT TO DATABASE
# ==========================================================

def get_connection():
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ==========================================================
# 2. CREATE DATABASE TABLE
# ==========================================================

def initialize_database():

    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            created_at TEXT NOT NULL,
            input_type TEXT NOT NULL,
            emotion TEXT NOT NULL,
            confidence REAL NOT NULL,
            face_index INTEGER DEFAULT 1
        )
    """)

    connection.commit()
    connection.close()


# ==========================================================
# 3. SAVE AN ANALYSIS
# ==========================================================

def save_analysis(
    emotion,
    confidence,
    input_type="Image",
    session_id=None,
    face_index=1
):

    connection = get_connection()

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    cursor = connection.execute("""
        INSERT INTO analysis_history
        (session_id, created_at, input_type, emotion,
         confidence, face_index)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        created_at,
        input_type,
        emotion,
        float(confidence),
        int(face_index)
    ))

    connection.commit()
    record_id = cursor.lastrowid
    connection.close()

    return record_id


# ==========================================================
# 4. RETRIEVE ALL SAVED ANALYSES
# ==========================================================

def get_all_analyses():

    connection = get_connection()

    rows = connection.execute("""
        SELECT *
        FROM analysis_history
        ORDER BY created_at DESC, id DESC
    """).fetchall()

    connection.close()

    return [dict(row) for row in rows]


# ==========================================================
# 5. DELETE ONE ANALYSIS
# ==========================================================

def delete_analysis(record_id):

    connection = get_connection()

    connection.execute("""
        DELETE FROM analysis_history
        WHERE id = ?
    """, (int(record_id),))

    connection.commit()
    connection.close()


# ==========================================================
# 6. CLEAR ALL ANALYSIS HISTORY
# ==========================================================

def clear_history():

    connection = get_connection()

    connection.execute("""
        DELETE FROM analysis_history
    """)

    connection.commit()
    connection.close()


# ==========================================================
# 7. COUNT SAVED ANALYSES
# ==========================================================

def get_analysis_count():

    connection = get_connection()

    result = connection.execute("""
        SELECT COUNT(*) AS total
        FROM analysis_history
    """).fetchone()

    connection.close()

    return result["total"]


# ==========================================================
# 8. INITIALIZE DATABASE WHEN MODULE IS IMPORTED
# ==========================================================

initialize_database()
