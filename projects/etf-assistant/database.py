"""Read-only SQLite connection for generated SQL."""
import os
import sqlite3
from pathlib import Path

DB_PATH = Path(os.getenv("ETF_DB_PATH", str(Path(__file__).parent / "etf_database.db"))).resolve()


def connect_readonly():
    if not DB_PATH.is_file():
        raise FileNotFoundError("Run python create_sample_db.py before starting the demo")
    return sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)


def open_database():
    from sqlalchemy import create_engine
    from langchain_community.utilities import SQLDatabase
    return SQLDatabase(create_engine("sqlite://", creator=connect_readonly))
