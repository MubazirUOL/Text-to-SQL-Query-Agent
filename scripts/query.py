import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "ecommerce.db"

# Connect in read-only mode so it never creates an empty DB if the path is missing
with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM categories;")

    rows = cursor.fetchall()
    for row in rows:
        print(row)