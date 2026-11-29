import json
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATASET_PATH = DATA_DIR / "eval_dataset.json"
DB_PATH = DATA_DIR / "ecommerce.db"

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
try:
    cursor = conn.cursor()
    for item in dataset:
        rows = cursor.execute(item["sql"]).fetchall()
        print(
            f"[{item['id']}] ({item['difficulty']:<6} | {item['split']:<13}) "
            f"-> {len(rows)} rows | Sample: {rows[:1]}"
        )
finally:
    conn.close()