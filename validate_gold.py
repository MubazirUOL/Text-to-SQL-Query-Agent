import json
import sqlite3

with open("eval_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

conn = sqlite3.connect("file:ecommerce.db?mode=ro", uri=True)
cursor = conn.cursor()

for item in dataset:
    rows = cursor.execute(item["sql"]).fetchall()
    print(f"[{item['id']}] ({item['difficulty']:<6} | {item['split']:<13}) -> {len(rows)} rows | Sample: {rows[:1]}")

conn.close()