import json
import sqlite3
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, List, Tuple

import pandas as pd

# Ensure project root is on sys.path so `src.agent` imports cleanly from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import TextToSQLAgent, make_gemini_llm, make_ollama_llm

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

DB_PATH = str(DATA_DIR / "ecommerce.db")
SCHEMA_PATH = str(DATA_DIR / "schema_context.txt")
DATASET_PATH = str(DATA_DIR / "eval_dataset.json")
OUTPUT_REPORT_PATH = str(RESULTS_DIR / "benchmark_results.json")


def execute_gold_sql(db_path: str, sql: str) -> List[tuple]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return conn.cursor().execute(sql).fetchall()
    finally:
        conn.close()


def normalize_cell(val: Any) -> Any:
    if isinstance(val, float):
        return round(val, 2)
    return val


def normalize_rows(rows: List[tuple]) -> List[Tuple[Any, ...]]:
    return [tuple(normalize_cell(cell) for cell in row) for row in rows]


def is_execution_match(pred_rows: List[tuple], gold_rows: List[tuple]) -> bool:
    """Matches exact result sets OR valid column-subsets when gold SQL includes extra context columns."""
    norm_pred = normalize_rows(pred_rows)
    norm_gold = normalize_rows(gold_rows)

    if norm_pred == norm_gold:
        return True

    try:
        if sorted(norm_pred, key=str) == sorted(norm_gold, key=str):
            return True
    except TypeError:
        pass

    # Allow match when pred returns a strict subset of gold columns with identical row values
    if norm_pred and norm_gold and len(norm_pred) == len(norm_gold):
        pred_width = len(norm_pred[0])
        gold_width = len(norm_gold[0])
        if 0 < pred_width < gold_width:
            for col_idxs in combinations(range(gold_width), pred_width):
                projected_gold = [tuple(row[i] for i in col_idxs) for row in norm_gold]
                if norm_pred == projected_gold:
                    return True
                try:
                    if sorted(norm_pred, key=str) == sorted(projected_gold, key=str):
                        return True
                except TypeError:
                    pass

    return False


def run_ablation_benchmark(agent: TextToSQLAgent) -> None:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        full_dataset = json.load(f)

    # Evaluate ONLY on held-out unseen test questions
    test_items = [item for item in full_dataset if item.get("split") == "eval_test"]
    print(f"Loaded {len(test_items)} held-out test queries from '{DATASET_PATH}'.\n")

    configs = [
        {"name": "1_Zero_Shot_Baseline", "use_few_shot": False, "max_retries": 1, "semantic_audit": False},
        {"name": "2_Few_Shot_Only", "use_few_shot": True, "max_retries": 1, "semantic_audit": False},
        {"name": "3_Syntax_Self_Healing", "use_few_shot": True, "max_retries": 3, "semantic_audit": False},
        {"name": "4_Semantic_Self_Healing", "use_few_shot": True, "max_retries": 3, "semantic_audit": True},
    ]

    all_records = []

    for cfg in configs:
        print(f"=== Running Configuration: {cfg['name']} ===")
        agent.enable_semantic_audit = cfg["semantic_audit"]

        for item in test_items:
            gold_rows = execute_gold_sql(DB_PATH, item["sql"])

            t0 = time.perf_counter()
            res = agent.ask(
                question=item["question"],
                use_few_shot=cfg["use_few_shot"],
                max_retries=cfg["max_retries"],
                generate_summary=False,
            )
            latency_sec = round(time.perf_counter() - t0, 2)

            exec_match = res.success and is_execution_match(res.rows, gold_rows)
            status_icon = "PASS" if exec_match else ("ERR " if not res.success else "DIFF")
            print(
                f"  [{item['id']} | {item['difficulty']:<6}] {status_icon} "
                f"(Attempts: {res.attempts_used}, {latency_sec}s)"
            )

            all_records.append(
                {
                    "config": cfg["name"],
                    "id": item["id"],
                    "difficulty": item["difficulty"],
                    "question": item["question"],
                    "gold_sql": item["sql"],
                    "pred_sql": res.final_sql,
                    "syntax_valid": res.success,
                    "execution_match": exec_match,
                    "attempts_used": res.attempts_used,
                    "latency_sec": latency_sec,
                    "error_message": res.error_message,
                    "gold_sample": str(gold_rows[:2]),
                    "pred_sample": str(res.rows[:2]) if res.success else "N/A",
                }
            )
        print()

    df = pd.DataFrame(all_records)

    print("==========================================================")
    print("         ABLATION STUDY SUMMARY (EXECUTION ACCURACY)      ")
    print("==========================================================")
    summary = (
        df.groupby(["config", "difficulty"])["execution_match"]
        .mean()
        .mul(100)
        .round(1)
        .unstack(fill_value=0.0)
    )
    overall = df.groupby("config").agg(
        Overall_EX_Pct=("execution_match", lambda s: round(s.mean() * 100, 1)),
        Valid_SQL_Pct=("syntax_valid", lambda s: round(s.mean() * 100, 1)),
        Avg_Attempts=("attempts_used", lambda s: round(s.mean(), 2)),
        Avg_Latency_Sec=("latency_sec", lambda s: round(s.mean(), 2)),
    )
    report_table = summary[["Easy", "Medium", "Hard"]].join(overall)
    print(report_table.to_string())
    print("==========================================================\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_records, f, indent=2)
    print(f"Saved detailed per-question trace and failure analysis to '{OUTPUT_REPORT_PATH}'.")


if __name__ == "__main__":
    llm = make_ollama_llm(model="qwen2.5-coder:3b", num_predict=700)

    sql_agent = TextToSQLAgent(
        db_path=DB_PATH,
        schema_path=SCHEMA_PATH,
        dataset_path=DATASET_PATH,
        llm_fn=llm,
        top_k=2,
        max_retries=3,
        enable_semantic_audit=True,
    )
    run_ablation_benchmark(sql_agent)