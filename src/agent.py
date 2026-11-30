import json
import os

# Force offline mode for cached Hugging Face models to prevent ~45s network retry stalls
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DEFAULT_DB_PATH = str(DATA_DIR / "ecommerce.db")
DEFAULT_SCHEMA_PATH = str(DATA_DIR / "schema_context.txt")
DEFAULT_DATASET_PATH = str(DATA_DIR / "eval_dataset.json")

# Block any mutating or system-level SQLite commands
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|CREATE|REINDEX)\b",
    re.IGNORECASE,
)

# Allow standard SELECT queries as well as Common Table Expressions (WITH ... SELECT)
VALID_START_PATTERN = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)

# Domain & SQLite syntax rules injected alongside the schema
SCHEMA_BUSINESS_RULES = """-- Business & SQLite Rules:
-- 1. orders.discount_amount is a fixed dollar amount subtracted ONCE per order (NOT a percentage; never write 1 - discount_amount).
-- 2. Net order revenue = SUM(oi.quantity * oi.unit_price_at_purchase) - o.discount_amount (aggregate per order_id in a CTE first to avoid join duplication).
-- 3. For share/percentage of total across groups, use a window function: ROUND(100.0 * metric / SUM(metric) OVER (), 2).
-- 4. When self-joining order_items (oi1, oi2), join products twice (p1 and p2) for each product_id.
-- 5. Filter WHERE o.status = 'Delivered' whenever a question asks about delivered revenue, sales, or profit.
-- 6. To compare a row against a group average (e.g., unit_price > category average), use a correlated subquery in WHERE, NOT HAVING without GROUP BY.
-- 7. If a question asks for "top" or "best" entity without specifying a metric (e.g., "top category"), rank by total gross delivered revenue: SUM(oi.quantity * oi.unit_price_at_purchase) WHERE o.status = 'Delivered'.
-- 8. SQLite has NO QUARTER() function. Filter quarters using strftime('%m', col): Q1=('01','02','03'), Q2=('04','05','06'), Q3=('07','08','09'), Q4=('10','11','12')."""


@dataclass
class AttemptRecord:
    attempt: int
    sql: str
    success: bool
    error: Optional[str] = None


@dataclass
class AgentResult:
    question: str
    success: bool
    final_sql: str
    columns: List[str] = field(default_factory=list)
    rows: List[tuple] = field(default_factory=list)
    attempts_used: int = 0
    retrieved_examples: List[Dict[str, Any]] = field(default_factory=list)
    trace: List[AttemptRecord] = field(default_factory=list)
    natural_language_answer: Optional[str] = None
    error_message: Optional[str] = None


class FewShotRetriever:
    """Embeds only the 'few_shot_pool' split from eval_dataset.json to prevent test leakage."""

    def __init__(
        self,
        dataset_path: str = DEFAULT_DATASET_PATH,
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.dataset_path = dataset_path
        with open(dataset_path, "r", encoding="utf-8") as f:
            full_data = json.load(f)

        self.pool = [item for item in full_data if item.get("split") == "few_shot_pool"]
        if not self.pool:
            raise ValueError(f"No items with split='few_shot_pool' found in {dataset_path}")

        try:
            self.encoder = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            os.environ["HF_HUB_OFFLINE"] = "0"
            os.environ["TRANSFORMERS_OFFLINE"] = "0"
            self.encoder = SentenceTransformer(model_name)

        self._rebuild_index()

    def _rebuild_index(self) -> None:
        questions = [item["question"] for item in self.pool]
        self.embeddings = self.encoder.encode(questions, normalize_embeddings=True)

    def add_verified_example(
        self, question: str, sql: str, difficulty: str = "Medium"
    ) -> str:
        """Saves a human-verified (question, sql) pair to few_shot_pool and updates the index."""
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            full_data = json.load(f)

        existing_ids = {item.get("id", "") for item in full_data}
        idx = 1
        while f"FH_FB_{idx:02d}" in existing_ids:
            idx += 1
        new_id = f"FH_FB_{idx:02d}"

        new_entry = {
            "id": new_id,
            "split": "few_shot_pool",
            "difficulty": difficulty,
            "question": question.strip(),
            "sql": sql.strip(),
        }
        full_data.append(new_entry)

        with open(self.dataset_path, "w", encoding="utf-8") as f:
            json.dump(full_data, f, indent=2)

        self.pool.append(new_entry)
        self._rebuild_index()
        return new_id

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        query_vec = self.encoder.encode([query], normalize_embeddings=True)[0]
        scores = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            item = self.pool[int(idx)]
            results.append(
                {
                    "id": item["id"],
                    "difficulty": item["difficulty"],
                    "question": item["question"],
                    "sql": item["sql"],
                    "similarity": round(float(scores[int(idx)]), 4),
                }
            )
        return results


def make_ollama_llm(
    model: str = "qwen2.5-coder:3b",
    base_url: str = "http://localhost:11434",
    num_predict: int = 450,
    stop: Optional[List[str]] = None,
) -> Callable[[str, float], str]:
    """Returns a callable LLM function backed by a local Ollama server."""

    def call_ollama(prompt: str, temperature: float = 0.0) -> str:
        options: Dict[str, Any] = {
            "temperature": temperature,
            "num_predict": num_predict,
        }
        if stop:
            options["stop"] = stop

        response = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "30m",
                "options": options,
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["response"]

    return call_ollama


def make_gemini_llm(
    model: str = "gemini-3.5-flash-lite", api_key: Optional[str] = None
) -> Callable[[str, float], str]:
    """Returns a callable LLM function backed by the Google GenAI SDK."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY"))

    def call_gemini(prompt: str, temperature: float = 0.0) -> str:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return response.text or ""

    return call_gemini


class TextToSQLAgent:
    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        schema_path: str = DEFAULT_SCHEMA_PATH,
        dataset_path: str = DEFAULT_DATASET_PATH,
        llm_fn: Optional[Callable[..., str]] = None,
        top_k: int = 2,
        max_retries: int = 3,
        enable_semantic_audit: bool = True,
    ):
        self.db_path = db_path
        self.top_k = top_k
        self.max_retries = max_retries
        self.enable_semantic_audit = enable_semantic_audit
        self.llm_fn = llm_fn or make_ollama_llm(stop=[";", "```"])
        self.schema_context = self._load_schema(schema_path)
        self.retriever = FewShotRetriever(dataset_path=dataset_path)

    def _call_llm(self, prompt: str, temperature: float = 0.0) -> str:
        """Supports both (prompt, temperature) and legacy (prompt) callables."""
        try:
            return self.llm_fn(prompt, temperature)
        except TypeError:
            return self.llm_fn(prompt)

    def _get_db_date_range_note(self) -> str:
        try:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            row = conn.execute(
                "SELECT MIN(DATE(order_date)), MAX(DATE(order_date)) FROM orders;"
            ).fetchone()
            conn.close()
            if row and row[0] and row[1]:
                return f"-- Database Date Coverage: orders.order_date spans {row[0]} to {row[1]}."
        except sqlite3.Error:
            pass
        return ""

    def _load_schema(self, schema_path: str) -> str:
        if os.path.exists(schema_path):
            with open(schema_path, "r", encoding="utf-8") as f:
                raw_schema = f.read()
        else:
            conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            cursor = conn.cursor()
            tables = cursor.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
            blocks = []
            for name, ddl in tables:
                samples = cursor.execute(f"SELECT * FROM {name} LIMIT 3;").fetchall()
                blocks.append(f"{ddl};\n-- Sample rows: {samples}")
            conn.close()
            raw_schema = "\n\n".join(blocks)

        date_note = self._get_db_date_range_note()
        header = f"{SCHEMA_BUSINESS_RULES}\n{date_note}".strip()
        return f"{header}\n\n{raw_schema}"

    @staticmethod
    def _clean_sql(raw_output: str) -> str:
        """Extracts clean SQL if the LLM wraps output in markdown fences or prose."""
        text = raw_output.strip()
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1).strip()

        match = re.search(r"\b(WITH|SELECT)\b", text, re.IGNORECASE)
        if match and match.start() > 0:
            text = text[match.start():].strip()

        return text

    @staticmethod
    def _validate_read_only(sql: str) -> None:
        if not sql:
            raise ValueError("LLM returned an empty SQL string.")
        if FORBIDDEN_SQL_PATTERN.search(sql):
            raise ValueError(f"Security guardrail blocked forbidden SQL keyword in query: {sql}")
        if not VALID_START_PATTERN.match(sql):
            raise ValueError(f"Query must start with SELECT or WITH (CTE). Got: {sql}")

    @staticmethod
    def _audit_semantics(question: str, sql: str, rows: List[tuple]) -> Optional[str]:
        """
        Detects silent semantic and business-rule errors on queries that execute without SQLite crashes.
        Returns a targeted diagnostic critique if a flaw is found, otherwise None.
        """
        q_lower = question.lower()
        sql_upper = sql.upper()

        # 1. Missing 'Delivered' status filter when question asks for delivered metrics
        if "delivered" in q_lower and "'DELIVERED'" not in sql_upper:
            return (
                "Semantic Audit Warning: The question asks specifically about delivered orders, "
                "but the SQL is missing `WHERE o.status = 'Delivered'`."
            )

        # 2. Treating flat dollar discount_amount as a percentage
        if re.search(r"1\s*-\s*(?:\w+\.)?discount_amount", sql, re.IGNORECASE) or re.search(
            r"discount_amount\s*/\s*100", sql, re.IGNORECASE
        ):
            return (
                "Semantic Audit Warning: `orders.discount_amount` is a flat dollar amount, NOT a percentage. "
                "Subtract `o.discount_amount` directly instead of multiplying by `(1 - discount_amount)`."
            )

        # 3. Subtracting order-level discount_amount directly on joined order_items without CTE/order grouping
        if (
            "DISCOUNT_AMOUNT" in sql_upper
            and "ORDER_ITEMS" in sql_upper
            and "WITH " not in sql_upper
        ):
            return (
                "Semantic Audit Warning: Subtracting `o.discount_amount` directly while joined to `order_items` "
                "multiplies the order discount across every line item. Aggregate `SUM(oi.quantity * oi.unit_price_at_purchase) - o.discount_amount` "
                "grouped by `o.order_id` inside a CTE first."
            )

        # 4. Share / percentage of total across groups missing window function OVER ()
        if ("share" in q_lower or "percentage of total" in q_lower) and "OVER" not in sql_upper:
            return (
                "Semantic Audit Warning: Calculating share/percentage of total requires a window function "
                "denominator: `ROUND(100.0 * metric / SUM(metric) OVER (), 2)`."
            )

        # 5. Using HAVING with an aggregate when there is no GROUP BY
        if "HAVING" in sql_upper and "GROUP BY" not in sql_upper:
            return (
                "Semantic Audit Warning: `HAVING` cannot be used without `GROUP BY`. To compare a row value "
                "against a category/group average, use a correlated subquery in `WHERE`."
            )

        # 6. Unexpected empty result set (skip retry if query already uses valid strftime/LIKE filters
        #    so out-of-range dates like 2026 return immediately instead of wasting 2 extra LLM calls)
        allows_empty = any(
            w in q_lower
            for w in ["zero", "never", "no ", "none", "without", "0 ", "inactive", "churned"]
        )
        has_date_filter = "STRFTIME" in sql_upper or "ORDER_DATE" in sql_upper
        if len(rows) == 0 and not allows_empty and not has_date_filter:
            return (
                "Semantic Audit Warning: Query executed with 0 rows. Check exact string casing "
                "(e.g., 'Delivered', 'Platinum', 'Electronics') or overly restrictive JOIN/WHERE conditions."
            )

        return None

    def _build_initial_prompt(self, question: str, examples: List[Dict[str, Any]]) -> str:
        few_shot_block = ""
        if examples:
            formatted = []
            for ex in examples:
                formatted.append(f"Question: {ex['question']}\nSQL: {ex['sql']}")
            few_shot_block = (
                "\n### Reference Examples (Similar Verified Queries)\n"
                + "\n\n".join(formatted)
                + "\n"
            )

        return (
            "You are an expert SQLite data engineer. Convert the user's natural-language question "
            "into a single, accurate SQLite query using ONLY the tables and columns in the schema below.\n\n"
            "Rules:\n"
            "1. Output ONLY raw executable SQLite SQL—no markdown fences, no explanations.\n"
            "2. Use SQLite date functions such as strftime('%Y', col) or julianday(col). SQLite has NO QUARTER() function.\n"
            "3. Match exact categorical string values shown in the schema comments.\n"
            "4. Follow all Business & SQLite Rules listed at the top of the schema.\n"
            "5. Include deterministic ORDER BY tie-breakers when ranking or limiting rows.\n\n"
            f"### Database Schema\n{self.schema_context}\n"
            f"{few_shot_block}\n"
            f"### Target Question\nQuestion: {question}\nSQL:"
        )

    def _build_repair_prompt(self, base_prompt: str, trace: List[AttemptRecord]) -> str:
        history_blocks = []
        for rec in trace:
            extra_hint = ""
            if rec.error:
                err_lower = rec.error.lower()
                if "no such column" in err_lower:
                    extra_hint = (
                        "\nHint: You referenced a column on the wrong table alias or forgot a JOIN. "
                        "Check the DDL above to see which table owns that column, add the required JOIN(s), "
                        "and include a GROUP BY clause if using COUNT/SUM."
                    )
                elif "misuse of aggregate" in err_lower:
                    extra_hint = (
                        "\nHint: Aggregate functions (COUNT, SUM, AVG) cannot appear inside WHERE or without a proper GROUP BY."
                    )
                elif "no such function: quarter" in err_lower:
                    extra_hint = (
                        "\nHint: SQLite does NOT have a QUARTER() function. Use strftime('%m', order_date) IN ('07','08','09') for Q3, etc."
                    )
            history_blocks.append(
                f"--- Failed Attempt {rec.attempt} ---\n"
                f"Generated SQL:\n{rec.sql}\n"
                f"Issue Detected:\n{rec.error}{extra_hint}"
            )
        return (
            f"{base_prompt}\n\n"
            "Your previous SQL attempt(s) had a syntax, schema, or business-rule error. "
            "Do NOT repeat the same SQL. Fix the exact issue described below and return ONLY the corrected SQLite query.\n\n"
            + "\n\n".join(history_blocks)
            + "\n\nCorrected SQL:"
        )

    def _execute_read_only(self, sql: str) -> tuple[List[str], List[tuple]]:
        self._validate_read_only(sql)
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            cursor = conn.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return columns, rows
        finally:
            conn.close()

    @staticmethod
    def _format_rows_for_summary(rows: List[tuple]) -> List[tuple]:
        """Pre-formats floats deterministically in Python to prevent LLM comma/decimal hallucinations."""
        formatted_rows = []
        for row in rows:
            formatted_row = tuple(
                f"{cell:,.2f}" if isinstance(cell, float) else cell for cell in row
            )
            formatted_rows.append(formatted_row)
        return formatted_rows

    def _summarize_answer(self, question: str, sql: str, columns: List[str], rows: List[tuple]) -> str:
        # Fast deterministic response when 0 rows or all-NULL aggregate rows are returned
        if not rows or all(all(cell is None for cell in row) for row in rows):
            return (
                "No matching records were found in the database for that query or time period "
                "(check the database date range in the Schema Context tab)."
            )

        preview_rows = self._format_rows_for_summary(rows[:15])
        prompt = (
            "Summarize the SQL query result in 1-2 clear, concise sentences answering the user's question. "
            "Copy numbers verbatim from the rows without altering decimal places or comma positions.\n\n"
            f"Question: {question}\n"
            f"Executed SQL: {sql}\n"
            f"Columns: {columns}\n"
            f"Rows (showing {len(preview_rows)} of {len(rows)}): {preview_rows}\n\n"
            "Answer:"
        )
        return self._call_llm(prompt, temperature=0.0).strip()

    def ask(
        self,
        question: str,
        use_few_shot: bool = True,
        max_retries: Optional[int] = None,
        generate_summary: bool = False,
    ) -> AgentResult:
        retries = max_retries if max_retries is not None else self.max_retries
        retrieved = self.retriever.retrieve(question, top_k=self.top_k) if use_few_shot else []
        base_prompt = self._build_initial_prompt(question, retrieved)

        trace: List[AttemptRecord] = []
        last_sql = ""

        for attempt in range(1, retries + 1):
            prompt = base_prompt if attempt == 1 else self._build_repair_prompt(base_prompt, trace)
            temp = 0.0 if attempt == 1 else 0.35
            raw_response = self._call_llm(prompt, temperature=temp)
            sql = self._clean_sql(raw_response)
            last_sql = sql

            try:
                columns, rows = self._execute_read_only(sql)

                # Run semantic & business-rule audit if retries remain
                if self.enable_semantic_audit and attempt < retries:
                    critique = self._audit_semantics(question, sql, rows)
                    if critique:
                        trace.append(
                            AttemptRecord(attempt=attempt, sql=sql, success=False, error=critique)
                        )
                        continue

                trace.append(AttemptRecord(attempt=attempt, sql=sql, success=True))

                summary = None
                if generate_summary:
                    summary = self._summarize_answer(question, sql, columns, rows)

                return AgentResult(
                    question=question,
                    success=True,
                    final_sql=sql,
                    columns=columns,
                    rows=rows,
                    attempts_used=attempt,
                    retrieved_examples=retrieved,
                    trace=trace,
                    natural_language_answer=summary,
                )
            except (sqlite3.Error, sqlite3.Warning, ValueError) as err:
                trace.append(AttemptRecord(attempt=attempt, sql=sql, success=False, error=str(err)))

        return AgentResult(
            question=question,
            success=False,
            final_sql=last_sql,
            attempts_used=retries,
            retrieved_examples=retrieved,
            trace=trace,
            error_message=trace[-1].error if trace else "Unknown execution failure",
        )


if __name__ == "__main__":
    llm = make_ollama_llm(model="qwen2.5-coder:3b", stop=[";", "```"])

    agent = TextToSQLAgent(
        db_path=DEFAULT_DB_PATH,
        schema_path=DEFAULT_SCHEMA_PATH,
        dataset_path=DEFAULT_DATASET_PATH,
        llm_fn=llm,
        top_k=2,
        max_retries=3,
        enable_semantic_audit=True,
    )

    sample_q = "What are the top 3 categories by total delivered revenue in 2025?"
    result = agent.ask(sample_q, use_few_shot=True, generate_summary=True)

    print(f"Question      : {result.question}")
    print(f"Success       : {result.success} (Attempts: {result.attempts_used})")
    print(f"Retrieved IDs : {[ex['id'] for ex in result.retrieved_examples]}")
    print(f"Final SQL     :\n{result.final_sql}\n")
    print(f"Columns       : {result.columns}")
    print(f"Rows          : {result.rows}")
    print(f"Summary       : {result.natural_language_answer}")