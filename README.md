# 🔍 Self-Healing Text-to-SQL Query Agent

A production-oriented **Text-to-SQL Query Agent** that translates natural-language business questions into safe, executable SQLite queries. Built with **semantic few-shot retrieval**, **syntax + semantic self-healing retries**, **human-in-the-loop few-shot memory**, **read-only SQL security guardrails**, and an **interactive Streamlit analytics dashboard**.

---

## 🏗️ System Architecture

```text
Natural Language Question
         │
         ▼
┌────────────────────────────────────────┐
│ 1. Semantic Few-Shot Retriever         │  ◄── all-MiniLM-L6-v2 (Offline Cached)
│    Retrieves Top-2 verified SQL pairs  │      Strict split isolation ('few_shot_pool')
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 2. Prompt & Schema Context Builder     │  ◄── DDL + Business Rules + Categorical Enums
│    Constructs grounded SQLite prompt   │      (data/schema_context.txt)
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 3. SQL Generation (LLM Backend)        │  ◄── Local Ollama (qwen2.5-coder:3b, num_predict=700)
│    Attempt 1: temp=0.0 (Deterministic) │      or Cloud Gemini API
│    Attempts 2–3: temp=0.35 (Repair)    │
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 4. Read-Only Guardrail & SQLite Sandbox│  ◄── Regex blocks DROP/DELETE/UPDATE/INSERT/ALTER
│    + Deterministic Semantic Rule Audit │      Opens DB in ?mode=ro URI mode
└──────────┬──────────────────┬──────────┘
           │ Syntax/Rule Error│ Valid & Audited
           ▼                  ▼
  ┌─────────────────┐  ┌─────────────────────────────┐
  │ Self-Healing    │  │ Deterministic Float Grounding│
  │ Error & Critique│  │ + Interactive Table & Chart  │
  │ Repair Loop     │  │ + HITL Few-Shot Memory UI   │
  └─────────────────┘  └─────────────────────────────┘
```

### Key Features
* **Leak-Free Dynamic Few-Shot Retrieval:** Embeds a 16+ query training pool (`few_shot_pool` inside `data/eval_dataset.json`, including complex CTE, window-function, and self-join examples) using `sentence-transformers/all-MiniLM-L6-v2` with offline Hugging Face model pinning (`HF_HUB_OFFLINE=1`) to retrieve the top-$2$ closest examples without contaminating the 18 held-out test queries (`eval_test`).
* **Two-Tier Syntax & Semantic Self-Healing:**
  * **Syntax & Schema Repair:** Catches `sqlite3.Error` exceptions and empty/fence-truncated generations, feeding the failed SQL and traceback back into the LLM with bumped temperature ($T = 0.35$) and a `700`-token budget across up to 3 attempts.
  * **Deterministic Business-Rule Audit (`_audit_semantics`):** Inspects executed queries on earlier attempts to catch silent logic flaws before returning—including unexpected `0`-row outputs, missing `status = 'Delivered'` filters, join-duplicated order discounts (`discount_amount`), missing `OVER ()` window denominators, and invalid `HAVING` clauses without `GROUP BY`.
* **Human-in-the-Loop (HITL) Few-Shot Memory:** Interactive feedback controls in the Streamlit dashboard allow users to verify accurate responses or submit corrected SQL queries directly into `few_shot_pool` in `data/eval_dataset.json`, immediately re-indexing the in-memory `FewShotRetriever` for future queries.
* **Defense-in-Depth Read-Only Security:** Enforces regex validation (blocking mutating DDL/DML/PRAGMA commands and restricting queries to `SELECT` or `WITH` CTEs) paired with SQLite URI read-only connections (`mode=ro`).
* **Deterministic Numeric Grounding:** Pre-formats floating-point values (`1,234.56`) in Python before passing result rows to the natural-language summarizer to prevent decimal or comma hallucinations.
* **4-Stage Ablation Benchmarking:** Evaluates **Zero-Shot Baseline**, **Few-Shot Only**, **Syntax Self-Healing**, and **Semantic Self-Healing** configurations across Easy, Medium, and Hard queries using Execution Accuracy (EX).

---

## 📂 Repository Structure

```text
Text-to-SQL Query Agent/
├── app.py                        # Interactive Streamlit dashboard with charts, traces & HITL memory
├── README.md                     # Project documentation and setup guide
├── requirements.txt              # Python dependencies
├── src/
│   ├── __init__.py               # Package exports
│   └── agent.py                  # Core TextToSQLAgent, FewShotRetriever, semantic audit & LLM connectors
├── data/
│   ├── ecommerce.db              # Reproducible 7-table SQLite database (seed=42)
│   ├── schema_context.txt        # Annotated SQLite DDL schema, sample values, and categorical enums
│   └── eval_dataset.json         # Curated NL-to-SQL pairs (16+ few_shot_pool / 18 eval_test)
├── scripts/
│   ├── build_db.py               # Generates data/ecommerce.db and data/schema_context.txt
│   ├── validate_gold.py          # Verifies all ground-truth SQL queries execute cleanly
│   ├── evaluate.py               # 4-configuration ablation benchmark & Execution Accuracy evaluator
│   └── query.py                  # Quick read-only SQLite scratchpad script
├── results/
│   └── benchmark_results.json    # Generated per-question execution traces and ablation metrics
└── docs/
    └── Technical Report.docx     # Formatted project architecture and benchmark report
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
* **Python 3.10+**
* **Ollama** (for 100% local, offline inference) — download from [ollama.com/download](https://ollama.com/download)

### 2. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 3. Pull the Local Coder Model
Pull the lightweight `qwen2.5-coder:3b` model (~1.9 GB) and pre-warm it in memory:
```bash
ollama pull qwen2.5-coder:3b
ollama run qwen2.5-coder:3b "SELECT 1;"
```

*(Optional)* If you prefer using the **Google Gemini API** instead of local Ollama, set your API key in your environment:
```powershell
# PowerShell
$env:GEMINI_API_KEY="your_api_key_here"
```

### 4. Build & Validate the Database
Generate `data/ecommerce.db` (if not already built) and verify all ground-truth queries in `data/eval_dataset.json`:
```bash
python scripts/build_db.py
python scripts/validate_gold.py
```

---

## 🚀 Usage

### 1. Launch the Interactive Streamlit Dashboard
Start the web interface:
```bash
streamlit run app.py
```
*(On Windows, if `streamlit` is not on your PATH, run `py -m streamlit run app.py`.)*

Open `http://localhost:8501` in your browser to:
* Ask natural-language business questions and inspect the generated SQL and dataframe results.
* Toggle **Dynamic Few-Shot Retrieval**, **Self-Healing Max Attempts**, and **Semantic Business-Rule Audit** in the sidebar.
* Teach the agent new query patterns in real time using the **Human-in-the-Loop Few-Shot Memory** panel (`👍 Answer is Correct` / `👎 Answer is Wrong (Teach Fix)`).
* View auto-generated bar charts for grouped aggregations and time-series queries.
* Inspect the **Self-Healing Trace**, **Retrieved Few-Shots** (with cosine similarity scores), and **Schema Context** tabs.

### 2. Run the 4-Configuration Ablation Benchmark
Evaluate all four agent configurations across the 18 held-out `eval_test` queries (`72` total runs):
```bash
python scripts/evaluate.py
```
This prints a comparative Execution Accuracy table across **Easy**, **Medium**, and **Hard** difficulty tiers (`1_Zero_Shot_Baseline`, `2_Few_Shot_Only`, `3_Syntax_Self_Healing`, `4_Semantic_Self_Healing`) and exports detailed per-query traces to `results/benchmark_results.json`.

### 3. Programmatic Python Usage
```python
from src.agent import TextToSQLAgent, make_ollama_llm

llm = make_ollama_llm(model="qwen2.5-coder:3b", num_predict=700)
agent = TextToSQLAgent(
    db_path="data/ecommerce.db",
    schema_path="data/schema_context.txt",
    dataset_path="data/eval_dataset.json",
    llm_fn=llm,
    top_k=2,
    max_retries=3,
    enable_semantic_audit=True,
)

result = agent.ask(
    "What are the top 3 categories by total delivered revenue in 2025?",
    use_few_shot=True,
    generate_summary=True,
)

print("SQL:", result.final_sql)
print("Rows:", result.rows)
print("Summary:", result.natural_language_answer)
```

---

## 🧪 Sample Demo Queries

| Showcase Goal | Example Natural-Language Query |
| :--- | :--- |
| **Multi-Join Aggregation & Retrieval** | *"What is the total gross revenue for each product category from delivered orders?"* |
| **Time-Series & Auto-Charting** | *"Show the monthly order count for all orders placed in 2025."* |
| **Window Functions & Ranking** | *"Rank the top 3 highest-revenue products within each department based on delivered orders."* |
| **Self-Healing Error Recovery** | *"Calculate each supplier's total profit on delivered orders using cost_price from order_items."* |