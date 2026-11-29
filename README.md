# 🔍 Self-Healing Text-to-SQL Query Agent

A production-oriented **Text-to-SQL Query Agent** that translates natural-language business questions into safe, executable SQLite queries. Built with **semantic few-shot retrieval**, **execution-guided self-healing retries**, **read-only SQL security guardrails**, and an **interactive Streamlit analytics dashboard**.

---

## 🏗️ System Architecture

```text
Natural Language Question
         │
         ▼
┌────────────────────────────────────────┐
│ 1. Semantic Few-Shot Retriever         │  ◄── all-MiniLM-L6-v2 (Cosine Similarity)
│    Retrieves Top-K verified SQL pairs  │      Strict split isolation ('few_shot_pool')
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 2. Prompt & Schema Context Builder     │  ◄── DDL + Business Rules + Categorical Enums
│    Constructs grounded SQLite prompt   │      (schema_context.txt)
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 3. SQL Generation (LLM Backend)        │  ◄── Local Ollama (qwen2.5-coder:3b)
│    Attempt 1: temp=0.0 (Deterministic) │      or Cloud Gemini API
│    Attempts 2–3: temp=0.35 (Repair)    │
└────────────────────┬───────────────────┘
                     │
                     ▼
┌────────────────────────────────────────┐
│ 4. Read-Only Security Guardrail        │  ◄── Regex blocks DROP/DELETE/UPDATE/INSERT/ALTER
│    & SQLite Execution Sandbox          │      Opens DB in ?mode=ro URI mode
└──────────┬──────────────────┬──────────┘
           │ Execution Error  │ Success
           ▼                  ▼
  ┌─────────────────┐  ┌─────────────────────────────┐
  │ Self-Healing    │  │ Natural-Language Summary    │
  │ Error Traceback │  │ + Interactive Table & Chart │
  │ Repair Loop     │  │   (Streamlit Web Dashboard) │
  └─────────────────┘  └─────────────────────────────┘
```

### Key Features
* **Leak-Free Dynamic Few-Shot Retrieval:** Embeds a held-out training split (`few_shot_pool`) using `sentence-transformers/all-MiniLM-L6-v2` to retrieve the top-$k$ most structurally similar SQL examples at inference time without contaminating evaluation queries (`eval_test`).
* **Execution-Guided Self-Healing:** Automatically catches `sqlite3.Error` exceptions and feeds the failed SQL alongside the exact database traceback back into the LLM with bumped sampling temperature ($T = 0.35$) to repair column/join errors across up to 3 attempts.
* **Defense-in-Depth Read-Only Security:** Enforces regex validation (blocking mutating DDL/DML/PRAGMA commands and restricting queries to `SELECT` or `WITH` CTEs) paired with SQLite URI read-only connections (`mode=ro`).
* **Automated Ablation Benchmarking:** Evaluates **Zero-Shot Baseline**, **Few-Shot Only**, and **Full Self-Healing Agent** configurations across Easy, Medium, and Hard queries using Execution Accuracy (EX).

---

## 📂 Repository Structure

```text
Text-to-SQL Query Agent/
├── agent.py                 # Core TextToSQLAgent, FewShotRetriever, guardrails, and LLM connectors
├── app.py                   # Interactive Streamlit web dashboard with charts and execution traces
├── evaluate.py              # 3-configuration ablation benchmark & Execution Accuracy evaluator
├── eval_dataset.json        # Curated NL-to-SQL dataset split into 'few_shot_pool' and 'eval_test'
├── schema_context.txt       # Annotated SQLite DDL schema, sample values, and domain business rules
├── ecommerce.db             # Relational SQLite database (customers, orders, products, reviews, etc.)
└── benchmark_results.json   # Generated per-question execution traces and ablation metrics
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
* **Python 3.10+**
* **Ollama** (for 100% local, offline inference) — download from [ollama.com/download](https://ollama.com/download)

### 2. Install Python Dependencies
```bash
pip install numpy pandas requests sentence-transformers streamlit google-genai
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
* View auto-generated bar charts for grouped aggregations and time-series queries.
* Inspect the **Self-Healing Trace**, **Retrieved Few-Shots** (with cosine similarity scores), and **Schema Context** tabs.

### 2. Run the Ablation Benchmark
Evaluate all three agent configurations on the held-out `eval_test` split:
```bash
python evaluate.py
```
This prints a comparative Execution Accuracy table across **Easy**, **Medium**, and **Hard** difficulty tiers and exports detailed per-query traces to `benchmark_results.json`.

### 3. Programmatic Python Usage
```python
from agent import TextToSQLAgent, make_ollama_llm

llm = make_ollama_llm(model="qwen2.5-coder:3b")
agent = TextToSQLAgent(
    db_path="ecommerce.db",
    schema_path="schema_context.txt",
    dataset_path="eval_dataset.json",
    llm_fn=llm,
    top_k=3,
    max_retries=3,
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
| **Self-Healing Error Recovery** | *"Calculate each supplier's total profit on delivered orders using cost_price from order_items."* |