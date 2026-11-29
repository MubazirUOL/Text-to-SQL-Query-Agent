import os
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st

from src.agent import TextToSQLAgent, make_gemini_llm, make_ollama_llm

st.set_page_config(
    page_title="Text-to-SQL Query Agent",
    page_icon="🗄️",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

DB_PATH = str(DATA_DIR / "ecommerce.db")
SCHEMA_PATH = str(DATA_DIR / "schema_context.txt")
DATASET_PATH = str(DATA_DIR / "eval_dataset.json")


@st.cache_resource
def load_agent(
    backend: str,
    model_name: str,
    api_key: str,
    top_k: int,
    max_retries: int,
    enable_semantic_audit: bool,
) -> TextToSQLAgent:
    if backend == "Gemini API":
        llm_fn = make_gemini_llm(model=model_name, api_key=api_key or None)
    else:
        llm_fn = make_ollama_llm(model=model_name, num_predict=700)

    return TextToSQLAgent(
        db_path=DB_PATH,
        schema_path=SCHEMA_PATH,
        dataset_path=DATASET_PATH,
        llm_fn=llm_fn,
        top_k=top_k,
        max_retries=max_retries,
        enable_semantic_audit=enable_semantic_audit,
    )


def get_table_stats(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    tables = ["customers", "categories", "suppliers", "products", "orders", "order_items", "reviews"]
    stats = []
    for t in tables:
        cnt = conn.execute(f"SELECT COUNT(*) FROM {t};").fetchone()[0]
        stats.append({"Table": t, "Rows": cnt})
    conn.close()
    return pd.DataFrame(stats)


# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Agent Configuration")
    backend = st.selectbox("LLM Backend", ["Ollama (Local)", "Gemini API"])

    if backend == "Ollama (Local)":
        model_name = st.text_input("Ollama Model", value="qwen2.5-coder:3b")
        api_key = ""
    else:
        model_name = st.text_input("Gemini Model", value="gemini-2.5-flash")
        api_key = st.text_input("GEMINI_API_KEY", type="password", value=os.environ.get("GEMINI_API_KEY", ""))

    st.divider()
    st.subheader("🧪 Ablation Controls")
    use_few_shot = st.toggle("Enable Dynamic Few-Shot Retrieval", value=True)
    top_k = st.slider("Retrieved Examples (top_k)", min_value=1, max_value=5, value=2, disabled=not use_few_shot)
    max_retries = st.slider("Self-Healing Max Attempts", min_value=1, max_value=4, value=3)
    enable_semantic_audit = st.toggle("Enable Semantic Business-Rule Audit", value=True, disabled=max_retries <= 1)
    generate_summary = st.toggle("Generate Natural Language Answer", value=True)

    st.divider()
    st.subheader("🗄️ Database Overview")
    if os.path.exists(DB_PATH):
        st.dataframe(get_table_stats(DB_PATH), hide_index=True, width="stretch")
    else:
        st.error("data/ecommerce.db not found. Run scripts/build_db.py first.")


# --- Main Header & Preset Demo Prompts ---
st.title("🗄️ Self-Healing Text-to-SQL Query Agent")
st.caption("Semantic Few-Shot Retrieval (`all-MiniLM-L6-v2`) + Read-Only SQLite Execution + Semantic Error Repair")

preset_questions = [
    "Custom question...",
    "What is the total gross revenue for each product category from delivered orders?",
    "Rank the top 3 highest-revenue products within each department based on delivered orders.",
    "What is the cancellation and return rate percentage for each customer country?",
    "Which 5 product pairs are most frequently bought together in the same order?",
]

selected_preset = st.selectbox("💡 Quick Demo Prompts (or type your own below):", preset_questions)
default_q = "" if selected_preset == "Custom question..." else selected_preset

question = st.text_area(
    "Ask a business question about the E-Commerce database:",
    value=default_q,
    height=80,
    placeholder="e.g., Show monthly delivered revenue in 2025 and the month-over-month change.",
)

run_clicked = st.button("🚀 Run Text-to-SQL Agent", type="primary", width="stretch")

if run_clicked and question.strip():
    with st.spinner("Retrieving similar examples, generating SQL, and executing safely..."):
        agent = load_agent(
            backend,
            model_name,
            api_key,
            top_k,
            max_retries,
            enable_semantic_audit if max_retries > 1 else False,
        )
        result = agent.ask(
            question=question.strip(),
            use_few_shot=use_few_shot,
            max_retries=max_retries,
            generate_summary=generate_summary,
        )

    # --- Top Status Metrics ---
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Execution Status", "✅ Success" if result.success else "❌ Failed")
    m2.metric("Attempts Used", f"{result.attempts_used} / {max_retries}")
    m3.metric("Retrieved Examples", len(result.retrieved_examples))
    m4.metric("Rows Returned", len(result.rows) if result.success else 0)

    if result.success and result.natural_language_answer:
        st.info(f"**Answer:** {result.natural_language_answer}")

    # --- Multi-Tab Agent Inspection ---
    tab_results, tab_trace, tab_retrieval, tab_schema = st.tabs(
        ["📊 Query & Results", "🔄 Self-Healing Trace", "🧠 Retrieved Few-Shots", "📜 Schema Context"]
    )

    with tab_results:
        st.subheader("Final Executed SQL")
        st.code(result.final_sql, language="sql")

        if result.success:
            df = pd.DataFrame(result.rows, columns=result.columns)
            st.subheader(f"Result Table ({len(df)} rows)")
            st.dataframe(df, width="stretch", hide_index=True)

            # Automatic chart rendering when output has 1 label column + >=1 numeric column
            if len(df) > 1 and len(df.columns) >= 2:
                numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
                non_numeric_cols = [c for c in df.columns if c not in numeric_cols]
                if len(non_numeric_cols) == 1 and len(numeric_cols) >= 1:
                    st.subheader("Auto-Generated Visualization")
                    chart_df = df.set_index(non_numeric_cols[0])[numeric_cols[:2]]
                    st.bar_chart(chart_df)
        else:
            st.error(f"Agent failed after {result.attempts_used} attempt(s): {result.error_message}")

    with tab_trace:
        st.subheader("Execution & Repair Loop Trace")
        for step in result.trace:
            status_label = "✅ Passed" if step.success else "❌ Failed"
            with st.expander(f"Attempt {step.attempt} — {status_label}", expanded=True):
                st.code(step.sql, language="sql")
                if step.error:
                    st.error(f"SQLite / Semantic Audit Error: {step.error}")

    with tab_retrieval:
        if not result.retrieved_examples:
            st.warning("Few-shot retrieval is disabled for this run.")
        else:
            st.subheader("Top Cosine-Similar Examples from `few_shot_pool`")
            for ex in result.retrieved_examples:
                with st.expander(
                    f"[{ex['id']}] {ex['question']}  —  Similarity: {ex['similarity']:.4f} ({ex['difficulty']})",
                    expanded=True,
                ):
                    st.code(ex["sql"], language="sql")

    with tab_schema:
        if os.path.exists(SCHEMA_PATH):
            with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
                st.code(f.read(), language="sql")

elif run_clicked:
    st.warning("Please enter a question first.")