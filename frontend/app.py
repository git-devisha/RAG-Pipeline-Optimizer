import streamlit as st
import requests
import pandas as pd
import time

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Optimizer", layout="wide")

st.title("RAG Pipeline Optimizer")
st.markdown("Upload docs and test queries to find the best chunk size & embedding strategy")

# Sidebar configuration

with st.sidebar:

    st.header("Pipeline Configurations")

    chunk_sizes = st.multiselect(
        "Chunk size",
        [256, 512, 1024, 2048],
        default=[512, 1024]
)

embed_models = st.multiselect(
    "Embedding models",
    ["text-embedding-3-small"],
    default=["text-embedding-3-small"]
)

configs = []

for cs in chunk_sizes:
    for em in embed_models:
        configs.append({
            "chunk_size": cs,
            "embed_model": em
        })

        col1, col2 = st.columns(2)

        with col1:
            doc_text = st.text_area(
"Paste document text here",
height=300
)

        with col2:
            queries_input = st.text_area(
"Test queries",
height=300
)

if st.button("Run Optimization"):
    if not doc_text or not queries_input:
        st.error("Please fill all inputs")
        st.stop()

queries = [q.strip() for q in queries_input.split("\n") if q.strip()]

payload = {
    "file_content": doc_text,
    "queries": queries,
    "configs": configs
}

st.info("Starting RAG evaluation...")

try:
    response = requests.post(f"{API_URL}/evaluate", json=payload)
except:
    st.error("Cannot connect to backend. Start FastAPI server.")
    st.stop()

job_id = response.json()["job_id"]

progress_bar = st.progress(0)
status_text = st.empty()

progress = 5

while True:

    status_resp = requests.get(f"{API_URL}/status/{job_id}")
    status_data = status_resp.json()

    status_text.write(f"Current status: {status_data['status']}")

    if status_data["status"] == "completed":
        progress_bar.progress(100)
        break

    progress = min(progress + 5, 95)
    progress_bar.progress(progress)

    time.sleep(1)

st.success("Evaluation completed!")

results = status_data["results"]

df_data = []

for r in results:
    df_data.append({
        "Chunk Size": r["config"]["chunk_size"],
        "Embedding": r["config"]["embedding_model"],
        "Faithfulness": r["metrics"]["faithfulness"],
        "Relevancy": r["metrics"]["answer_relevancy"],
        "Est Cost": r["metrics"]["estimated_cost"]
    })

df = pd.DataFrame(df_data)

st.dataframe(df, use_container_width=True)

st.subheader("Faithfulness Score by Chunk Size")

st.bar_chart(
    df.set_index("Chunk Size")["Faithfulness"]
)

best_row = df.loc[df["Faithfulness"].idxmax()]

st.info(
    f"Recommendation: Chunk Size {best_row['Chunk Size']} "
    f"with Faithfulness {best_row['Faithfulness']:.2f}"
)
