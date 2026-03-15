import streamlit as st
import requests
import pandas as pd
import time

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Optimizer", layout="wide")
st.title("RAG Pipeline Optimizer")
st.markdown("upload docs and test queries to find the best chunk size & embedding strategy")
with st.sidebar:
    st.header("pipeline configurations")
    chunk_sizes= st.multiselect("chunk size", [256, 512, 1024, 2048], default= [512, 1024])
    embed_models= st.multiselect("Embedding models", ["text-embedding-3-small"], default= ["text-embedding-3-small"])

    configs= []
    for cs in chunk_sizes:
        for em in embed_models:
            configs.append({"chunk_size": cs, "embed_model": em})

col1, col2= st.columns(2)
with col1:
    doc_text= st.text_area("paste doc text here", height=300, placeholder= "Enter document text to evaluate RAG pipelines")

with col2:
    queries_input= st.text_area("test queries", height=300, placeholder= "Enter test queries, one per line")

if st.button("run optimization"):
    if not doc_text or not queries_input or not configs:
        st.error("please fill in all fields")
    else:
        queries= [q.strip() for q in queries_input.split("\n") if q.strip()]
        payload={
            "file_content": doc_text,
            "queries": queries,
            "configs": configs
        }
        with st.spinner("running rag pipeline & ai evaluation"):
            response= requests.post(f"{API_URL}/evaluate", json= payload)
            job_id= response.json()["job_id"]
            progress_bar= st.progress(0)
            while True:
                status_resp= requests.get(f"{API_URL}/status/{job_id}")
                status_data= status_resp.json()

                if status_data["status"] == "completed":
                    progress_bar.progress(100)
                    break
                elif status_data["status"] == "not_found":
                    st.error("job lost")
                    break
                time.sleep(2)

            # 3. Display Results
            st.success("Evaluation Complete!")
            
            results = status_data["results"]
            df_data = []
            for r in results:
                df_data.append({
                    "Chunk Size": r["config"]["chunk_size"],
                    "Embedding": r["config"]["embedding_model"],
                    "Faithfulness": f"{r['metrics']['faithfulness']:.2f}",  # ✅ Updated key
                    "Relevancy": f"{r['metrics']['answer_relevancy']:.2f}",  # ✅ Updated key
                    "Est. Cost": f"${r['metrics']['estimated_cost']:.5f}"
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)
            
            # Visualization: Faithfulness vs Chunk Size
            st.subheader("📊 Faithfulness Score by Chunk Size")
            chart_df = df.copy()
            chart_df["Faithfulness"] = chart_df["Faithfulness"].astype(float)
            st.bar_chart(chart_df.set_index("Chunk Size")["Faithfulness"])
            
            # Recommendation
            best_row = df.loc[df["Faithfulness"].astype(float).idxmax()]
            st.info(f"💡 **Recommendation:** Use Chunk Size **{best_row['Chunk Size']}** for highest faithfulness ({best_row['Faithfulness']}).")