import os
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from google import genai
from google.genai import types
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from app.models import PipelineConfig

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Use a local embedding model to avoid Gemini embedding API issues
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.llm = None  # We call Gemini manually for generation

def run_pipeline(text_data: str, query: str, config: PipelineConfig):
    splitter = SentenceSplitter(chunk_size=config.chunk_size, chunk_overlap=20)
    doc = Document(text=text_data)
    nodes = splitter.get_nodes_from_documents([doc])

    index = VectorStoreIndex(nodes, vector_store=SimpleVectorStore())
    retriever = index.as_retriever(similarity_top_k=3)
    source_nodes = retriever.retrieve(query)
    contexts = [n.node.text for n in source_nodes]

    # Generate answer with Gemini
    context_text = "\n\n".join(contexts)
    prompt = f"Answer the question based on the context below.\n\nContext:\n{context_text}\n\nQuestion: {query}"
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return {"answer": response.text.strip(), "contexts": contexts}
