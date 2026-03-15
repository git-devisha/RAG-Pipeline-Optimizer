import os
import json
from dotenv import load_dotenv
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from google import genai
from app.models import PipelineConfig, PipelineResult
from app.rag_engine import run_pipeline

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def evaluate_with_llm(question: str, answer: str, contexts: list) -> dict:
    context_text = "\n\n".join(contexts) if contexts else "No context provided"
    prompt = f"""You are a RAG evaluator. Score the answer below and return ONLY a JSON object.

QUESTION: {question}
CONTEXT: {context_text}
ANSWER: {answer}

- faithfulness (0.0-1.0): Is the answer supported by the context?
- relevancy (0.0-1.0): Does the answer address the question?

Respond with ONLY: {{"faithfulness": 0.0, "relevancy": 0.0}}"""

    try:
        response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        text = response.text.strip().strip("```json").strip("```").strip()
        scores = json.loads(text)
        return {
            "faithfulness": float(scores.get("faithfulness", 0.5)),
            "relevancy": float(scores.get("relevancy", 0.5))
        }
    except Exception as e:
        print(f"Evaluation error: {e}")
        return {"faithfulness": 0.5, "relevancy": 0.5}


def evaluate_pipeline_config(text: str, queries: list, config: PipelineConfig) -> PipelineResult:
    all_faithfulness, all_relevancy, total_tokens = [], [], 0

    for q in queries:
        result = run_pipeline(text, q, config)
        scores = evaluate_with_llm(q, result['answer'], result['contexts'])
        all_faithfulness.append(scores['faithfulness'])
        all_relevancy.append(scores['relevancy'])
        total_tokens += len(q.split()) + len(result['answer'].split())

    avg_f = sum(all_faithfulness) / len(all_faithfulness) if all_faithfulness else 0
    avg_r = sum(all_relevancy) / len(all_relevancy) if all_relevancy else 0
    estimated_cost = (total_tokens * 0.075) / 1_000_000

    return PipelineResult(
        config=config,
        metrics={
            "faithfulness": round(avg_f, 3),
            "answer_relevancy": round(avg_r, 3),
            "estimated_cost": round(estimated_cost, 5)
        }
    )
