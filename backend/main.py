from fastapi import FastAPI, BackgroundTasks
from app.models import EvaluationRequest, EvaluationResponse
from app.evaluator import evaluate_pipeline_config
from concurrent.futures import ThreadPoolExecutor
import uuid
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="RAG OPTIMIZER API")

JOB_STORE = {}

def process_evaluation(job_id: str, request: EvaluationRequest):

# Runs RAG evaluations for all configs in parallel

    def run_config(config):
        return evaluate_pipeline_config(
        request.file_content,
        request.queries,
        config
    )

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(run_config, request.configs))

        JOB_STORE[job_id] = {
        "status": "completed",
        "results": results
}

@app.post("/evaluate", response_model=EvaluationResponse)
async def start_evaluation(request: EvaluationRequest, background_tasks: BackgroundTasks):

    job_id = str(uuid.uuid4())

    JOB_STORE[job_id] = {
    "status": "processing",
    "results": None
}

    background_tasks.add_task(process_evaluation, job_id, request)

    return EvaluationResponse(
    job_id=job_id,
    status="processing"
)

@app.get("/status/{job_id}", response_model=EvaluationResponse)
async def get_status(job_id: str):

    job = JOB_STORE.get(job_id)

    if not job:
        return EvaluationResponse(
        job_id=job_id,
        status="not found"
    )

    return EvaluationResponse(
    job_id=job_id,
    status=job["status"],
    results=job["results"]
)
