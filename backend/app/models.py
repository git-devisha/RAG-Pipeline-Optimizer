from pydantic import BaseModel
from typing import List, Optional, Dict

class PipelineConfig(BaseModel):
    chunk_size: int
    embedding_model: str = "text-embedding-3-small"

class EvaluationRequest(BaseModel):
    file_content: str
    queries: List[str]
    configs: List[PipelineConfig]

class PipelineResult(BaseModel):
    config: PipelineConfig
    metrics: Dict[str, float]

class EvaluationResponse(BaseModel):
    job_id: str
    status: str
    results: Optional[List[PipelineResult]] = None
