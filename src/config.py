from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    
class ExperimentConfig(BaseModel):
    name: str = "hotpotqa_baseline_eval"
    seed: int = 42
    dataset_name: str = "hotpot_qa"
    sample_size: int = Field(default=500, gt=0)


class RetrievalConfig(BaseModel):
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rerank_top_k: int = 20
    final_top_k: int = 5
    index_dir: Path = Path("data/indices")


class LLMConfig(BaseModel):
    provider: str = "groq"  # options: groq, gemini
    model_name: str = "llama-3.3-70b-versatile"  # or gemini-2.5-flash
    temperature: float = 0.0
    max_tokens: int = 256
    cache_path: Path = Path("data/cache/llm_responses.jsonl")


class EvaluationConfig(BaseModel):
    metrics: list[str] = ["recall@5", "mrr@10", "ndcg@10"]
    output_dir: Path = Path("results")


class BenchmarkConfig(BaseModel):
    experiment: ExperimentConfig = ExperimentConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    llm: LLMConfig = LLMConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


def load_config(config_path: str | Path) -> BenchmarkConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw_data = yaml.safe_load(f) or {}
    return BenchmarkConfig(**raw_data)
