from dataclasses import dataclass
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv()

@dataclass
class Settings:
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    RAG_INPUT_CSV: str = os.getenv("RAG_INPUT_CSV", "JobHunter/data/findwork_jobs.csv")
    RAG_INDEX_DIR: str = os.getenv("RAG_INDEX_DIR", "JobHunter/data/index")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    MAX_TOKENS_PER_CHUNK: int = int(os.getenv("MAX_TOKENS_PER_CHUNK", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
    EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "128"))

def get_settings() -> Settings:
    s = Settings()
    Path(s.RAG_INDEX_DIR).mkdir(parents=True, exist_ok=True)
    return s
