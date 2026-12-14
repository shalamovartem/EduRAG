import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'
EMBED_ID = 'intfloat/multilingual-e5-small'
REFUSAL = 'В загруженных учебных материалах недостаточно данных для ответа на этот вопрос.'
MAX_FILE = 20 * 1024 * 1024

@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv('RAG_DATA_DIR', str(ROOT / 'data')))
    device: str = os.getenv('RAG_DEVICE', 'auto')
    quantize: bool = os.getenv('RAG_4BIT', '0') == '1'
    threshold: float = float(os.getenv('RAG_MIN_SCORE', '0.78'))
    top_k: int = 5
