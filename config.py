from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from transformers import AutoTokenizer

@dataclass
class Config:
    HG_MODEL:str = "livekit/turn-detector"
    ONNX_FILENAME:str = "model_q8.onnx"
    REVISION:str = "v0.4.1-intl"
    LOCAL_MODEL_DIR:Path = Path(__file__).parent / "models"
    
    def __post_init__(self):
        if not self.LOCAL_MODEL_DIR.exists():
            self.LOCAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            
        self.TOKENIZER_PATH = self.LOCAL_MODEL_DIR / "tokenizer"
            
@lru_cache()
def get_config() -> Config:
    return Config()

def download_tokenizer(model_name:str, revision:str):
    AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        local_files_only=False,
        truncation_side="left",
    )

