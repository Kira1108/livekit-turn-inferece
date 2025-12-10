import logging
logger = logging.getLogger(__name__)
from typing import Any
from config import get_config
from transformers import AutoTokenizer

config = get_config()    

def download_from_hf_hub(repo_id: str, filename: str, **kwargs: Any) -> str:
    from huggingface_hub import hf_hub_download

    try:
        local_path = hf_hub_download(
            repo_id=repo_id, 
            filename=filename, 
            endpoint = 'https://hf-mirror.com', 
            **kwargs)
        
        AutoTokenizer.from_pretrained(
            config.HG_MODEL,
            revision=config.REVISION,
            local_files_only=False,
            truncation_side="left",
        )
        
    except Exception as e:
        logger.error(
            f'Could not find file "{filename}". '
            "Make sure you have downloaded the model before running the agent. "
            "Use `python3 your_agent.py download-files` to download the model."
        )
        raise RuntimeError(
            "livekit-plugins-turn-detector initialization failed. "
            f'Could not find file "{filename}".'
        ) from None
    return local_path

if __name__ == "__main__":
    download_from_hf_hub(
        config.HG_MODEL,
        config.ONNX_FILENAME,
        subfolder="onnx",
        revision=config.REVISION,
        local_dir = config.LOCAL_MODEL_DIR,
    )