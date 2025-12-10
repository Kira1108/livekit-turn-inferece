import unicodedata
import re
from typing import Any
from transformers import AutoTokenizer

def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text.lower())
    text = "".join(
        ch
        for ch in text
        if not (unicodedata.category(ch).startswith("P") and ch not in ["'", "-"])
    )
    text = re.sub(r"\s+", " ", text).strip()
    return text


def format_chat_ctx(
    chat_ctx: list[dict[str, Any]], 
    tokenizer: AutoTokenizer,
    eou_token:str = "<|im_end|>") -> str:
    
    new_chat_ctx = []
    last_msg: dict[str, Any] | None = None
    for msg in chat_ctx:
        if not msg["content"]:
            continue

        content = normalize_text(msg["content"])

        # need to combine adjacent turns together to match training data
        if last_msg and last_msg["role"] == msg["role"]:
            last_msg["content"] += f" {content}"
            
        else:
            msg["content"] = content
            new_chat_ctx.append(msg)
            last_msg = msg

    convo_text = tokenizer.apply_chat_template(
        new_chat_ctx, add_generation_prompt=False, add_special_tokens=False, tokenize=False
    )

    # remove the EOU token from current utterance
    ix = convo_text.rfind(eou_token)
    text = convo_text[:ix]
    return text