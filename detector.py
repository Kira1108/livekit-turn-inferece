import asyncio
import math
import os
import time
from dataclasses import dataclass

import onnxruntime as ort  # type: ignore
from pydantic import BaseModel
from transformers import AutoTokenizer  # type: ignore

from config import get_config
from preprocess import format_chat_ctx

config = get_config()

MAX_HISTORY_TOKENS = 128
MAX_HISTORY_TURNS = 6

class EOUResult(BaseModel):
    eou_probability: float
    duration: float
    input: str
    is_end:bool = None
    
class TokenResult(BaseModel):
    eou_probability: float
    token: str
    is_end:bool = None
    
class AnalyzeResult(BaseModel):
    token_results: list[TokenResult]
    duration:float

class LiveTurnDetector:
    
    def __init__(self):
        self.initialize()
    
    def initialize(self):
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = max(
            1, min(math.ceil(os.cpu_count()) // 2, 4)
        )
        sess_options.inter_op_num_threads = 1
        sess_options.add_session_config_entry("session.dynamic_block_base", "4")
        self._session = ort.InferenceSession(
            config.LOCAL_MODEL_DIR / "onnx" / config.ONNX_FILENAME, providers=["CPUExecutionProvider"], sess_options=sess_options
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            config.TOKENIZER_PATH,
            revision=config.REVISION,
            local_files_only=True,
            truncation_side="left",
        )
        self.thresh = 0.011
        
    def run(self, chat_ctx:list[dict]):
        start_time = time.perf_counter()
        
        text = format_chat_ctx(chat_ctx, self._tokenizer)
        
        inputs = self._tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="np",
            max_length=MAX_HISTORY_TOKENS,
            truncation=True,
        )
        
        outputs = self._session.run(None, {"input_ids": inputs["input_ids"].astype("int64")})
        eou_probability = float(outputs[0].flatten()[-1])
        end_time = time.perf_counter()
        
        return EOUResult(
            eou_probability=eou_probability,
            duration=end_time - start_time,
            input=text,
            is_end= eou_probability >= self.thresh,
        )
        
    def analyze(self, chat_ctx:list[dict]):
        start_time = time.perf_counter()
        
        text = format_chat_ctx(chat_ctx, self._tokenizer)
        
        inputs = self._tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="np",
            max_length=MAX_HISTORY_TOKENS,
            truncation=True,
        )
        
        outputs = self._session.run(None, {"input_ids": inputs["input_ids"].astype("int64")})
        eou_probabilities = outputs[0].flatten()
        eou_probabilities = [float(prob) for prob in eou_probabilities]
        is_end_preds = [prob >= self.thresh for prob in eou_probabilities]
        end_time = time.perf_counter()
        
        # get input ids from inputs
        input_ids = inputs["input_ids"].flatten().tolist()
        input_text_tokens: list[str] = [self._tokenizer.decode(i) for i in input_ids]
        zipped = list(zip(input_text_tokens, eou_probabilities, is_end_preds))
        
        token_results = [
            TokenResult(
                eou_probability=prob,
                token=token,
                is_end=is_end,
            )
            for token, prob, is_end in zipped
        ]
        
        return AnalyzeResult(
            token_results = token_results,
            duration=end_time - start_time
        )

        
    async def arun(self, chat_ctx:list[dict]):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.run, chat_ctx)
        
if __name__ == "__main__":
    runner = LiveTurnDetector()
    res = runner.run(
        [{"role": "assistant", "content": "吃了没呢，兄弟?"},
        {"role": "user", "content": "吃了，刚吃完饭，你呢？"}]
    )
    print("Synchronous result:", res)
    
    res = asyncio.run(
        runner.arun(
            [{"role": "assistant", "content": "吃了没呢，兄弟?"},
            {"role": "user", "content": "吃了，刚吃完饭，你呢？"}]
        )
    )
    print("Asynchronous result:", res)
    
    runner.analyze(
        [{"role": "assistant", "content": "吃了没呢，兄弟?"},
        {"role": "user", "content": "吃了，刚吃完饭，你呢？"}]
    )