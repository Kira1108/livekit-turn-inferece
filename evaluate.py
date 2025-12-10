from pathlib import Path
import json
from detector import LiveTurnDetector
from tqdm import tqdm

TEST_SET_PATH = Path(__file__).parent / "data" / "test.json"
EVAL_RESULT_PATH = Path(__file__).parent / "data" / "eval_results.json"

def read_data(path:str|Path) -> list:
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        print(f"Loaded {len(data)} entries from {path}")
        return data
    
    raise FileNotFoundError(f"File not found: {path}")


def process_single(input:str) -> list:
    """
    Convert string conversation history like:
    user:....\nassistant:....\nuser:....
    into list of dicts:
    [
        {"role":"user", "content":...},
        {"role":"assistant", "content":...},
        {"role":"user", "content":...},
    ]
    """
    
    turns = input.strip().split("\n")
    chat_ctx = []
    for turn in turns:
        if turn.startswith("user:"):
            role = "user"
            content = turn[len("user:"):].strip()
        elif turn.startswith("assistant:"):
            role = "assistant"
            content = turn[len("assistant:"):].strip()
        else:
            continue
        
        chat_ctx.append({"role": role, "content": content})
        
    return chat_ctx

def load_test_set() -> list[dict]:
    raw_data = read_data(TEST_SET_PATH)
    cleaned_data = []
    for entry in raw_data:
        messages = process_single(entry["input"])
        label = entry['output']
        if not messages[-1]['role'] == "user":
            continue
        cleaned_data.append({"messages": messages, "label": label})
    print(f"Processed {len(cleaned_data)} valid entries from raw data")
    return cleaned_data

def do_eval():
    detector = LiveTurnDetector()
    res = load_test_set()
    for entry in tqdm(res):
        eou_result = detector.analyze(entry["messages"])
        entry["eou_result"] = eou_result.model_dump()
    with open(EVAL_RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
        
if __name__ == "__main__":
    do_eval()
        


