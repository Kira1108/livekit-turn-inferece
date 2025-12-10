from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from pydantic import BaseModel

from detector import EOUResult, LiveTurnDetector, AnalyzeResult


def swagger_monkey_patch(*args, **kwargs):
    return get_swagger_ui_html(
        *args, **kwargs,
        swagger_js_url="https://cdn.staticfile.net/swagger-ui/5.1.0/swagger-ui-bundle.min.js",
        swagger_css_url="https://cdn.staticfile.net/swagger-ui/5.1.0/swagger-ui.min.css"
    )

class Message(BaseModel):
    role: str
    content: str

class ChatContext(BaseModel):
    chat_ctx: list[Message]
    
app = FastAPI()
detector = LiveTurnDetector()

@app.post("/detect_turn_sync", response_model=EOUResult)
def detect_turn_sync(chat_context: ChatContext):
    data = chat_context.model_dump()
    return detector.run(data["chat_ctx"])

@app.post("/detect_turn", response_model=EOUResult)
async def detect_turn_sync(chat_context: ChatContext):
    data = chat_context.model_dump()
    return await detector.arun(data["chat_ctx"])

@app.post("/analyze", response_model=AnalyzeResult)
def analyze(chat_context: ChatContext):
    data = chat_context.model_dump()
    return detector.analyze(data["chat_ctx"])


@app.get("/health")
def health_check():
    return {"status": "healthy"}