# LiveKit Turn Detector Inference Service

This project provides an inference service for the LiveKit Turn Detector, which detects end-of-turn (EOU) in conversational AI.

## Confusion Matrix
```python
                    precision    recall  f1-score   support

<continue-turn>       0.31      0.07      0.12       113
  <end-of-turn>       0.59      0.89      0.71       171

       accuracy                           0.57       284
      macro avg       0.45      0.48      0.41       284
   weighted avg       0.48      0.57      0.48       284
```

This result is on my own testset, not the official testset.
My testset may include some dirty data, specially cases with very short user utterance.


## Latency Test
    
```python
Latency Distribution
------------------------------
count    284.000000
mean      56.905459
std       26.159251
min       11.813375
25%       36.618948
50%       50.890583
75%       76.638177
max      178.262208
dtype: float64
------------------------------
```

[![latency](images/latency.png)](images/latency.png)

CPU部署的模型，速度挺快的。

## Installation

1. Clone the repository and navigate to the project directory.

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Download the model(Must run this step before starting the service):

```bash
python download.py
```

## Using Docker

You can build and run the service using Docker for containerized deployment.

### Building the Image

Run the build script to create the Docker image:

```bash
./build.sh
```

This builds an image tagged `livekit-inference` with all dependencies and the model pre-loaded.

### Starting the Service

Use the server script to start the container:

```bash
./server.sh
```

This script stops any existing container, runs a new one, and maps host port 8123 to container port 8000. The service will be available at `http://127.0.0.1:8123`.

To run manually:

```bash
docker run -d --name livekit-inference -p 8123:8000 livekit-inference
```

## Using the Detector as a Package

You can use the `LiveTurnDetector` class directly in your Python code.

### Example

```python
from detector import LiveTurnDetector

detector = LiveTurnDetector()

chat_context = [
    {"role": "assistant", "content": "吃了没呢，兄弟?"},
    {"role": "user", "content": "吃了，刚吃完饭，你呢？"}
]

result = detector.run(chat_context)
print(f"EOU Probability: {result.eou_probability}")
print(f"Is End: {result.is_end}")
```

For asynchronous usage:

```python
import asyncio

result = asyncio.run(detector.arun(chat_context))
```

## Starting the Service

To start the FastAPI service:

```bash
uvicorn main:app --reload
```

Or run directly:

```bash
python main.py
```

The service will be available at `http://127.0.0.1:8000`.

### API Endpoints

- `POST /detect_turn_sync`: Synchronous turn detection.
- `POST /detect_turn`: Asynchronous turn detection.

Both endpoints accept a JSON payload with `chat_ctx` as a list of messages, each with `role` and `content`.

Example request:

```json
{
  "chat_ctx": [
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "Hi there!"}
  ]
}
```

Response:

```json
{
  "eou_probability": 0.123,
  "duration": 0.045,
  "input": "formatted text",
  "is_end": false
}
```

## Configuration

The model and tokenizer are configured in `config.py`. The ONNX model is stored in `models/onnx/model_q8.onnx`.
