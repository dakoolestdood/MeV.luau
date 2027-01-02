"""HTTP inference service for a trained MeV checkpoint."""
import os
import secrets
from pathlib import Path
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer
from policy import load_boundaries

CHECKPOINT = Path(os.getenv("MEV_CHECKPOINT", "../checkpoints/mev-instruct.pt"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INFERENCE_TOKEN = os.getenv("MEV_INFERENCE_TOKEN", "")
model = None
tokenizer = MeVTokenizer()
boundaries = load_boundaries()

app = FastAPI(title="MeV Inference", version="0.3.0")

class Message(BaseModel):
    role: str
    content: str = Field(min_length=1, max_length=12000)

class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)

@app.on_event("startup")
def load_model():
    global model
    if not CHECKPOINT.exists():
        return
    checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = MeVTransformer(config).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()

@app.get("/health")
def health():
    return {"status": "ready" if model is not None else "checkpoint_missing", "device": DEVICE}

@app.post("/chat")
def chat(request: ChatRequest, authorization: str | None = Header(default=None)):
    if INFERENCE_TOKEN:
        supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
        if not secrets.compare_digest(supplied, INFERENCE_TOKEN):
            raise HTTPException(status_code=401, detail="Invalid inference credentials.")
    if model is None:
        raise HTTPException(status_code=503, detail="No trained MeV checkpoint is loaded.")
    if any(message.role not in ("user", "assistant") for message in request.messages):
        raise HTTPException(status_code=400, detail="Unsupported message role.")

    # Owner policy is loaded server-side; clients cannot replace it in a request.
    system_ids = tokenizer.encode(f"SYSTEM: {boundaries}\n")
    max_new_tokens = 180
    if len(system_ids) + max_new_tokens + 2 >= model.config.context_length:
        raise HTTPException(status_code=500, detail="Boundary policy leaves insufficient context for a response. Increase context length and retrain.")
    history = "".join(f"{m.role.upper()}: {m.content.strip()}\n" for m in request.messages[-12:])
    history_ids = tokenizer.encode(history)
    available = model.config.context_length - len(system_ids) - len(tokenizer.encode("ASSISTANT:")) - max_new_tokens
    prompt_ids = system_ids + history_ids[-max(1, available):]
    prompt_ids = prompt_ids[-model.config.context_length:]
    token_ids = torch.tensor(prompt_ids, dtype=torch.long, device=DEVICE)[None, :]
    generated = model.generate(token_ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40)
    new_ids = generated[0, len(prompt_ids):].tolist()
    reply = tokenizer.decode(new_ids).split("\nUSER:", 1)[0].split("\nASSISTANT:", 1)[0].strip()
    return {"reply": reply or "I need more training before I can form a useful response."}
