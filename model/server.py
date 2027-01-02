"""HTTP inference service for a trained MeV checkpoint."""
import os
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer

CHECKPOINT = Path(os.getenv("MEV_CHECKPOINT", "../checkpoints/mev-small.pt"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = None
tokenizer = MeVTokenizer()

app = FastAPI(title="MeV Inference", version="0.1.0")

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
def chat(request: ChatRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="No trained MeV checkpoint is loaded.")
    if any(message.role not in ("user", "assistant") for message in request.messages):
        raise HTTPException(status_code=400, detail="Unsupported message role.")

    prompt = "".join(f"{m.role.upper()}: {m.content}\n" for m in request.messages[-12:]) + "ASSISTANT:"
    token_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=DEVICE)[None, :]
    token_ids = model.generate(token_ids, max_new_tokens=180, temperature=0.8, top_k=40)
    generated = tokenizer.decode(token_ids[0, len(tokenizer.encode(prompt)):].tolist())
    reply = generated.split("\nUSER:", 1)[0].split("\nASSISTANT:", 1)[0].strip()
    return {"reply": reply or "I need more training before I can form a useful response."}
