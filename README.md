# MeV.luau_AI

**MeV is an independent language-model research project.** The goal is to implement and train a small decoder-only Transformer from randomly initialized weights, then grow the model and training system over time. This repository does not wrap a hosted foundation-model API.

## Project layout

- `app/`: mobile-first Next.js chat interface and server-side API proxy.
- `model/`: byte tokenizer, decoder-only Transformer, pretraining, instruction tuning, and FastAPI inference server.
- `config/boundaries.md`: owner-maintained default boundaries, loaded privately by the inference server.
- `data/`: permitted training material (local corpus files are not committed by default).
- `checkpoints/`: generated model checkpoints (not committed).

## Prepare and train

Use only text you created or have permission to use. See [data/README.md](data/README.md) for corpus formats.

```bash
python model/prepare_data.py --input data/source.txt --output data/train.txt
python model/train.py --data data/train.txt --context-length 1024 --steps 1000 --out checkpoints/mev-base.pt
python model/instruction_tune.py --data data/instructions.jsonl --checkpoint checkpoints/mev-base.pt --out checkpoints/mev-instruct.pt
python model/evaluate.py --checkpoint checkpoints/mev-base.pt --data data/validation.txt
```

The first stage learns next-token patterns. The second stage masks user tokens from the loss and trains on assistant responses. Both stages require a substantial, reviewed dataset and suitable compute; a small smoke-test corpus will not produce a capable assistant. GPU training is strongly recommended.

## Run inference

```bash
cd model && MEV_CHECKPOINT=../checkpoints/mev-instruct.pt uvicorn server:app --host 0.0.0.0 --port 8000
```

Mount the checkpoint and configure `MEV_CHECKPOINT` on a separate Python model host. Set `MEV_INFERENCE_URL` on Vercel to that host's HTTPS base URL. Set the same private `MEV_INFERENCE_TOKEN` on both services.

## Boundaries

The server loads `config/boundaries.md` privately and places it in a system-instruction position before conversation history. Set `MEV_BOUNDARIES_FILE` to use a different server-side file. Chat users cannot submit a replacement policy through the API. This is instruction conditioning, not a mathematical guarantee: the model must be trained and evaluated for policy-following, and a small model may fail to follow instructions.

## Tests

```bash
cd model && pytest -q
```

GitHub Actions checks the web build and Python model tests. No trained checkpoint or live inference endpoint is included by default.
