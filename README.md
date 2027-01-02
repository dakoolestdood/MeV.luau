# MeV.luau_AI

**MeV is an independent language-model research project.** The goal is to implement and train a small decoder-only Transformer from randomly initialized weights, then grow the model and training system over time. This repository does not wrap a hosted foundation-model API.

## Project layout

- `app/`: mobile-first Next.js chat interface and server-side API proxy.
- `model/`: byte tokenizer, decoder-only Transformer, training loop, and FastAPI inference server.
- `data/`: place a legally usable source corpus here as `source.txt` or `source.jsonl` (local data files are ignored by Git).
- `checkpoints/`: generated model checkpoints (not committed).

## Web app

Requires Node.js 20.9+.

```bash
npm install
cp .env.example .env.local
npm run dev
```

Open http://localhost:3000. Without a trained model service, the UI remains usable as a project preview and explains that generation is not connected yet.

## Train the first experimental model

Training requires Python 3.10+ and PyTorch. A GPU is strongly recommended; CPU training is only suitable for tiny smoke tests.

```bash
cd model
python -m venv .venv
pip install -r requirements.txt
python prepare_data.py --input ../data/source.txt --output ../data/train.txt
python train.py --data ../data/train.txt --steps 1000 --out ../checkpoints/mev-small.pt
```

The starter byte-level tokenizer has 256 token IDs and needs no external tokenizer download. The initial architecture is deliberately small (configurable width, layers, heads, context length). Its output quality depends entirely on the size, quality, and licensing of the training corpus and the available compute. A fresh checkpoint is an experiment, not a production-grade assistant.

## Run inference

```bash
cd model
MEV_CHECKPOINT=../checkpoints/mev-small.pt uvicorn server:app --host 0.0.0.0 --port 8000
```

The included `model/Dockerfile` packages the inference API for a separate Python host. Mount the trained checkpoint at `/app/checkpoints/mev-small.pt` and set `MEV_INFERENCE_TOKEN` there before exposing the service.

Set `MEV_INFERENCE_URL` in the Vercel project's environment variables to the public HTTPS base URL of this separately hosted service. Optionally set `MEV_INFERENCE_TOKEN` to the same private value on both services. The Next.js API route proxies requests to it. Do not expose private credentials in browser code.

## Tests

```bash
cd model
pytest -q
```

GitHub Actions also checks the TypeScript project and model tests on pushes to `main` and pull requests.

## Mobile workflow

The website can be edited through GitHub's mobile site/app and deployed through the repository's Vercel Git integration. Model training is a separate compute task; a phone or tablet can manage the project but is not expected to train a useful Transformer locally.

## Safety and data

Only train on text you have the right to use. Do not include private conversations, passwords, personal records, or other sensitive data in the corpus. This starter does not implement a moderation or safety layer; add and test one before making the service available to other people.

## Current status

V0.1 is the web and model-engine foundation. No pretrained weights are included, no model has been trained by this repository yet, and no inference endpoint is configured by default.