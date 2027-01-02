"""Train MeV's small byte-level Transformer from random initialization."""
import argparse
import math
from pathlib import Path
import torch
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../data/train.txt")
    parser.add_argument("--out", default="../checkpoints/mev-small.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--resume", default="", help="Optional checkpoint path to resume")
    parser.add_argument("--eval-every", type=int, default=100)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Training file not found: {data_path}. Add a UTF-8 text corpus you have permission to use.")
    raw = data_path.read_text(encoding="utf-8")
    encoded = torch.tensor(MeVTokenizer().encode(raw), dtype=torch.long)
    if encoded.numel() < args.context_length + 2:
        raise SystemExit("Training text is too short. Provide more text than the context length.")
    split = int(len(encoded) * 0.9)
    train_data, val_data = encoded[:split], encoded[split:]
    if len(train_data) <= args.context_length + 1:
        raise SystemExit("Training corpus is too small for the selected context length. Add more text or lower --context-length.")
    if len(val_data) <= args.context_length + 1:
        val_data = train_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = ModelConfig(context_length=args.context_length, width=args.width, layers=args.layers, heads=args.heads)
    model = MeVTransformer(config).to(device)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint["config"] != config.__dict__:
            raise SystemExit("Resume checkpoint configuration does not match the selected model settings.")
        model.load_state_dict(checkpoint["model"])
        start_step = int(checkpoint.get("step", 0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    scaler_enabled = device == "cuda"
    print(f"Training from random initialization on {device}; parameters={sum(p.numel() for p in model.parameters()):,}")

    def batch(source):
        starts = torch.randint(0, len(source) - args.context_length - 1, (args.batch_size,))
        x = torch.stack([source[i:i + args.context_length] for i in starts]).to(device)
        y = torch.stack([source[i + 1:i + args.context_length + 1] for i in starts]).to(device)
        return x, y

    for step in range(start_step + 1, start_step + args.steps + 1):
        model.train()
        x, y = batch(train_data)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler_enabled):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_data)
                _, val_loss = model(vx, vy)
            print(f"step {step:>6}/{args.steps} | train {loss.item():.4f} | validation {val_loss.item():.4f}")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.__dict__, "model": model.state_dict(), "step": start_step + args.steps}, output)
    print(f"Saved checkpoint: {output}")

if __name__ == "__main__":
    main()
