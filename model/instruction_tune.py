"""Assistant-target-only fine-tuning for a MeV base checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer
from policy import load_boundaries

def load_examples(path, tokenizer, context_length):
    examples = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        messages = item.get("messages")
        if not isinstance(messages, list):
            raise SystemExit(f"Line {line_no}: expected messages array")
        ids, mask = [], []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
                raise SystemExit(f"Line {line_no}: only user and assistant roles are supported")
            content = msg.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            prefix = tokenizer.encode(f"{msg['role'].upper()}: ")
            body = tokenizer.encode(content.strip() + "\n")
            ids.extend(prefix + body)
            mask.extend([False] * len(prefix) + ([msg["role"] == "assistant"] * len(body)))
        if len(ids) >= 2:
            ids, mask = ids[-context_length-1:], mask[-context_length-1:]
            examples.append((ids, mask))
    if not examples:
        raise SystemExit("No usable instruction examples found.")
    return examples

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="../data/instructions.jsonl")
    p.add_argument("--checkpoint", default="../checkpoints/mev-base.pt")
    p.add_argument("--out", default="../checkpoints/mev-instruct.pt")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    args = p.parse_args()
    source = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    if not source.is_file() or not checkpoint_path.is_file():
        raise SystemExit("Instruction data and a trained base checkpoint are both required.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = MeVTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    examples = load_examples(source, MeVTokenizer(), config.context_length)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for step in range(1, args.steps + 1):
        batch = [examples[i] for i in torch.randint(0, len(examples), (args.batch_size,)).tolist()]
        x = torch.zeros((args.batch_size, config.context_length), dtype=torch.long, device=device)
        y = torch.full_like(x, -100)
        for row, (ids, assistant_mask) in enumerate(batch):
            ids_t = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t = torch.tensor(assistant_mask, dtype=torch.bool, device=device)
            n = min(len(ids) - 1, config.context_length)
            x[row, :n] = ids_t[:n]
            targets = ids_t[1:n+1].clone()
            target_mask = mask_t[1:n+1]
            targets[~target_mask] = -100
            y[row, :n] = targets
        if not (y != -100).any():
            continue
        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"instruction step {step}/{args.steps} | assistant loss {loss.item():.4f}")
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config.__dict__, "model": model.state_dict(),
                "step": int(checkpoint.get("step", 0)) + args.steps}, output)
    print(f"Saved instruction-tuned checkpoint: {output}")

if __name__ == "__main__":
    main()
