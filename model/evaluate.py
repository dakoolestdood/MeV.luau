"""Evaluate a trained MeV checkpoint on held-out UTF-8 text and print samples."""
import argparse
from pathlib import Path
import torch
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="../checkpoints/mev-base.pt")
    parser.add_argument("--data", required=True, help="Held-out UTF-8 text file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--sample-prompt", default="MeV is")
    parser.add_argument("--sample-tokens", type=int, default=120)
    args = parser.parse_args()

    checkpoint_path, data_path = Path(args.checkpoint), Path(args.data)
    if not checkpoint_path.is_file() or not data_path.is_file():
        raise SystemExit("Both checkpoint and held-out evaluation text must exist.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    model = MeVTransformer(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = MeVTokenizer()
    tokens = torch.tensor(tokenizer.encode(data_path.read_text(encoding="utf-8")), dtype=torch.long)
    if tokens.numel() < config.context_length + 2:
        raise SystemExit("Evaluation text is too short for this checkpoint context length.")
    with torch.no_grad():
        losses = []
        for _ in range(args.batches):
            starts = torch.randint(0, len(tokens) - config.context_length - 1, (args.batch_size,))
            x = torch.stack([tokens[i:i + config.context_length] for i in starts]).to(device)
            y = torch.stack([tokens[i + 1:i + config.context_length + 1] for i in starts]).to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
        mean_loss = sum(losses) / len(losses)
        print(f"held-out loss: {mean_loss:.4f}")
        print(f"held-out perplexity: {torch.exp(torch.tensor(mean_loss)).item():.2f}")
        prompt = tokenizer.encode(args.sample_prompt)[-config.context_length:]
        input_ids = torch.tensor(prompt, dtype=torch.long, device=device)[None, :]
        generated = model.generate(input_ids, max_new_tokens=args.sample_tokens)
        print("\n--- sample (not a quality guarantee) ---")
        print(tokenizer.decode(generated[0].tolist()))

if __name__ == "__main__":
    main()
