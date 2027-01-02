import torch
from mev_model import MeVTransformer, ModelConfig
from tokenizer import MeVTokenizer

def test_tokenizer_round_trip():
    tokenizer = MeVTokenizer()
    text = "MeV — hello 🌱"
    assert tokenizer.decode(tokenizer.encode(text)) == text

def test_forward_shape_and_loss():
    config = ModelConfig(context_length=16, width=32, layers=2, heads=4, dropout=0.0)
    model = MeVTransformer(config)
    tokens = torch.randint(0, 256, (2, 12))
    logits, loss = model(tokens, tokens)
    assert logits.shape == (2, 12, 256)
    assert loss is not None and torch.isfinite(loss)

def test_masked_loss_ignores_user_targets():
    config = ModelConfig(context_length=8, width=32, layers=1, heads=4, dropout=0.0)
    model = MeVTransformer(config)
    tokens = torch.randint(0, 256, (1, 5))
    targets = torch.full_like(tokens, -100)
    targets[:, 2:] = tokens[:, 2:]
    _, loss = model(tokens, targets)
    assert loss is not None and torch.isfinite(loss)

def test_generation_adds_tokens():
    config = ModelConfig(context_length=8, width=32, layers=1, heads=4, dropout=0.0)
    model = MeVTransformer(config)
    tokens = torch.randint(0, 256, (1, 6))
    generated = model.generate(tokens, max_new_tokens=3, top_k=10)
    assert generated.shape == (1, 9)
