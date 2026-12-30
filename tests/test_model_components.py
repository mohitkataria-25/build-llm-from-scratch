"""Check the hand-written components against PyTorch's own versions."""
import torch

from GPT.gpt import GELU, GPTModel, LayerNorm
from multiAttention.multiAttention import MultiHeadAttention

TINY = {
    "vocab_size": 50,
    "context_length": 16,
    "emb_dim": 32,
    "num_heads": 4,
    "num_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": False,
}


def test_gelu_matches_pytorch():
    x = torch.linspace(-6, 6, 201)
    expected = torch.nn.functional.gelu(x, approximate="tanh")
    torch.testing.assert_close(GELU()(x), expected)


def test_layernorm_matches_pytorch():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(LayerNorm(32)(x), torch.nn.LayerNorm(32)(x))


def test_attention_ignores_later_tokens():
    torch.manual_seed(0)
    attention = MultiHeadAttention(d_in=8, d_out=8, context_length=6, num_heads=2, dropout=0.0)
    x = torch.randn(1, 6, 8)
    changed = x.clone()
    changed[:, 4:] = torch.randn(1, 2, 8)
    torch.testing.assert_close(attention(x)[:, :4], attention(changed)[:, :4])


def test_model_output_is_causal_and_finite():
    torch.manual_seed(0)
    model = GPTModel(TINY).eval()
    tokens = torch.randint(0, 50, (1, 10))
    changed = tokens.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) % 50
    before, after = model(tokens), model(changed)
    assert torch.isfinite(before).all()
    torch.testing.assert_close(before[:, :6], after[:, :6])


def test_model_can_learn_one_batch():
    torch.manual_seed(0)
    model = GPTModel(TINY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tokens = torch.randint(0, 50, (4, 17))
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    for _ in range(100):
        loss = torch.nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1
