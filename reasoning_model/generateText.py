from pathlib import Path
import time

import torch

from reasoning_from_scratch.qwen3 import (
    KVCache,
    QWEN_CONFIG_06_B,
    Qwen3Model,
    Qwen3Tokenizer,
    download_qwen3_small,
)
from checkCompute import get_device
from stats import generate_stats


@torch.inference_mode()
def generate_text_basic_stream(model, token_ids, max_new_tokens, eos_token_id=None):
    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = token_ids.device

    token_ids = token_ids.to(device=model_device, dtype=torch.long)
    out = model(token_ids, cache=cache)[:, -1]

    for step in range(max_new_tokens):
        next_token = torch.argmax(out, dim=-1, keepdim=True)

        if eos_token_id is not None and torch.all(next_token == eos_token_id):
            break

        yield next_token

        if step + 1 < max_new_tokens:
            next_token = next_token.to(device=model_device, dtype=torch.long)
            out = model(next_token, cache=cache)[:, -1]


def generate_text_stream_concat(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens,
    verbose=True,
):
    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    generated_ids = []

    for token in generate_text_basic_stream(
        model=model,
        token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
    ):
        next_token_id = token.squeeze(0)
        generated_ids.append(next_token_id.item())

        if verbose:
            print(
                tokenizer.decode(next_token_id.tolist()),
                end="",
                flush=True,
            )

    return tokenizer.decode(generated_ids)


def main():
    download_qwen3_small(tokenizer_only=False, kind="base", out_dir="qwen3")

    model_path = Path("qwen3") / "qwen3-0.6B-base.pth"
    model = Qwen3Model(QWEN_CONFIG_06_B)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))

    device = get_device()
    model.to(device=device)
    model.eval()

    tokenizer_path = Path("qwen3") / "tokenizer-base.json"
    tokenizer = Qwen3Tokenizer(tokenizer_file_path=tokenizer_path)

    prompt = "Explain large language models in a single sentence."
    input_ids = torch.tensor(
        tokenizer.encode(prompt=prompt),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    start = time.time()
    generated_ids = []

    for token in generate_text_basic_stream(
        model=model,
        token_ids=input_ids,
        max_new_tokens=100,
        eos_token_id=tokenizer.eos_token_id,
    ):
        next_token_id = token.squeeze(0)
        generated_ids.append(next_token_id)
        print(tokenizer.decode(next_token_id.tolist()), end="", flush=True)

    end = time.time()

    if generated_ids:
        output_ids = torch.cat(generated_ids, dim=0)
        generate_stats(
            output_token_ids=output_ids,
            start_time=start,
            end_time=end,
            tokenizer=tokenizer,
        )


if __name__ == "__main__":
    main()

