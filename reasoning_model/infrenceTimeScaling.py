import torch
from collections import Counter
from answerEvaluator import extract_final_candidate
from reasoning_from_scratch.qwen3 import KVCache


def scale_logits_by_temperature(logits, temperature):
    if temperature is None or temperature <= 0:
        raise ValueError(f"Temperature value {temperature} is not correct.")
    return logits / temperature


# Backward-compatible alias for existing notebooks and scripts.
def scale_logits_by_temprature(logits, temprature):
    return scale_logits_by_temperature(logits, temprature)


@torch.inference_mode()
def generate_text_temp_stream_cache(
    model,
    token_ids,
    max_new_tokens,
    temperature=0.0,
    eos_token_id=None,
):
    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()

    out = model(token_ids, cache=cache)[:, -1]

    for _ in range(max_new_tokens):
        original_device = token_ids.device

        if temperature is None or temperature == 0.0:
            next_token = torch.argmax(out, dim=-1, keepdim=True)
        else:
            logits = scale_logits_by_temperature(out, temperature)
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            next_token = next_token.to(original_device)

        if eos_token_id is not None and torch.all(next_token == eos_token_id):
            break

        yield next_token

        next_token = next_token.to(device=original_device, dtype=torch.long)
        out = model(next_token, cache=cache)[:, -1]


def generate_text_stream_flex(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens,
    verbose=True,
    generate_func=None,
    **generate_kwargs,
):
    if generate_func is None:
        from generateText import generate_text_basic_stream

        generate_func = generate_text_basic_stream

    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    generated_ids = []

    for token in generate_func(
        model=model,
        token_ids=input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        **generate_kwargs,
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

@torch.inference_mode()
def generate_text_top_p_stream_cache(
        model,
        token_ids,
        max_new_tokens=2048,
        verbose=True,
        eos_token_id=None,
        temprature=0.,
        temperature=None,
        top_p=None,
):
    if temperature is not None:
        temprature = temperature

    model.eval()
    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()
    out = model(token_ids, cache=cache)[:, -1]

    for _ in range(max_new_tokens):

        orig_device = token_ids.device

        if temprature is None or temprature == 0.0:
             next_token = torch.argmax(out, dim=-1, keepdim=True)
        else:
            logits = scale_logits_by_temperature(logits=out, temperature=temprature)
            probas = torch.softmax(logits, dim=-1)
            probas = top_p_filter(probas=probas, top_p=top_p)
            next_token = torch.multinomial(probas.cpu(), num_samples=1)
            next_token = next_token.to(orig_device)

        if eos_token_id is not None and torch.all(next_token==eos_token_id):
            break
        yield next_token
        out = model(next_token, cache=cache)[:, -1]

def top_p_filter(probas, top_p):
    if top_p is None or top_p > 1:
        return probas

    sorted_probas, sorted_ids = torch.sort(probas, dim=1, descending=True)
    cumprobas = torch.cumsum(sorted_probas, dim=1)

    prefix = cumprobas - sorted_probas
    keep = prefix < top_p
    keep[:, 0] = True

    kept_sorted = torch.where(
        keep, sorted_probas,
        torch.zeros_like(sorted_probas)
    )

    filtered = torch.zeros_like(probas).scatter(1, sorted_ids, kept_sorted)
    denom = torch.sum(filtered, dim=1, keepdim=True).clamp_min(1e-12)
    return filtered/denom

def self_coinsistency_vote(
    model,
    tokenizer,
    prompt, 
    device,
    num_samples=10,
    top_p = 0.9,
    temprature = 0.8,
    max_new_tokens =2048,
    show_progress=True,
    show_long_answer =True,
    seed=None
):

    full_answer, short_answer = [], []

    for i in range(num_samples):

        if seed is None:
            torch.manual_seed(seed + i + 1)

        answer = generate_text_stream_flex(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            device=device,
            prompt=prompt,
            verbose=show_long_answer,
            generate_func=generate_text_top_p_stream_cache,
            temprature=temprature,
            top_p=top_p
        )

        short = extract_final_candidate(answer, fallback="number_then_full")
        full_answer.append(answer)
        short_answer.append(short)
        if show_progress:
            print(f"[sample {i + 1}/{num_samples}] -> {short!r}")

        counts = Counter(short_answer)
        groups = {s:[] for s in counts}

        for idx, s in enumerate(short_answer):
            groups[s].append(idx)

        mc = counts.most_common()
        if not mc:
            majority_winners, final_answer = [], None
        else:
            top_freq = mc[0][1]
            majority_winners = [s for s, f in mc if f == top_freq]
            final_answer = mc[0][0] if len(majority_winners) == 1 else None

            return {
                "full_answers":full_answer,
                "short_answers":short_answer,
                "counts": dict(counts),
                "groups": groups,
                "majority_winnners":majority_winners,
                "final_answer": final_answer
            }
