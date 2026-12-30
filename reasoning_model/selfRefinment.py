from infrenceTimeScaling import extract_final_candidate, generate_text_top_p_stream_cache, generate_text_stream_flex
from generateText import generate_text_stream_concat
from prompting import render_prompt
from functools import partial
import math
import torch

def hueristic_scoring(
        answer,
        prompt=None,
        boxed_bonus = 2.0,
        fulltext_bonus = 0.0,
        brevity_bonus = 500.0,
        extract_bonus=1.0,
):
    score = 0.0

    cand = extract_final_candidate(text=answer, fallback=None)
    if cand:
        score += boxed_bonus
    else:
        cand = extract_final_candidate(text=answer, fallback="number_only")
        if cand:
            score += extract_bonus
        else:
            cand = extract_final_candidate(text=answer, fallback="number_then_full")
            if cand:
                score += fulltext_bonus

    score += 1.5 * math.exp(-len(answer) / brevity_bonus)
    return score

@torch.inference_mode()
def calculate_next_token_probs(model, tokenizer, prompt, device, show = True):

    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    all_probs = torch.softmax(logits, dim=-1)
    t_idx = torch.arange(0, token_ids.shape[0] - 1, device=device)
    next_ids = token_ids[1:]
    next_token_probas = all_probs[t_idx, next_ids]
    prod_all_token_probas = torch.prod(next_token_probas)
    if show:
        print("Next-token probabilities:", next_token_probas)
        print("Joint Probability:", prod_all_token_probas)

    return next_token_probas, prod_all_token_probas

@torch.inference_mode()
def calculate_next_token_logprob(model, tokenizer, device, prompt, show=True):

    token_ids = torch.tensor(tokenizer.encode(prompt), device=device)
    logits = model(token_ids.unsqueeze(0)).squeeze(0)
    all_probs = torch.log_softmax(logits, dim=-1)
    t_idx = torch.arange(0, all_probs.shape[0] - 1, device=device)
    next_ids = token_ids[1:]
    next_token_probs = all_probs[t_idx, next_ids]
    prod_all_token_probs = torch.sum(next_token_probs)
    if show:
            print("Next-token probabilities:", next_token_probs)
            print("Joint Probability:", prod_all_token_probs)
    
    return next_token_probs, prod_all_token_probs

@torch.inference_mode()
def avg_logprob_answer(model, tokenizer, prompt, answer, device = 'cpu'):

    prompt_ids = tokenizer.encode(prompt)
    # The answer continues the prompt, so it must not get its own chat turn
    answer_ids = tokenizer.encode(answer, chat_wrapped=False)
    full_ids = torch.tensor(prompt_ids + answer_ids, device=device)

    logits = model(full_ids.unsqueeze(0)).squeeze(0)
    logprobs = torch.log_softmax(logits, dim=-1)

    start = len(prompt_ids) - 1
    end = full_ids.shape[0]-1

    t_idx = torch.arange(start=start, end=end, device=device)
    next_tokens = full_ids[start + 1: end + 1]

    next_token_logps = logprobs[t_idx, next_tokens]

    return torch.mean(next_token_logps)

def make_critique_prompt(raw_prompt, draft):
    return (
        "You are a meticulous reviewer. Identify logical errors, missing "
        "steps, or arithmetic mistakes. If the answer seems correct, "
        "say so briefly. Then propose a concise plan to fix issues.\n\n"
        f"Question:\n{raw_prompt}\n\n"
        f"Draft answer:\n{draft}\n\n"
        "Write a short critique and bullet-point fix plan "
        "(under ~120 words).\n"
        "Critique:"
    )

def make_refine_prompt(raw_prompt, draft, critique):
    return (
        "Revise the answer using the critique. Keep it concise and "
        "end with a final boxed result: \\boxed{ANSWER}\n\n"
        f"Question:\n{raw_prompt}\n\n"
        f"Previous answer:\n{draft}\n\n"
        f"Critique:\n{critique}\n\n"
        "Revised answer:"
    )

def self_refinement_loop(
        model,
        tokenizer,
        raw_prompt,
        device,
        iterations=2,
        max_new_tokens=2048,
        max_toknes_critique=256,
        max_response_tokens=None,
        max_critique_tokens=None,
        score_fn=None,
        prompt_rendrer=None,
        prompt_renderer=None,
        prompt_suffix="",
        verbose=True,
        temprature=0.7,
        temperature=None,
        top_p=0.9,
):
    if max_response_tokens is not None:
        max_new_tokens = max_response_tokens
    if max_critique_tokens is not None:
        max_toknes_critique = max_critique_tokens
    if temperature is not None:
        temprature = temperature

    renderer = prompt_renderer or prompt_rendrer or render_prompt
    prompt = renderer(raw_prompt) + prompt_suffix

    current_full = generate_text_stream_flex(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        verbose=verbose,
        generate_func=generate_text_top_p_stream_cache,
        temprature=temprature,
        top_p=top_p,
    )
    current_extracted = extract_final_candidate(
        text=current_full, fallback="number_then_full"
    )
    current_score = score_fn(answer=current_full, prompt=prompt) if score_fn else 0.0

    steps = []
    for it in range(iterations):
        draft_before_full = current_full
        draft_before_extracted = current_extracted
        score_before = current_score

        critique_prompt = make_critique_prompt(
            raw_prompt=raw_prompt, draft=draft_before_full
        )
        critique_full = generate_text_stream_flex(
            model=model,
            tokenizer=tokenizer,
            prompt=critique_prompt,
            device=device,
            max_new_tokens=max_toknes_critique,
            verbose=verbose,
            generate_func=generate_text_top_p_stream_cache,
            temprature=temprature,
            top_p=top_p,
        )

        refine_prompt = make_refine_prompt(
            raw_prompt=raw_prompt,
            draft=draft_before_full,
            critique=critique_full,
        )
        revised_full = generate_text_stream_flex(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=refine_prompt,
            max_new_tokens=max_new_tokens,
            verbose=verbose,
            generate_func=generate_text_top_p_stream_cache,
            temprature=temprature,
            top_p=top_p,
        )
        revised_extracted = extract_final_candidate(
            text=revised_full, fallback="number_then_full"
        )
        revised_score = (
            score_fn(answer=revised_full, prompt=prompt) if score_fn else 0.0
        )

        step = {
            "iteration": it + 1,
            "draft_full": draft_before_full,
            "draft_extracted": draft_before_extracted,
            "critique": critique_full,
            "revised_full": revised_full,
            "revised_extracted": revised_extracted,
            "score_before": score_before,
            "score_after": revised_score,
        }
        steps.append(step)

        if verbose:
            print(
                f"[Refinement {it + 1}/{iterations}]"
                f"\nCurrent: {draft_before_extracted}"
                f"\nRevised: {revised_extracted}"
                f"\nScore before: {score_before:.3f}"
                f"\nScore after: {revised_score:.3f}"
                f"\n{'=' * 25}"
            )

        if revised_score >= current_score:
            current_full = revised_full
            current_extracted = revised_extracted
            current_score = revised_score

    return {
        "final_full": current_full,
        "final_extracted": current_extracted,
        "final_score": current_score,
        "steps": steps,
    }
