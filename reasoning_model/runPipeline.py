from loadModel import load_model_and_tokenizer, WHICH_MODEL
from checkCompute import get_device
from answerEvaluator import extract_final_candidate, grade_answer
from evaluate import evaluate_math500_stream
from loadEvalDataset import load_math500_test
from prompting import render_prompt
from generateText import generate_text_stream_concat
from infrenceTimeScaling import generate_text_stream_flex, generate_text_temp_stream_cache
from selfRefinment import avg_logprob_answer, hueristic_scoring, self_refinement_loop
from functools import partial

def mini_eval_demo(model, tokenizer, device, max_new_tokens=2048):
    example = {
        "problem": "compute 1/2 + 1/6.",
        "answer": "2/3",
    }

    prompt = render_prompt(example["problem"])
    generated_text = generate_text_stream_concat(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        verbose=True,
        device=device,
    )

    pred_answer = extract_final_candidate(text=generated_text)
    is_correct = grade_answer(
        pred_text=pred_answer,
        gt_text=example["answer"],
    )

    print(f"\ndevice: {device}")
    print(f"Prediction: {pred_answer}")
    print(f"Ground Truth: {example['answer']}")
    print(f"Correct: {is_correct}")



def run_pipeline(
    prompt=None,
    max_new_tokens=2048,
    use_compile=True,
    math500=False,
    temperature=None,
    score_fn=None
):
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(
        device=device,
        which_model=WHICH_MODEL,
        use_compile=use_compile,
    )

    if math500:
        math_data = load_math500_test()
        return evaluate_math500_stream(
            model=model,
            tokenizer=tokenizer,
            device=device,
            math_data=math_data,
            max_new_tokens=max_new_tokens,
            verbose=False,
        )

    if prompt is None:
        raise ValueError("prompt is required when math500=False")

    rendered_prompt = render_prompt(prompt)
    print("\nPrompt:")
    print(rendered_prompt)

    if temperature is not None:
        generated_text = generate_text_stream_flex(
            model=model,
            tokenizer=tokenizer,
            prompt=rendered_prompt,
            max_new_tokens=max_new_tokens,
            verbose=True,
            device=device,
            generate_func=generate_text_temp_stream_cache,
            temperature=temperature,
        )
    else:
        generated_text = generate_text_stream_concat(
            model=model,
            tokenizer=tokenizer,
            prompt=rendered_prompt,
            max_new_tokens=max_new_tokens,
            verbose=True,
            device=device,
        )

    if score_fn:
        if score_fn is True:
            active_score_fn = partial(
                avg_logprob_answer,
                model=model,
                tokenizer=tokenizer,
                device=device,
            )
        elif callable(score_fn):
            active_score_fn = score_fn
        else:
            raise TypeError("score_fn must be callable or True")

        result_logprob = self_refinement_loop(
            model=model,
            tokenizer=tokenizer,
            raw_prompt=prompt,
            device=device,
            iterations=2,
            max_new_tokens=max_new_tokens,
            max_toknes_critique=256,
            score_fn=active_score_fn,
            prompt_rendrer=render_prompt,
            temperature=temperature if temperature is not None else 0.7,
            top_p=0.8,
            verbose=True,
        )
        generated_text = result_logprob["final_full"]

    mini_eval_demo(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_new_tokens,
    )

    return generated_text


if __name__ == "__main__":
    prompt = (
        r"If $a+b=3$ and $ab=\tfrac{13}{6}$, "
        r"what is the value of $a^2+b^2$?"
    )
    run_pipeline(prompt=prompt,temperature=0.8, score_fn=True)