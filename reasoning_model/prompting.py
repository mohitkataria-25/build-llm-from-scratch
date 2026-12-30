def render_prompt(prompt):
    return (
        "you are a helpful math assistant.\n"
        "Answer the following question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )

def render_prompt_with_think_tokens(prompt, ):
    return (
        "you are a helpful math assistant.\n"
        "When solving the promblem, first write your resoninig inside <think> and <think/> tage.\n"
        "Then write the final result on a new line in the exact format:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{prompt}\n\nAnswer:"
    )
