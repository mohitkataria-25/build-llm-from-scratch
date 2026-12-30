import json
import time
from pathlib import Path
from pprint import pprint

from answerEvaluator import extract_final_candidate, grade_answer
from generateText import generate_text_stream_concat
from loadEvalDataset import load_math500_test, tests
from prompting import render_prompt
from stats import eta_progress_message


def run_demos_table(tests):
    header = ("Test", "Expect", "Got", "Status")
    rows = []

    for name, prediction, ground_truth, expected in tests:
        got = grade_answer(prediction, ground_truth)
        status = "PASS" if got == expected else "FAIL"
        rows.append((name, str(expected), str(got), status))

    data = [header] + rows
    col_widths = [
        max(len(row[column]) for row in data)
        for column in range(len(header))
    ]

    for row in data:
        print(" | ".join(
            row[column].ljust(col_widths[column])
            for column in range(len(header))
        ))

    passed = sum(row[3] == "PASS" for row in rows)
    print(f"\nPassed {passed}/{len(rows)}")

def evaluate_math500_stream(
    model,
    tokenizer,
    device,
    math_data,
    out_path=None,
    max_new_tokens=512,
    verbose=False,
):

    if out_path is None:
        dev_name = str(device).replace(":", "-")  # Make filename compatible with Windows
        out_path = Path(f"math500-{dev_name}.jsonl")

    num_examples = len(math_data)
    num_correct = 0
    start_time = time.time()

    with open(out_path, "w", encoding="utf-8") as f:  # Save results for inspection
        for i, row in enumerate(math_data, start=1):
            prompt = render_prompt(row["problem"])    # 1. Apply prompt template
            gen_text = generate_text_stream_concat(   # 2. Generate response
                model, tokenizer, prompt, device,
                max_new_tokens=max_new_tokens,
                verbose=verbose,
            )

            extracted = extract_final_candidate(  # 3. Extract and normalize answer
                gen_text
            )
            is_correct = grade_answer(            # 4. Grade answer
                extracted, row["answer"]
            )
            num_correct += int(is_correct)

            record = {  # Record to be saved for inspection
                "index": i,
                "problem": row["problem"],
                "gtruth_answer": row["answer"],
                "generated_text": gen_text,
                "extracted": extracted,
                "correct": bool(is_correct),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

            progress_msg = eta_progress_message(
                processed=i,
                total=num_examples,
                start_time=start_time,
                show_eta=True,
                label="MATH-500",
            )
            print(progress_msg, end="\r", flush=True)
            if verbose:  # Print responses during the generation process
                print(
                    f"\n\n{'='*50}\n{progress_msg}\n"
                    f"{'='*50}\nExtracted: {extracted}\n"
                    f"Expected:  {row['answer']}\n"
                    f"Correct so far: {num_correct}\n{'-'*50}"
                )

    # Print summary information
    seconds_elapsed = time.time() - start_time
    acc = num_correct / num_examples if num_examples else 0.0
    print(f"\nAccuracy: {acc*100:.1f}% ({num_correct}/{num_examples})")
    print(f"Total time: {seconds_elapsed/60:.1f} min")
    print(f"Logs written to: {out_path}")
    return num_correct, num_examples, acc

if __name__ == "__main__":
    run_demos_table(tests)
    math_data = load_math500_test()
    print("Number of entries:", len(math_data))
    pprint(math_data[0])
