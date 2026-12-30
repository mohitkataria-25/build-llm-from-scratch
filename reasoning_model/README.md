# Building a reasoning model

How do you get a small language model to reason better, and how do you know that it did? This folder works through both questions on Qwen3-0.6B: a grader for maths answers, ways to improve answers at inference time, and reinforcement learning with GRPO.

**Status:** in progress. The grader and evaluation work and have a full result below. The GRPO training loop runs, but only in short runs of under 30 steps so far, and it has not been shown to improve the model.

## What is here

| Step | File | What it does |
| --- | --- | --- |
| Grade answers | `answerEvaluator.py` | Finds the final answer in a response, normalises LaTeX, and checks equality with SymPy, so `\frac{14}{3}` equals `14/3`. |
| Evaluate | `evaluate.py` | Runs a model over MATH-500 and saves every response and grade. |
| Sample | `infrenceTimeScaling.py` | Temperature and top-p sampling, and self-consistency voting over several answers. |
| Refine | `selfRefinment.py` | Draft, critique and revise, keeping a revision only if it scores at least as well. |
| Train | `reinforcementLearning.py` | GRPO: sample several answers, reward the correct ones, and add a KL term that holds the model near its starting point. |
| Run | `runPipeline.py` | Ties loading, prompting, generation and scoring together. |

## Result: MATH-500

This is the published Qwen3-0.6B reasoning model, **not a model I trained**. It is the baseline that training has to be compared with.

| Measure | Correct |
| --- | --- |
| All 500 problems | 259 (51.8%) |
| Counting only answers given in the requested `\boxed{}` form | 250 (50.0%) |

The model stopped short of a boxed answer on 176 problems. For those the grader falls back to the last number in the text, which matched 9 times, so the second row is the stricter figure. The grade for every problem is in [`results/math500_qwen3_0.6b_reasoning.csv`](results/math500_qwen3_0.6b_reasoning.csv).

## Result: latest GRPO run

Starting from the Qwen3-0.6B base model, with 2 sampled answers per step and up to 256 tokens each ([log](results/grpo_20_steps_2026-12-30.csv)):

- Only 2 of 20 steps produced any reward. In the other 18 both answers scored zero, so the policy loss was zero and there was nothing to learn from.
- Both answers hit the 256-token limit in 10 of the 20 steps.

This run was made before the fixes listed below. It used MATH-500 problems, which are the test set, so its checkpoints must not be scored on MATH-500. Training now uses the separate 12,000-problem training set. The next run needs more samples per step and a longer token limit.

## Fixed since that run

- The KL term compared the model with a fresh copy of itself at every step, so its value was always zero. It now uses one frozen copy of the starting model.
- The token limit passed to training was ignored, and log rows were written without separators. The log here has been split back into columns; its values are unchanged.
- Self-consistency voting failed without a seed and returned after the first sample.

## Run it

```bash
cd reasoning_model
python -m pip install -r requirements.txt
python -m pytest tests              # no download needed
python runPipeline.py               # downloads Qwen3-0.6B, about 1.5 GB
python reinforcementLearning.py     # 20 GRPO steps on the base model
```

The tests cover the grader, voting, scoring and the training loop, using a tiny random model. The full model has not been rerun since the fixes.

## Attribution

This is a study project that follows Sebastian Raschka's *Build a Reasoning Model (From Scratch)* and its [companion repository](https://github.com/rasbt/reasoning-from-scratch), and much of the code closely follows the book. The Qwen3 model and tokenizer code is imported from his `reasoning-from-scratch` package. His code is under the Apache License 2.0, included as [`LICENSE-reasoning-from-scratch.txt`](LICENSE-reasoning-from-scratch.txt). The weights are Qwen3-0.6B from the Qwen team, and the problems come from the MATH dataset. Weights and datasets are downloaded when needed and are not stored here.
