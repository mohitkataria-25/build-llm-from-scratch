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
| Configure | `configs/` | Settings for each training run: the baseline, and the next experiment. |
| Plot | `plotRuns.py` | Draws the training curves from the saved logs. |
| Run | `runPipeline.py` | Ties loading, prompting, generation and scoring together. |

## Result: MATH-500

This is the published Qwen3-0.6B reasoning model, **not a model I trained**. It is the baseline that training has to be compared with.

| Measure | Correct |
| --- | --- |
| All 500 problems | 259 (51.8%) |
| Counting only answers given in the requested `\boxed{}` form | 250 (50.0%) |

The model stopped short of a boxed answer on 176 problems. For those the grader falls back to the last number in the text, which matched 9 times, so the second row is the stricter figure. The grade for every problem is in [`results/math500_qwen3_0.6b_reasoning.csv`](results/math500_qwen3_0.6b_reasoning.csv).

## Question and hypothesis

**Question:** can a short GRPO run on a laptop-sized budget make Qwen3-0.6B solve more maths problems it has not seen?

**Hypothesis:** the runs so far fail because of sampling, not because of the method. With two answers per problem, both are usually wrong, so the step carries no signal. Eight answers and a 512-token limit should make far more steps informative.

**What would prove it wrong:** if fewer than a quarter of the steps in the [`grpo_more_samples`](configs/grpo_more_samples.json) run contain both a rewarded and an unrewarded answer, more sampling alone is not the fix. That run has not been done yet.

## Result: three GRPO runs

All three start from the Qwen3-0.6B base model with 2 sampled answers per step and a 256-token limit.

![Reward, loss and answer length for each step of three runs](results/grpo_runs/curves.png)

| Run | Steps | Steps with any reward | Steps the model could learn from | Steps where both answers hit the limit |
| --- | --- | --- | --- | --- |
| [Run 1](results/grpo_runs/run1_2026-12-27_1941.csv), 27 Dec | 25 | 1 | 1 | 1 |
| [Run 2](results/grpo_runs/run2_2026-12-30_1923.csv), 30 Dec | 20 | 3 | 2 | 5 |
| [Run 3](results/grpo_runs/run3_2026-12-30_2002.csv), 30 Dec | 20 | 2 | 2 | 10 |

- A step teaches the model something only when one answer scores higher than the other. That happened in 5 of 65 steps. In run 2, step 9, both answers were rewarded, so the policy loss was still zero.
- Reward is not always a correct answer. Run 3 also gave a point for using a `<think>` block, and the log does not separate the two.
- The full settings were saved only for [run 3](results/grpo_runs/run3_2026-12-30_2002.config.json), recovered from the script as it was when the run started. Runs 1 and 2 used earlier versions of the script, so they cannot be repeated exactly.

These runs were made before the fixes listed below. Run 3 used MATH-500 problems, which are the test set, and runs 1 and 2 may have too, so no checkpoint from them should be scored on MATH-500. Training now uses the separate 12,000-problem training set.

## Fixed since those runs

- The KL term compared the model with a fresh copy of itself at every step, so its value was always zero. It now uses one frozen copy of the starting model.
- The token limit passed to training was ignored, and log rows were written without separators. The logs here have been split back into columns; their values are unchanged.
- Self-consistency voting failed without a seed and returned after the first sample.

## Run it

```bash
cd reasoning_model
python -m pip install -r requirements.txt
python -m pytest tests              # no download needed
python runPipeline.py               # downloads Qwen3-0.6B, about 1.5 GB
python reinforcementLearning.py     # 20 GRPO steps, settings from configs/grpo_baseline.json
python reinforcementLearning.py --config configs/grpo_more_samples.json
python plotRuns.py                  # redraws the curves above
```

Each training run now saves its settings in a `.config.json` file next to its log.

The tests cover the grader, voting, scoring and the training loop, using a tiny random model. The full model has not been rerun since the fixes.

## Attribution

This is a study project that follows Sebastian Raschka's *Build a Reasoning Model (From Scratch)* and its [companion repository](https://github.com/rasbt/reasoning-from-scratch), and much of the code closely follows the book. The Qwen3 model and tokenizer code is imported from his `reasoning-from-scratch` package. His code is under the Apache License 2.0, included as [`LICENSE-reasoning-from-scratch.txt`](LICENSE-reasoning-from-scratch.txt). The weights are Qwen3-0.6B from the Qwen team, and the problems come from the MATH dataset. Weights and datasets are downloaded when needed and are not stored here.
