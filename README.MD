# Build an LLM from Scratch

A hands-on PyTorch implementation of GPT-style language-model components, built through study of Sebastian Raschka’s *Build a Large Language Model (From Scratch)*.

This repository documents my work at the model implementation level: how tokens become embeddings, how causal attention moves information through a transformer, and how next-token training, generation and fine-tuning fit together. It complements my professional work in AI engineering, Python systems and platforms.

**Status:** educational implementation snapshot. The source contains architecture, training, checkpoint-loading, fine-tuning and evaluation workflows; a validated end-to-end reproduction and published benchmark results are still outstanding.

## Implementation map

| Area | Source | What is implemented |
| --- | --- | --- |
| Data preparation | `embeddings/embeddings.py` | GPT-2 tokenization through `tiktoken`, sliding-window input/target pairs, a PyTorch data loader and embedding demonstrations. |
| Attention | `multiAttention/multiAttention.py` | Multi-head attention used by the transformer blocks. |
| Model | `GPT/gpt.py` | Token and position embeddings, custom normalization and GELU, feed-forward layers, residual connections, transformer blocks and an output projection. |
| Training | `train/gpt_train.py` | Next-token cross-entropy, AdamW, train/validation loss calculation, sample generation, loss plotting and checkpoint saving. |
| Generation | `GPT/gpt.py`, `train/gpt_generate.py` | Greedy generation plus temperature/top-k sampling code; pretrained GPT-2 loading workflow. |
| Checkpoints | `train/gpt_download.py` | GPT-2 checkpoint download/loading utilities. |
| Fine-tuning | `tuning/gpt_class_finetuning.py`, `tuning/gpt_instruction_finetuning.py` | Classification and instruction-tuning workflows. |
| Evaluation | `tuning/ollama_evaluate.py` | An experimental local Ollama judge workflow for generated instruction responses. |
| Reasoning | [`reasoning_model/`](reasoning_model/) | Work in progress on Qwen3-0.6B: a maths answer grader, MATH-500 evaluation, self-consistency, self-refinement and GRPO training. |

## Architecture

Text is tokenized into input/target sequences. Token and positional embeddings feed a stack of transformer blocks with causal multi-head attention and feed-forward layers. The output projection produces next-token logits for cross-entropy training or autoregressive generation.

The model components are implemented in PyTorch. GPT-2 tokenization is supplied by `tiktoken`; pretrained weights are loaded separately from the from-scratch training path.

## Set up a local environment

Run from the repository root: the current scripts use relative data paths and some modules execute demonstration code when imported.

```bash
git clone https://github.com/mohitkataria-25/build-llm-from-scratch.git
cd build-llm-from-scratch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch tiktoken matplotlib requests
```

These packages cover the core model/training imports. The pretrained and fine-tuning paths additionally import `numpy`, `tensorflow`, `tqdm` and `pandas`; the Ollama evaluation script also imports `psutil`. Install those only for the relevant workflow. Dependency versions and a tested Python/environment matrix have not yet been recorded, so this is a starting environment rather than a locked reproduction.

## Entry points and expected artifacts

The commands below identify the existing entry points. They have not been execution-validated in this documentation update; review the correctness notes before starting a training or pretrained run.

| Workflow | Command from repository root | Behavior in source |
| --- | --- | --- |
| Embedding demonstration | `python embeddings/embeddings.py` | Creates a batch of token-plus-position embeddings and prints its shape. |
| Architecture/generation demonstration | `python GPT/gpt.py` | Instantiates a randomly initialized model and generates tokens; this is not a trained-model quality demonstration. |
| Next-token training | `python train/gpt_train.py` | Trains on `the-verdict.txt`, prints sampled losses when its evaluation condition is met, and writes `loss.pdf` and `model.pth`. |
| Pretrained generation | `python train/gpt_generate.py --prompt "Every effort moves you" --device cpu` | Attempts GPT-2 download, weight assignment and generation. Checkpoint compatibility needs correction and validation. |

The checked-in training configuration uses context length 256, embedding dimension 768, 12 heads, 12 layers, batch size 2 and 10 epochs, with seed 123. It selects CUDA when available and otherwise CPU; automatic Apple MPS selection is not implemented in that training entry point. The 90/10 train/validation split is made over the text before constructing sequence windows.

The default model is substantial for a local demonstration. A smaller configuration is a sensible first validation step, but no runtime, memory or throughput measurements are claimed here. Downloaded GPT-2 files live under `gpt2/`; generated checkpoints and plots are local artifacts, not included results.

## Reproducibility and correctness notes

A source review identified the following work before this snapshot should be presented as a reproducible training result:

- **Numerical components:** `LayerNorm`, `GELU` and the causal attention mask have been corrected. `python -m pytest tests` checks the first two against PyTorch and confirms that a token's output does not depend on later tokens.
- **Pretrained compatibility:** reconcile the model’s `trfblock` attribute with the loader’s `trf_blocks` references; verify parameter keys, normalization assignments and tensor shapes.
- **Generation and evaluation:** correct tensor-to-list conversion in pretrained generation, review device placement, and fix the Ollama process check and numeric score parsing before reporting judge averages.
- **Training records:** validate evaluation scheduling and sample generation, then record the environment, complete configuration, dataset identity, loss traces and generated samples for a fresh run.

Apart from the numerical components, these notes describe source-level findings, not completed runtime tests.

## Results and experimental evidence

For the GPT model, no numerical benchmark, validated loss curve or reproducible model-quality comparison is published in this repository yet. The [reasoning model folder](reasoning_model/) has a MATH-500 baseline for a pretrained model. The presence of training/evaluation code is separate from evidence of a successful run.

The next experiment should establish a small, numerically checked CPU baseline. Record the commit, environment, seed, model configuration, data split, training/validation losses, elapsed time and fixed-prompt generations. After that, compare greedy decoding with temperature/top-k sampling while holding the checkpoint, prompts and generation budget fixed.

## Attribution and contribution scope

The architectural approach and learning progression follow [Sebastian Raschka’s book](https://www.manning.com/books/build-a-large-language-model-from-scratch) and its [companion repository](https://github.com/rasbt/LLMs-from-scratch).

My contribution is the hands-on implementation and organization of this study repository. It should be read as an engineering learning project based on that material. Independent experimental extensions will be identified separately with their methods and results as they are added.

## Next steps

1. Correct and validate checkpoint assignment and evaluation utilities.
2. Add a minimal dependency specification and a documented small-model reproduction.
3. Publish a baseline run with loss traces, fixed-prompt samples and compute details.
4. Add controlled sampling comparisons and document failures alongside results.
5. Continue the [reasoning-model experiments](reasoning_model/): longer GRPO runs, compared with the baseline on MATH-500.

[Mohit Kataria on LinkedIn](https://www.linkedin.com/in/mohit-k-5241bb99/)
