# Build LLM From Scratch

A hands-on PyTorch project where I implemented the core building blocks of a GPT-style large language model from scratch, including embeddings, self-attention, transformer blocks, training, text generation, and finetuning workflows.

This project was built as part of my deeper study of how LLMs work internally, moving beyond just using pretrained models to understanding how they are constructed and trained.

---

## Project Overview

This repository contains a step-by-step implementation of a GPT-style language model pipeline, covering:

- token and positional embeddings
- multi-head self-attention
- transformer blocks
- GPT-style model architecture
- autoregressive text generation
- training on text data
- GPT-2 checkpoint download/loading utilities
- finetuning experiments
- evaluation workflow

The goal of this project is not to build a production-grade LLM framework, but to develop practical intuition for transformer internals through direct implementation.

---

## Attribution

This project is based on my step-by-step implementation and study of the concepts from Sebastian Raschka’s **Build a Large Language Model (From Scratch)**.

I wrote and organized this code myself as part of a hands-on learning exercise, and I am using this repository to document my implementation, understanding, and future extensions on top of that foundation.

---

## Why I Built This

I wanted to understand LLMs at the implementation level rather than only interacting with high-level APIs and pretrained models.

This project helped me study:

- how token embeddings and positional embeddings work together
- how masked self-attention powers autoregressive generation
- how transformer blocks are structured
- how next-token prediction training works
- how finetuning changes model behavior
- how sampling strategies affect generation quality

---

## Repository Structure

```bash
BUILDLLMFROMSCRATCH/
├── embeddings/
├── GPT/
├── gpt2/
├── multiAttention/
├── tf-env/
├── train/
│   ├── __pycache__/
│   ├── gpt_download.py
│   ├── gpt_generate.py
│   └── gpt_train.py
├── tuning/
│   ├── gpt_class_finetuning.py
│   ├── gpt_instruction_finetuning.py
│   └── ollama_evaluate.py
├── instruction-data.json
├── loss.pdf
├── model.pth
└── the-verdict.txt