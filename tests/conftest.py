"""Let the model code be imported without its demo data.

embeddings/embeddings.py downloads the GPT-2 vocabulary and builds a data loader when
imported, and multiAttention.py runs a demo on the result. These tests only need the
classes, so they replace that module with a small random batch.
"""
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

demo = types.ModuleType("embeddings.embeddings")
demo.input_embeddings = torch.rand(2, 4, 8)
demo.context_length = 4
demo.max_length = 4
demo.output_dim = 8
sys.modules["embeddings.embeddings"] = demo
