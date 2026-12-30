import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from embeddings.embeddings import input_embeddings, context_length, max_length, output_dim

class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, num_heads, dropout, qkv_bias = False):

        super().__init__()
        assert d_out % num_heads == 0

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.w_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.w_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.w_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    
    def forward(self, x):

        b, num_tokens, d_in = x.shape

        keys = self.w_key(x)
        query = self.w_query(x)
        value = self.w_value(x)

        #Reshape and transpose: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        query = query.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        #Compute scaled dot product attention with casual maske
        #calculate attantion scores
        attn_scores = query @ keys.transpose(2,3)

        #create masked tensor and use it to apply to the attention score 
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores = attn_scores.masked_fill(mask_bool, -torch.inf)

        #normalize attention scores and calculate attention weigts 
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)

        #apply dropout to the attention weights
        attn_weights = self.dropout(attn_weights)

        #calculate single context vectors
        #Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ value).transpose(1,2)

        #combine mutiple heads, where self.d_out = self.num_heads * num_heads
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


torch.manual_seed(123)
d_in = output_dim
d_out = d_in

mha = MultiHeadAttention(d_in=d_in, d_out=d_out, context_length=context_length, num_heads=2, dropout=0.0)

batch = input_embeddings
context_vecs = mha(batch)

print("context_vecs.shape: ", context_vecs.shape)


