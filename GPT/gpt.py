import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multiAttention.multiAttention import MultiHeadAttention

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import tiktoken

class LayerNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.shift = nn.Parameter(torch.zeros(emb_dim))
        self.scale = nn.Parameter(torch.ones(emb_dim))
    
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim =True)
        var = x.var(dim=-1, keepdim = True, unbiased = False)
        norm_x = (x-mean) / torch.sqrt(var+self.eps)
        return self.scale * norm_x + self.shift
    

class GELU (nn.Module):

    def __init__(self):
        super().__init__()
    
    def forward(self, x):

        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * 
            (x + 0.044715 * torch.pow(x, 3))
        ))

class FeedForward(nn.Module):

    def __init__(self, cfg): 
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )
    
    def forward(self, x):

        return self.layers(x)

class TransformerBlock(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.att = MultiHeadAttention(d_in = cfg["emb_dim"],
        d_out = cfg["emb_dim"],
        context_length = cfg["context_length"],
        num_heads = cfg["num_heads"],
        dropout = cfg["drop_rate"],
        qkv_bias = cfg["qkv_bias"])

        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.dropout_shortcut = nn.Dropout(cfg["drop_rate"])
    
    def forward (self, x):

        shortcut = x
        x = self.norm1(x)
        x = self.att(x) #shape = [batch_size, num_token, emb_size]
        x = self.dropout_shortcut(x)

        x = x + shortcut # add the original input back

        shortcut = x

        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout_shortcut(x)
        x = shortcut + x

        return x

class GPTModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trfblock = nn.Sequential(*[TransformerBlock(cfg)  for _ in range(cfg["num_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
    
    def forward (self, in_idx):

        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trfblock(x)
        x = self.final_norm(x)
        logits = self.out_head(x)

        return logits
    
def generate_new_text (model, idx, max_new_tokens, context_size):
    
    for _ in range(max_new_tokens):

        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)
        
        logits = logits[:, -1, :] # [batch, n_tokens, vocab_size] becomes [batch, vocab_size]

        idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1) # batch, n_tokens +1 

    return idx

def main():

    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": 768,
        "num_heads":12,
        "num_layers":12,
        "drop_rate":0.1,
        "qkv_bias": False
    }

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)

    model.eval() #diable dropout

    start_context = "Hello, I am"

    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    print(f"\n{50*'='}\n{22*' '}IN\n{50*'='}")
    print("\nInput text: ", start_context)
    print("Encoded input text: ", encoded)
    print("encoded_tensor.shape: ", encoded_tensor.shape)

    out = generate_new_text(
        model=model,
        idx=encoded_tensor,
        max_new_tokens=10,
        context_size=GPT_CONFIG_124M["context_length"]
    )

    decoded_text = tokenizer.decode(out.squeeze(0).tolist())

    print(f"\n\n{50*'='}\n{22*' '}OUT\n{50*'='}")
    print("\nOutput:", out)
    print("\nOutput length:", len(out[0]))
    print("\nOutput text:", decoded_text)

if __name__ == "__main__":
    main()


        
