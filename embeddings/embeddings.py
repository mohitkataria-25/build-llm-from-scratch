import tiktoken
import torch
import os
from torch.utils.data import DataLoader, Dataset


class GPTDatasetv1:

    def __init__(self, txt, tokenizer, max_length, stride):
        
        self.input_ids = []
        self.target_ids = []

        #tokenize entire text
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        #use sliding window to chunk the book into overlapping sequences of max length
        for i in range(0, len(token_ids)-max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length +  1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
        
    def __len__(self):
        return len(self.input_ids)
        
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]

def create_dataloader_v1(txt, batch_size, max_length, stride, shuffle = True, drop_last = True, num_worker=0):

    tokenizer = tiktoken.get_encoding('gpt2')

    dataset = GPTDatasetv1(txt=txt, tokenizer=tokenizer, max_length=max_length, stride=stride)

    dataloader = DataLoader(dataset=dataset, shuffle=shuffle, batch_size=batch_size, drop_last=drop_last, num_workers=num_worker)

    return dataloader

curr_dir = os.getcwd()

with open(os.path.join(curr_dir, "embeddings/the-verdict.txt"), 'r', encoding='utf-8') as f:

    txt = f.read()

vocab_size = 50257
output_dim = 256
context_length = 1024

token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)

batch_size = 8
max_length = 4
dataloader = create_dataloader_v1(txt=txt, batch_size=batch_size, max_length=max_length, stride=max_length)

for batch in dataloader:

    x, y = batch

    token_embeddings = token_embedding_layer(x)
    
    # Create position indices (0, 1, 2, ..., max_length-1)
    seq_length = x.shape[1]
    pos_indices = torch.arange(seq_length).unsqueeze(0).expand(x.shape[0], -1)
    pos_embeddings = pos_embedding_layer(pos_indices)

    input_embeddings = token_embeddings + pos_embeddings

    break

print(input_embeddings.shape)