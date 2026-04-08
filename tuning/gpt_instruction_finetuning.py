from functools import partial
from importlib.metadata import version
import json
import os, sys
import re
import json
import time
import matplotlib.pyplot as plt
import requests
import tensorflow as tf
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

#Import code from other modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from GPT.gpt import GPTModel
from train.gpt_download import download_and_load_gpt2
from train.gpt_generate import load_weights_into_gpt, text_to_token_ids, token_ids_to_text, generate
from train.gpt_train import train_model_simple, calc_loss_loader


class InstructionDataset(Dataset):
    
    def __init__(self, data, tokenizer):
        
        self.data = data
        self.encoded_texts = []

        for entry in data:

            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n {entry['output']}"
            full_text = instruction_plus_input + response_text

            self.encoded_texts.append(
                tokenizer.encode(full_text)
            )
    def __getitem__(self, index):
        return self.encoded_texts[index]
    
    def __len__(self):
        return len(self.data)

def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, device="cpu",allowed_max_length=None):
    
    #Find longest sequence in the batch
    batch_max_length = max( len(item)+1 for item in batch)

    # Pad and prepare input and targets
    input_ids, target_ids = [], []

    for item in batch:
        new_item = item.copy()
        #Add an end of sequence token
        new_item += [pad_token_id]
        #Pad sequences to max_length
        paded = new_item + [pad_token_id] *(batch_max_length - len (new_item))
        inputs = torch.tensor(paded[:-1])
        targets = torch.tensor(paded[1:])

        #New replace all but the first padding tokens in targets by ignore_index
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel > 1:
            targets[indices[1:]] = ignore_index
        
        #Truncate to maximum sequence length
        if allowed_max_length is not None:

            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        
        input_ids.append(input_ids)
        target_ids.append(target_ids)

    #Convert input and target to tensors and load to device

    inputs_tensor = torch.stack(input_ids).to(device)
    targets_tensor = torch.stack(target_ids).to(device)

    return inputs_tensor, targets_tensor


def download_and_load_file(file_path, url):
    
    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    
    return data

def format_input(entry):
    
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropiately compelte the request."
        f"\n\n### Instructions:\n{entry['instruction']}"
    )

    input_text = f"\n\n### Input:\n {entry['input']}"

    return instruction_text + input_text
    

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    
    fig, ax1 = plt.subplot(figsize=(12, 6))

    #plot train and validation losses against epochs
    ax1.plot(epochs_seen, train_losses, label="Training Loss")
    ax1.plot(epochs_seen, val_losses, linestyle ="-.", label="Validation Loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    plot_name = "loss-plot-standalone.pdf"
    print(f"plot saves as {plot_name}")
    plt.savefig(plot_name)


def main(test_mode=False):
    #download and prepare dataset
    file_path = "instruction-data.json"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
    data = download_and_load_file(file_path, url)

    #assign and split dataset in train, validate and test dataset
    train_index = int(len(data) * 0.85)
    val_index = int(len(data) * 0.1)

    train_data = data[:train_index]
    val_data = data[train_index: train_index + val_index]
    test_data = data[train_index + val_index:]

    if test_mode:
        train_data = train_data[:10]
        val_data = val_data[:10]
        test_data = test_data[:10]

    print("Training set length:", len(train_data))
    print("Validation set length:", len(val_data))
    print("Testing set length:", len(test_data))

    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: ", device)
    print(50*" ")

    customized_collate_fn = partial(custom_collate_fn, device=device, allowed_max_length=1024)
    
    num_workers = 0
    batch_size=8

    torch.manual_seed(123)

    train_dataset = InstructionDataset(train_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True, 
        num_workers=num_workers
    )

    val_dataset = InstructionDataset(val_data, tokenizer)
    validation_loader = DataLoader(
        val_dataset,
        collate_fn=customized_collate_fn,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers
    )

    #Load pretrained model

    #Small GPT model for testing purposes
    if args.test_mode:
        BASE_CONFIG = {
            "vocab_size":50257,
            "context_length":120,
            "drop_rate":0.0,
            "qkv_bias": False,
            "emb_dim":12,
            "num_layers":1,
            "num_heads":2
        }

        model = GPTModel(BASE_CONFIG)
        model.eval()
        device = "cpu",
        CHOOSE_MODEL = "Small test model"
    
    else:
        BASE_CONFIG = {
            "vocab_size":50257,
            "context_length":120,
            "drop_rate":0.0,
            "qkv_bias": True
        }

        model_configs = {
            "gpt2-small (124M)": {"emb_dim": 768, "num_layers": 12, "num_heads": 12},
            "gpt2-medium (355M)": {"emb_dim": 1024, "num_layers": 24, "num_heads": 16},
            "gpt2-large (774M)": {"emb_dim": 1280, "num_layers": 36, "num_heads": 20},
            "gpt2-xl (1558M)": {"emb_dim": 1600, "num_layers": 48, "num_heads": 25},
        }

        CHOOSE_MODEL = "gpt2-medium (355M)"

        BASE_CONFIG.update(model_configs[CHOOSE_MODEL])

        model_size = CHOOSE_MODEL.split(" ")[-1].lstrip("(").rstrip(")")

        setting, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

        model = GPTModel(BASE_CONFIG)
        load_weights_into_gpt(model, params)
        model.eval()
        model.to(device)
        print("Loaded model:", CHOOSE_MODEL)
        print(50*"-")
    
    #Finetuning the model
    print("Intial Losses")
    with torch.no_grad():
        train_loss = calc_loss_loader(data_loader=train_loader, model=model, device=device, num_batches=5)
        val_loss = calc_loss_loader(data_loader=validation_loader, model=model, device=device, num_batches=5)

    print("   Training loss:", train_loss)
    print("   Validation loss:", val_loss)

    start_time = time.time()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005, weight_decay=0.1)

    num_epochs = 2

    torch.manual_seed(123)

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model, train_loader=train_loader, val_loader=validation_loader, optimizer=optimizer, 
        device=device, num_epochs=num_epochs, eval_freq=5, eval_iter=5,
        start_context=format_input(val_data[0]), toekenizer=tokenizer
    )

    end_time = time.time()

    execution_time_minutes = (end_time - start_time) / 60

    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
    print(50*"-")

    #saving results
    print("Generating responses")
    for i, entry in tqdm (enumerate(test_data), total=len(test_data)):

        input_text = format_input(entry)

        token_ids = generate(
            model=model,
            idx=text_to_token_ids,
            max_new_tokens=256,
            context_size=BASE_CONFIG['context_length'],
            eos_id=50256
        )

        generated_text = token_ids_to_text(token_ids=token_ids, tokenizer=tokenizer)

        response_text = generated_text[len(input_text):].replace("### Response:", "").strip()

        test_data[i]["model_response"] = response_text
    
    test_data_path = "instruction-data-with-standalone.json"
    
    with open(test_data_path, "w") as file:
        json.dump(test_data, file, indent=4)
    print(f"Model save as {test_data_path}")

    file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL) }-sft-standalone.pth"
    torch.save(model.state_dict(), file_name)
    print(f"Model saved as {file_name}")



if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter, 
                                     description="Finetune a GPT model for Personal Assistance")

    parser.add_argument(
        "--test_mode",
        default=False,
        action="store_true",
        help=("This flag runs the mdoie in test mode for internal testing purposes. ")
    )

    args = parser.parse_args()

    main(args.test_mode)