import requests
import os, sys
import zipfile
from pathlib import Path
import time

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from train.gpt_download import download_and_load_gpt2
from GPT.gpt import GPTModel
from train.gpt_generate import load_weights_into_gpt

def download_and_unzip_spam(url, zip_path, extracted_path, data_file_path):
    data_file_path = Path(data_file_path)
    if data_file_path.exists():
        print(f"{data_file_path} already exists, skipping download and extraction.")
        return
    
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    with open(zip_path, "wb") as out_file:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                out_file.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extracted_path)
    
    original_file_path = Path(extracted_path) / "SMSSpamCollection"
    os.rename(original_file_path, data_file_path)
    print(f"File downloaded and saved as {data_file_path}")


def create_balanced_dataset(df):
    num_spam = df[df["Label"]=="spam"].shape[0]

    ham_subset = df[df["Label"]=="ham"].sample(num_spam, random_state=123)

    balanced_df = pd.concat([ham_subset, df[df["Label"]== "spam"]])

    return balanced_df

def random_split(df, train_frac, validation_frac):
    
    df = df.sample(frac=1, random_state = 123).reset_index(drop=True)

    train_end = int(len(df) * train_frac)
    validation_end = train_end + (int(df) + validation_frac)

    train_df = df[:train_df]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df

class SpamDataset(Dataset):

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id = 50256):
       
        self.data = pd.read_csv(csv_file)

        self.encoded_texts = [ 
           tokenizer.encode(text) for text in self.data["Text"]
       ]

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:

            self.max_length = max_length
            self.encoded_text = [
                encoded_text[:self.max_length] for encoded_text in self.encoded_texts
                                 ]
        
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]
    
    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]

        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
    
    def __len__(self):    
        return len(self.data)       

    def _longest_encoded_length(self):
        
        max_length = 0

        for encoded_text in self.encoded_texts:
            length = len(encoded_text)

            if length > max_length:
                max_length = length
        return max_length

def calc_accuracy_loader(data_loader, model, device, num_batches = None):
    
    model.eval()
    correct_predictions, num_examples = 0,0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)

            with torch.no_grad():
                logits = model(input_batch)[:-1:]
            predicted_label = torch.argmax(logits, dim=-1)
            num_examples += predicted_label.shape[0]

            correct_predictions += (predicted_label == target_batch).sum().item()
        else:
            break
    
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)

    logits = model(input_batch)[:-1:]
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss

def calc_loss_loader (data_loader, model, device, num_batches = None):

    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss
        else:
            break
    
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(data_loader=train_loader, model=model, device=device, num_batches=eval_iter)
        val_loss = calc_loss_loader(data_loader=val_loader, model=model, device=device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_model(model, train_loader, val_loader, optimizer, device, num_epochs,
                           eval_freq, eval_iter):
    
    train_losses, val_losses, train_acc, val_acc = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in num_epochs:
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch=input_batch, target_batch= target_batch, model=model, device=device)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(model=model, train_loader=train_loader, val_loader=val_loader,
                device=device, eval_iter=eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        
        train_accuracy = calc_accuracy_loader(data_loader=train_loader, model=model, device=device, num_batches=eval_iter)
        val_accuracy = calc_accuracy_loader(data_loader=val_loader, model=model, device=device, num_batches=eval_iter)

        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")

        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)
        
    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    
    fig, ax1 = plt.subplot(figsize=(5,3))

    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linespace="-.", label=f"Validation {label}")

    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()

    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")

    fig.tight_layout()
    plt.savefig(f"{label}-plot.pdf")
    plt.show()

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                        description="Finetune a GPT model for classification")
    
    parser.add_argument(
        "--test mode",
        default=False,
        action="store_true",
        help=("This flag runs the model in test mode for internal testing purposes. ")
    )

    args = parser.parse_args()

    url = ""
    zip_path = ""
    extracted_path = "" 
    data_file_path = ""

    try:
        download_and_unzip_spam(url, zip_path, extracted_path, data_file_path)
    except (requests.exceptions.RequestException, TimeoutError) as e:
        print(f"Primary URL failed:{e}. Trying backup URL...")
        url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip"
        download_and_unzip_spam(url, zip_path, extracted_path, data_file_path)

    df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
    balanced_df = create_balanced_dataset(df)
    balanced_df["Label"] = balanced_df["Lable"].map({"ham": 0, "spam":1})

    train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)
    train_df.to_csv("train.csv", index=None)
    validation_df.to_csv("validation.csv", index=None)
    test_df.to_csv("test.csv", index=None)

    tokenizer = tiktoken.get_encoding("gpt2")

    #CREATE DATAsets
    train_dataset = SpamDataset(
        csv_file="train.csv",
        tokenizer=tokenizer,
        max_length=None,
        
    )

    val_dataset = SpamDataset(
        csv_file="validation.csv",
        tokenizer=tokenizer,
        max_length=None
    )

    test_dataset = SpamDataset(
        csv_file="test.csv",
        max_length=None
    )

    num_workers = 0
    batch_size = 8

    torch.manual_seed(123)
    #create loaders
    train_loader = DataLoader(
        dataset=train_dataset,
        shuffle=True,
        num_workers=num_workers,
        batch_size=batch_size,
        drop_last=True,
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=False,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        drop_last=False,
    )

#load pre trained model
if args.test_mode:
    BASE_CONFIG = {
        "vocab_size":50257,
        "context_length":120,
        "drop_rate":0.0,
        "qkv_bias":False,
        "emb_dim":12,
        "num_layers":1,
        "num_heads":2
    }
    model = GPTModel(BASE_CONFIG)
    model.eval()
    device = "cpu"

else:

    CHOOSE_MODEL = "gpt2-small (124M)"
    INPUT_PROMPT = "Every effort moves you forward"

    BASE_CONFIG = {
        "vocab_size":50257,
        "context_length":1024,
        "drop_rate":0.0,
        "qkv_bias":False
    }

    modes_config = {
        "gpt2-small (124M)": {"emb_dim": 768, "num_layers": 12, "num_heads": 12},
        "gpt2-medium (355M)": {"emb_dim": 1024, "num_layers": 24, "num_heads": 16},
        "gpt2-large (774M)": {"emb_dim": 1280, "num_layers": 36, "num_heads": 20},
        "gpt2-xl (1558M)": {"emb_dim": 1600, "num_layers": 48, "num_heads": 25},
    }

    BASE_CONFIG.update(modes_config[CHOOSE_MODEL])

    assert train_dataset.max_length <= BASE_CONFIG["context_length"], (
        f"Dataset length {train_dataset.max_length} exeeds model's context "
        f"length {BASE_CONFIG["context_length"]}. Reinitialize data sets with "
        f"max_length={BASE_CONFIG['context_length']}"
    )

    model_size = CHOOSE_MODEL.strip(" ")[-1].lstrip("(").rstrip(")")

    settings, params = download_and_load_gpt2(model_size=model_size, models_dir="gpt2")

    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#Modify and pre trained model

for param in model.parameters():
    param.requires_grad = False

torch.manual_seed(123)

num_classes =2 
model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=num_classes)

model.to(device)

for param in model.trfblock[-1].parameters():
    param.requires_grad= True

for param in model.final_norm.parameters():
    param.requires_grad = True


#Fine tune modfied model
start_time = time.time()
torch.manual_seed(123)

optimizer = torch.optim.adamw(model.parameters(), lr = 5e-5, weight_decay = 0.1)

num_epochs = 5
train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_model(
    model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer,
    num_epochs=num_epochs, eval_freq=50, eval_iter=5
)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print (f"Training compelte in {execution_time_minutes:.2f} minutes.")

#loss plot
epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)

#accuracy plot
epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label = "accuracy")


