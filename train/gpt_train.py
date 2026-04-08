import os
import matplotlib.pyplot as plt
import torch
import tiktoken
import requests
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from GPT.gpt import generate_new_text, GPTModel
from embeddings.embeddings import create_dataloader_v1


def text_to_token_ids(text, tokenizer):

    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):

    flat = token_ids.squeeze()
    return tokenizer.decode(flat.tolist())

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    if num_batches == 0:
        return float('nan')
    
    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i < num_batches:
            loss = calc_loss_batch(input_batch=input_batch, target_batch=target_batch, model=model, device=device)
            total_loss += loss.item()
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

def generate_and_print_sample(model, tokenizer, device, start_context):

    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(text=start_context, tokenizer=tokenizer)
    with torch.no_grad():
        token_ids = generate_new_text(model=model, idx=encoded, max_new_tokens=50, context_size=context_size)
        decoded_text = token_ids_to_text(token_ids=token_ids, tokenizer=tokenizer)
        print(decoded_text.replace("\n", " "))
    
    model.train()

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, toekenizer):
    
    train_losses, val_losses, track_tokens_seen = [], [], []

    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:

            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch=input_batch, target_batch=target_batch, model=model, device=device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
        

        if global_step % eval_freq == 0:
            train_loss, val_loss = evaluate_model(
                model=model, train_loader=train_loader,
                val_loader=val_loader, device=device, eval_iter=eval_iter
            )
        
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            track_tokens_seen.append(tokens_seen)

            print (f"Ep {epoch+1} (Step {global_step:06d}): "
                   f" Train loss {train_loss:.3f}, Val loss { val_loss:.3f}")

            generate_and_print_sample(
                model=model, tokenizer=toekenizer, device=device, start_context=start_context
            )
    
    return train_losses, val_losses, track_tokens_seen

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):

    fig, ax1 = plt.subplots()

    ax1.plot(epochs_seen, train_losses, label = "Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle = "-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens Seen")

    fig.tight_layout()

def main(gpt_config, settings):
    
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_path ="the-verdict.txt"
    url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

    if not os.path.exists(file_path):
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        text_data = response.text
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(text_data)
    else:
        with open(file_path, "r", encoding="utf-8") as file:
            text_data = file.read()

    
    #Initialize Model
    model = GPTModel(gpt_config)
    model.to(device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    #Set up dataloaders
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=True,
        shuffle=True,
        num_worker=0
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=settings["batch_size"],
        max_length = gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=False,
        shuffle=False,
        num_worker=0
    )

    #Train Model
    tokenizer = tiktoken.get_encoding('gpt2')

    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model, train_loader=train_loader, val_loader=val_loader, optimizer=optimizer,
        device=device, num_epochs=settings["num_epochs"], eval_freq=5, eval_iter= 1,
        start_context="Every effort brings you", toekenizer=tokenizer
    )

    return train_losses, val_losses, tokens_seen, model

if __name__ == "__main__":

    GPT_CONFIG_124 = {
        "vocab_size":50257,
        "context_length":256,
        "emb_dim":768,
        "num_heads":12,
        "num_layers":12,
        "drop_rate":0.1,
        "qkv_bias":False
    }

    OTHER_SETTINGS = {
        "learning_rate":5e-4,
        "num_epochs":10,
        "batch_size":2,
        "weight_decay":0.1
    }

    #Initiate training

    train_losses, val_losses, tokens_seen, model = main(GPT_CONFIG_124, OTHER_SETTINGS)

    #After training

    #plot results

    epochs_tensor =  torch.linspace(0, OTHER_SETTINGS["num_epochs"], len(train_losses))
    plot_losses(epochs_seen=epochs_tensor, tokens_seen=tokens_seen, train_losses=train_losses, val_losses=val_losses)
    plt.savefig("loss.pdf")

    #save and load model

    torch.save(model.state_dict(), "model.pth")
    model = GPTModel(GPT_CONFIG_124)
    model.load_state_dict(torch.load("model.pth", weights_only=True))

    