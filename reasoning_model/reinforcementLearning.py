from reasoning_from_scratch.qwen3 import KVCache
from reasoning_from_scratch.ch04 import top_p_filter
from answerEvaluator import extract_final_candidate, grade_answer
from loadEvalDataset import load_math_train
from checkCompute import get_device
from prompting import render_prompt, render_prompt_with_think_tokens
from loadModel import load_model_and_tokenizer
from pathlib import Path

import argparse
import json
import torch
import time
import copy

@torch.no_grad()
def sample_responses(
        model,
        tokenizer,
        prompt,
        device,
        max_new_tokens=2048,
        temperature=0.8,
        top_p=0.9
):

    input_ids = torch.tensor(
        tokenizer.encode(prompt),
        device=device
    )

    cache = KVCache(n_layers=model.cfg["n_layers"])
    model.reset_kv_cache()
    logits = model(input_ids.unsqueeze(0), cache=cache)[:, -1]
    generated = []

    for _ in range(max_new_tokens):

        if temperature and temperature != 1.0:
            logits = logits/temperature

        probas = torch.softmax(logits, dim=-1)
        probas = top_p_filter(probas=probas, top_p=top_p)

        next_token = torch.multinomial(
            probas.cpu(), num_samples=1
        ).to(device)

        token_id = next_token.item()
        generated.append(token_id)

        if (tokenizer.eos_token_id is not None and tokenizer.eos_token_id == token_id):
            break

        logits = model(next_token, cache=cache)[:, -1]

    full_token_ids = torch.cat([input_ids,
        torch.tensor(generated, device=device, dtype=input_ids.dtype),
        ]        
    )

    return full_token_ids, input_ids.numel(), tokenizer.decode(generated)

def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(
        text=answer_text, fallback="none"
    )

    if not extracted:
        return 0.0

    correct = grade_answer(extracted, ground_truth)

    return float(correct)

def reward_format(token_ids, prompt_len, start_think_id = 151667, end_think_id=151668):

    try:
        gen = token_ids[prompt_len:].tolist()
        return float(
            gen.index(start_think_id)< gen.index(end_think_id)
        )
    except ValueError:
        return 0.0





def advantage_rlvr(rollout_rewards, device):
    rewards = torch.tensor(rollout_rewards, device=device)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    print ("REWARDS:", rewards)
    print("ADVANTAGES:", advantages)

    return advantages

def avg_logprobs_score(model, tokenizer, prompt, answer, device="cpu", ):

    prompt_ids = tokenizer.encode(prompt)
    answer_ids = tokenizer.encode(answer)

    full_text_ids = torch.tensor(prompt_ids + answer_ids, device=device)

    logits = model(full_text_ids.unsqueeze(0)).squeeze(0)
    logprobas = torch.log_softmax(logits, dim=-1)

    start = len(prompt_ids) - 1
    end = full_text_ids.shape[0] - 1

    t_idx = torch.arange(start=start, end=end, device=device)
    next_tokens = full_text_ids[start + 1: end + 1]
    next_tokens_logprobs = logprobas[t_idx, next_tokens]

    return torch.mean(next_tokens_logprobs).item()

def sequence_logprobs(model, token_ids, prompt_len):

    logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)    

    selected = logprobs[:-1].gather(
        1, token_ids[1:].unsqueeze(-1)
    ).squeeze(-1)
    return torch.sum(selected[prompt_len-1:])

def sequence_log_probs_and_entropy(model, tokeni_ids, prompt_len):

    logits = model(tokeni_ids.unsqueeze(0)).squeeze(0).float()
    logprobs = torch.log_softmax(logits, dim=-1)

    targets = tokeni_ids[1:]
    selected = logprobs[:-1].gather(1, targets.unsqueeze(-1)).squeeze(-1)

    selected_answer_logprobs = selected[prompt_len-1:]
    logprob_all_steps = torch.sum(selected_answer_logprobs)

    all_answer_logprobs = logprobs[:-1][prompt_len-1:]

    if all_answer_logprobs.numel() == 0:
        entropy_all_steps = logprob_all_steps.new_tensor(0.0)
    else:
        all_answer_probs = torch.exp(all_answer_logprobs)
        plogp = all_answer_probs * all_answer_logprobs
        step_entropy = -torch.sum(plogp, dim=-1)
        entropy_all_steps = torch.mean(step_entropy)

    return logprob_all_steps, entropy_all_steps


def compute_grpo_loss(
        model,
        tokenizer,
        example,
        device,
        num_rollouts = 2,
        temperature=0.8,
        top_p = 0.7,
        max_new_tokens= 256,
):
    assert num_rollouts >= 2
    roll_logps, roll_rewards, samples = [], [], []
    prompt = render_prompt(prompt=example["problem"])
    was_training = model.training
    model.eval()
    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_responses(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )

        reward = reward_rlvr(answer_text=text, ground_truth=example["answer"])
        #logp = sequence_logprobs(model=model, token_ids=token_ids, prompt_len=prompt_len)
        logp, entropy = sequence_log_probs_and_entropy(model=model, tokeni_ids=token_ids, prompt_len=prompt_len)
        roll_logps.append(logp)
        roll_rewards.append(reward)
        samples.append({
            "text": text,
            "reward":reward,
            "gen_len":token_ids.numel() - prompt_len
        })

    if was_training:
        model.train()

    rewards = torch.tensor(roll_rewards, device=device)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    logprobs = torch.stack(roll_logps)

    pg_loss = -(advantages.detach() * logprobs).mean()
    loss = pg_loss

    return{
        "loss":loss.item(),
        "pg_loss":pg_loss.item(),
        "rewards":rewards,
        "advantages":advantages,
        "samples":samples,
        "loss_tensor": loss,
    }

def compute_grpo_kl_coeff(
        model,
        ref_model,
        example,
        device,
        tokenizer,
        kl_coeff=0.02,
        num_rollouts=2,
        temperature=0.9,
        top_p=0.7,
        max_new_tokens=256
):
    assert num_rollouts >= 2
    format_reward_weight = 1.0
    roll_reward, roll_ref_logps, roll_logps, samples = [],[],[],[]

    #prompt = render_prompt(prompt=example["problem"])
    prompt = render_prompt_with_think_tokens(example["problem"])
    was_training = model.training
    model.eval()

    for _ in range(num_rollouts):
        token_ids, prompt_len, text = sample_responses(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )

        rlvr_reward = reward_rlvr(answer_text=text, ground_truth=example["answer"])
        format_reward = reward_format(token_ids=token_ids, prompt_len=prompt_len)
        total_reward = rlvr_reward + format_reward_weight * format_reward
        logp, entropy = sequence_log_probs_and_entropy(model=model,
                                                       tokeni_ids=token_ids,
                                                       prompt_len=prompt_len)
        roll_reward.append(total_reward)
        roll_logps.append(logp)
        samples.append({
            "text":text,
            "reward":total_reward,
            "gen_len":token_ids.numel() - prompt_len
        })

        if kl_coeff:
            with torch.no_grad():
                ref_logp = sequence_logprobs(
                    model=ref_model, token_ids=token_ids, prompt_len=prompt_len
                )
        else:
            ref_logp = None

        roll_ref_logps.append(ref_logp)

    if was_training:
        model.train()

    rewards = torch.tensor(roll_reward, device=device)
    advantages = (rewards-rewards.mean()) / (rewards.std() + 1e-4)

    logps = torch.stack(roll_logps)
    if kl_coeff:
        ref_logps = torch.stack(roll_ref_logps).detach()

    pg_loss = -(advantages.detach() * logps).mean()

    if kl_coeff:
        kl_loss = kl_coeff * torch.mean(logps - ref_logps)
    else:
        kl_loss = torch.tensor(0.0, device=logps.device)

    loss = kl_loss + pg_loss

    return {
        "loss": loss.item(),
        "pg_loss": pg_loss.item(),
        "kl_loss": kl_loss.item(),
        "rewards": rewards,
        "advantages": advantages,
        "loss_tensor":loss,
        "samples":samples
    } 
    

def train_rlvr_loop(
        model,
        tokenizer,
        math_data,
        device,
        kl_coeff = 0.02,
        steps=None,
        num_rollouts = 2,
        temperature = 0.8,
        top_p=0.7,
        lr = 1e-5,
        checkpoint_every=50,
        check_point_dir=".",
        csv_log_path=None,
        max_new_tokens=256,
        run_config=None,
):
    if steps is None:
        steps = len(math_data)

    optimizer = torch.optim.AdamW(params=model.parameters(),lr=lr)
    model.train()
    current_step=0

    # Frozen copy of the starting model. Copy it once: a fresh copy every step
    # would equal the current model, so the KL term would always be zero.
    # kl_coeff = 0.0 turns the KL term off.
    if kl_coeff:
        ref_model = copy.deepcopy(model).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
    else:
        ref_model = None

    if csv_log_path is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_log_path = f"train_rlvr_grpo_metrics_{timestamp}.csv"
    csv_log_path = Path(csv_log_path)

    # Save the settings beside the log, so every run can be repeated.
    csv_log_path.with_suffix(".config.json").write_text(json.dumps({
        **(run_config or {}),
        "steps": steps, "num_rollouts": num_rollouts, "max_new_tokens": max_new_tokens,
        "temperature": temperature, "top_p": top_p, "lr": lr, "kl_coeff": kl_coeff,
        "device": str(device), "torch_version": torch.__version__,
    }, indent=2) + "\n", encoding="utf-8")

    try:

        for step in range(steps):

            optimizer.zero_grad()

            current_step = current_step + 1
            example = math_data[step % len(math_data)]
            #grpo_results = compute_grpo_loss(
            grpo_results = compute_grpo_kl_coeff(
                model=model,
                ref_model=ref_model, 
                tokenizer=tokenizer,
                example=example,
                device=device,
                num_rollouts=num_rollouts,
                temperature=temperature,
                top_p=top_p,
                kl_coeff=kl_coeff,
                max_new_tokens=max_new_tokens
            )

            grpo_results["loss_tensor"].backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) 

            optimizer.step()

            reward_avg = grpo_results["rewards"].mean().item()

            step_tokens = sum(
                sample["gen_len"] for sample in grpo_results["samples"]
            )

            avg_response_len = (
                step_tokens / len(grpo_results["samples"]) if grpo_results["samples"] else 0.0
            )

            append_csv_metrics(
                csv_log_path=csv_log_path, step_idx=current_step, total_steps=steps,
                loss=grpo_results["loss"], reward_avg=reward_avg, avg_response_len=avg_response_len
            )

            print(
                f"[Step {current_step}/{steps}] "
                f"loss={grpo_results['loss']:.4f} "
                f"reward_avg={reward_avg:.3f} "
                f"avg_resp_len={avg_response_len:.1f}"
            )

            if checkpoint_every and current_step % checkpoint_every == 0:
                ckpt_path = save_checkpoint(
                    model=model,
                    checkpoint_dir=check_point_dir,
                    step=current_step
                )

                print(f"Checkpoint saved to {ckpt_path}")

    except KeyboardInterrupt:
        ckpt_path = save_checkpoint(
                            model=model,
                            checkpoint_dir=check_point_dir,
                            step=current_step,
                            suffix="interrupt"
                        )
        print (f"Saved checkpoint to {ckpt_path}")
    return model

def save_checkpoint(model, checkpoint_dir, step, suffix=""):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True, parents=True)
    suffix = f"{suffix}" if suffix else ""

    ckpt_path = (
        checkpoint_dir / f"qwen-0.6B-rlvr-grpo-step{step:05d}{suffix}.pth"
    )
    torch.save(model.state_dict(), ckpt_path)
    return ckpt_path

def append_csv_metrics(csv_log_path, step_idx, total_steps, loss, reward_avg, avg_response_len):
    if not csv_log_path.exists():
        csv_log_path.write_text("step,total_steps,loss,reward_avg,avg_response_len\n",
        encoding="utf-8"
        )
    with csv_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{step_idx},{total_steps},{loss:.6f},{reward_avg},"
            f"{avg_response_len}\n"
        )


def load_config(path):
    """Read a run configuration and reject settings the loop does not know."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"seed", "which_model", "steps", "num_rollouts", "max_new_tokens",
                "temperature", "top_p", "lr", "kl_coeff", "checkpoint_every"}
    if set(config) != required:
        raise ValueError(f"{path}: missing {sorted(required - set(config))}, unknown {sorted(set(config) - required)}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train with GRPO from a saved configuration.")
    parser.add_argument("--config", default=Path(__file__).parent / "configs" / "grpo_baseline.json")
    args = parser.parse_args()
    config = load_config(args.config)

    torch.manual_seed(config["seed"])

    device = get_device()
    model, tokenizer = load_model_and_tokenizer(which_model=config["which_model"], device=device, use_compile=False)
    math_train = load_math_train()  # never MATH-500: that is the test set
    loop_settings = {k: v for k, v in config.items() if k not in ("seed", "which_model")}
    train_rlvr_loop(
            model=model,
            tokenizer=tokenizer,
            math_data=math_train,
            device=device,
            check_point_dir=".",
            run_config={"seed": config["seed"], "which_model": config["which_model"], "data": "MATH train (12,000 problems)"},
            **loop_settings
        )
