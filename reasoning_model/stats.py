import warnings
import torch


def generate_stats(output_token_ids, tokenizer, start_time, end_time):
    total_time = end_time - start_time
    print(f"\n\nTime: {total_time:.2f} sec")
    print(f"{int(output_token_ids.numel() / total_time)}")

    device_type = output_token_ids.device.type

    if device_type == "cuda":
        backend = torch.cuda
        if backend.is_available():
            backend.synchronize()
            max_mem_gb = backend.max_memory_allocated() / (1024 ** 3)
            print(f"Max CUDA memory allocated: {max_mem_gb:.2f} GB")
            backend.reset_peak_memory_stats()

    elif device_type == "xpu":
        backend = getattr(torch, "xpu", None)
        if backend is not None and backend.is_available():
            backend.synchronize()
            max_mem_gb = backend.max_memory_allocated() / (1024 ** 3)
            print(f"Max XPU memory allocated: {max_mem_gb:.2f} GB")
            backend.reset_peak_memory_stats()

    elif device_type == "mps":
        backend = getattr(torch, "mps", None)
        if backend is not None and backend.is_available():
            if hasattr(backend, "synchronize"):
                backend.synchronize()

            current_memory = getattr(backend, "current_allocated_memory", None)
            if current_memory is not None:
                mem_gb = current_memory() / (1024 ** 3)
                print(f"Current MPS memory allocated: {mem_gb:.2f} GB")

            reset_peak = getattr(backend, "reset_peak_memory_stats", None)
            if reset_peak is not None:
                reset_peak()

    elif device_type == "cpu":
        print("Memory stats: CPU backend (no accelerator peak memory tracked)")

    else:
        warnings.warn(f"Unsupported accelerator device type: {device_type}")

import time


# Helper function to calculate remaining time
def eta_progress_message(
    processed,
    total,
    start_time,
    show_eta=False,
    label="Progress",
):
    progress = f"{label}: {processed}/{total}"
    pad_width = len(f"{label}: {total}/{total} | ETA: 00h 00m 00s")
    if not show_eta or processed <= 0:
        return progress.ljust(pad_width)

    elapsed = time.time() - start_time
    if elapsed <= 0:
        return progress.ljust(pad_width)

    remaining = max(total - processed, 0)

    if processed:
        avg_time = elapsed / processed
        eta_seconds = avg_time * remaining
    else:
        eta_seconds = 0

    eta_seconds = max(int(round(eta_seconds)), 0)
    minutes, rem_seconds = divmod(eta_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        eta = f"{hours}h {minutes:02d}m {rem_seconds:02d}s"
    elif minutes:
        eta = f"{minutes:02d}m {rem_seconds:02d}s"
    else:
        eta = f"{rem_seconds:02d}s"

    message = f"{progress} | ETA: {eta}"
    return message.ljust(pad_width)

