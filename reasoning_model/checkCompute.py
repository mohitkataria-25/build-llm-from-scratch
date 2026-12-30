import torch

def get_device():
    print (f"PyTorch version {torch.__version__}")

    if torch.cuda.is_available():
        
        print(f"CUDA/ROCm GPU: {torch.cuda.get_device_name(0)}")
        device = torch.device(torch.device("cuda"))

    elif torch.xpu.is_available():
        print (f"intel GPU: {torch.xpu.get_device_name(0)}")
        device = torch.device("xpu")
        
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print ("Apple Silicon GPU")

    else:
        device = torch.device("cpu")
        print("CPU Only")

    return device