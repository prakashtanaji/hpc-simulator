import torch

print("torch:", torch.__version__)
print(torch.version.cuda)
print("cuda available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("cuda device count:", torch.cuda.device_count())
    print("VRAM (GB):", torch.cuda.get_device_properties(0).total_memory / 1e9)