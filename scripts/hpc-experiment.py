import time
import torch

device = "cuda"#"cuda" if torch.cuda.is_available() else "cpu"
sizes = [8192, 16384, 32768]

print("device =", device)

for n in sizes:
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)

    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.time()
    c = a @ b

    if device == "cuda":
        torch.cuda.synchronize()

    t1 = time.time()
    print(f"size={n} time={t1-t0:.4f}s")

#Results:

#     device = cpu
#     size=1024 time=0.0103s
#     size=2048 time=0.0231s
#     size=4096 time=0.1473s
#     size=8192 time=1.0974s

#     device = cuda
#     size=1024 time=0.0666s
#     size=2048 time=0.0020s
#     size=4096 time=0.0120s
#     size=8192 time=0.0797s