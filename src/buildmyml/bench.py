"""同一個模型、同一批假資料，在每個可用的 device 上量每秒幾列：GPU 什麼時候開始划算。"""
import time


def bench(rows=100_000, width=64, steps=50):
    from . import cap_mps_memory
    cap_mps_memory()
    import torch
    import torch.nn.functional as F
    from .ladder import build
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + \
              (["cuda"] if torch.cuda.is_available() else [])
    print(f"假資料 {rows:,} 列 × {width} 個數字，整批訓練 {steps} 步（前 5 步暖機不算）")
    print("| 模型 | " + " | ".join(devices) + " |")
    print("|---|" + "---|" * len(devices))
    g = torch.Generator().manual_seed(0)
    X = torch.randn(rows, width, generator=g)
    y = (X[:, 0] > 0).float()
    for name, hidden in [("線性模型", ()), ("MLP 16", (16,)), ("MLP 512×2", (512, 512))]:
        cells = []
        for dev in devices:
            torch.manual_seed(0)
            model = build(width, hidden, 1).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            Xd, yd = X.to(dev), y.to(dev)
            sync = torch.mps.synchronize if dev == "mps" else torch.cuda.synchronize if dev == "cuda" else (lambda: None)
            for i in range(steps + 5):
                if i == 5:
                    sync()
                    t0 = time.perf_counter()
                loss = F.binary_cross_entropy_with_logits(model(Xd)[:, 0], yd)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sync()
            cells.append(f"{rows * steps / (time.perf_counter() - t0):,.0f} 列/秒")
        print(f"| {name} | " + " | ".join(cells) + " |")
