"""Keep a LoRA adapter only in some layers: zero lora_B elsewhere (dW = B @ A = 0 there).
Usage: mask_adapter.py runs/tom-v2/adapter runs/tom-brief/adapter 0-15"""
import re, shutil, sys
from pathlib import Path
from safetensors.torch import load_file, save_file
src, dst, rng = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
lo, hi = map(int, rng.split("-"))
shutil.copytree(src, dst, dirs_exist_ok=True)
sd = load_file(src / "adapter_model.safetensors")
n = 0
for k, v in sd.items():
    layer = int(re.search(r"layers\.(\d+)\.", k).group(1))
    if ".lora_B." in k and not lo <= layer <= hi:
        sd[k] = v.zero_(); n += 1
save_file(sd, dst / "adapter_model.safetensors", metadata={"format": "pt"})
print(f"zeroed lora_B in {n} modules outside layers {lo}-{hi} -> {dst}")
