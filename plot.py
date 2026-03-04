import ast
import json
import matplotlib.pyplot as plt
from pathlib import Path


ckpt_dir = Path("models/reranker/2025_11_03__13_05_08__DatasetSizeAll_LossBCE_EvalCEC_BatchSize4_WarmStep100_LR2e-5_Epoch1")

with open(ckpt_dir / "output.txt", 'r') as f:
    content = f.read()
    output_record = ast.literal_eval(content)

epochs = [entry['epoch'] for entry in output_record if 'epoch' in entry and 'loss' in entry]
losses = [entry['loss'] for entry in output_record if 'epoch' in entry and 'loss' in entry]
plt.figure(figsize=(8, 6))
plt.plot(epochs, losses, label=f"min loss: {min(losses):.4f}")
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Loss', fontsize=14)
plt.title('Training Loss', fontsize=16)
plt.legend(fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(ckpt_dir / "training_loss.png")

