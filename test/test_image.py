import os
import torch
import matplotlib.pyplot as plt
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

# ── SAM3 必须开启 bfloat16 混合精度 ──
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.autocast("cuda", dtype=torch.bfloat16).__enter__()

# 加载模型
model = build_sam3_image_model(
    checkpoint_path="../sam3.pt",
    load_from_HF=False,
)
processor = Sam3Processor(model, confidence_threshold=0.3)

# 加载图片
image_path = "../test_image/test_single_object.jpg"
image = Image.open(image_path)
inference_state = processor.set_image(image)
inference_state = processor.set_text_prompt(state=inference_state, prompt="cell phone")

# ── 可视化 + 保存到 output 文件夹 ──
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

plot_results(image, inference_state)
base_name = os.path.splitext(os.path.basename(image_path))[0]
plt.savefig(os.path.join(output_dir, f"{base_name}.jpg"), dpi=150, bbox_inches="tight")
print(f"[保存] → {output_dir}/{base_name}.jpg")

plt.show()