"""Manual SAM3 image demo; importing this module does not load the model.

针对 image 的回归检查。
"""

from pathlib import Path


def main() -> None:
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.visualization_utils import plot_results

    root = Path(__file__).resolve().parents[1]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_sam3_image_model(checkpoint_path=str(root / "sam3.pt"), load_from_HF=False)
    processor = Sam3Processor(model, confidence_threshold=0.3)
    image_path = root / "test_image" / "test_single_object.jpg"
    image = Image.open(image_path)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        inference_state = processor.set_image(image)
        inference_state = processor.set_text_prompt(state=inference_state, prompt="cell phone")
    output_dir = root / "output"
    output_dir.mkdir(exist_ok=True)
    plot_results(image, inference_state)
    output = output_dir / f"{image_path.stem}.jpg"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    print(f"[保存] → {output}")
    plt.show()


if __name__ == "__main__":
    main()
