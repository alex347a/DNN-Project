"""
Generate Grad-CAM visualizations for a saved PlantVillage ResNet50 model.

Expected dataset layout:
    data/PlantVillage/
        class_name_1/
        class_name_2/
        ...

Expected checkpoint (from the training script):
    best_resnet50_plantvillage.pth

Run:
    python gradcam_plantvillage.py

Optional arguments:
    python gradcam_plantvillage.py --num-images 12 --output-dir gradcam_results
    python gradcam_plantvillage.py --images path/to/image1.jpg path/to/image2.jpg
"""

import argparse
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, models, transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create Grad-CAM visualizations for a PlantVillage ResNet50 model."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("best_resnet50_plantvillage.pth"),
        help="Path to the saved PyTorch checkpoint.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/PlantVillage"),
        help="PlantVillage ImageFolder directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gradcam_results"),
        help="Directory in which visualizations are saved.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=12,
        help="Number of random dataset images to visualize when --images is not used.",
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit image paths. Overrides random sampling.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap opacity.")
    return parser.parse_args()


class GradCAM:
    """Minimal Grad-CAM implementation using forward and backward hooks."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_index=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)

        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())

        score = logits[:, class_index].sum()
        score.backward()

        # Global-average-pool the gradients to get one weight per feature map.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]
        cam -= cam.min()
        maximum = cam.max()
        if maximum > 0:
            cam /= maximum

        probabilities = torch.softmax(logits.detach(), dim=1)[0]
        return cam.cpu().numpy(), class_index, float(probabilities[class_index].item())

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def load_model(model_path, device):
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "Expected a checkpoint dictionary containing 'model_state_dict' and "
            "'class_names', as produced by the training script."
        )

    class_names = checkpoint.get("class_names")
    if not class_names:
        raise ValueError("The checkpoint does not contain a non-empty 'class_names' list.")

    # Recreate the exact classifier used during training.
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, len(class_names)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, list(class_names)


def select_images(data_dir, requested_images, num_images, seed):
    if requested_images:
        missing = [path for path in requested_images if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Image file not found: {missing[0]}")
        return [(path, None) for path in requested_images]

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # ImageFolder supplies paths and class labels without loading all images.
    dataset = datasets.ImageFolder(data_dir)
    if not dataset.samples:
        raise ValueError(f"No images found under: {data_dir}")

    rng = random.Random(seed)
    count = min(num_images, len(dataset.samples))
    selected = rng.sample(dataset.samples, count)
    return [(Path(path), class_index) for path, class_index in selected]


def prepare_image(image_path, transform, device):
    image = Image.open(image_path).convert("RGB")
    display_image = image.resize((224, 224))
    tensor = transform(image).unsqueeze(0).to(device)
    return display_image, tensor


def make_overlay(display_image, heatmap, alpha):
    image_array = np.asarray(display_image, dtype=np.float32) / 255.0
    colored_heatmap = plt.get_cmap("jet")(heatmap)[..., :3]
    overlay = (1.0 - alpha) * image_array + alpha * colored_heatmap
    return np.clip(overlay, 0.0, 1.0)


def safe_filename(text):
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in text)


def save_individual_result(original, heatmap, overlay, title, output_path):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")

    for axis in axes:
        axis.axis("off")

    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_summary(results, output_path):
    columns = 3
    rows = math.ceil(len(results) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.5 * rows))
    axes = np.asarray(axes).reshape(-1)

    for axis, result in zip(axes, results):
        axis.imshow(result["overlay"])
        axis.set_title(result["title"], fontsize=9)
        axis.axis("off")

    for axis in axes[len(results):]:
        axis.axis("off")

    figure.suptitle("PlantVillage ResNet50 Grad-CAM", fontsize=15)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()

    if args.num_images < 1:
        raise ValueError("--num-images must be at least 1.")
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("--alpha must be between 0 and 1.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model, class_names = load_model(args.model_path, device)
    print(f"Loaded model with {len(class_names)} classes")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    selected_images = select_images(
        args.data_dir, args.images, args.num_images, args.seed
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # The final convolutional block is the standard Grad-CAM target for ResNet50.
    gradcam = GradCAM(model, model.layer4[-1])
    results = []

    try:
        for number, (image_path, true_index) in enumerate(selected_images, start=1):
            original, input_tensor = prepare_image(image_path, transform, device)
            heatmap, predicted_index, confidence = gradcam.generate(input_tensor)
            overlay = make_overlay(original, heatmap, args.alpha)

            predicted_name = class_names[predicted_index]
            if true_index is not None and 0 <= true_index < len(class_names):
                true_name = class_names[true_index]
                title = (
                    f"True: {true_name}\n"
                    f"Predicted: {predicted_name} ({confidence:.1%})"
                )
            else:
                title = f"Predicted: {predicted_name} ({confidence:.1%})"

            filename = (
                f"{number:02d}_{safe_filename(image_path.stem)}_"
                f"{safe_filename(predicted_name)}.png"
            )
            save_individual_result(
                original,
                heatmap,
                overlay,
                title,
                args.output_dir / filename,
            )
            results.append({"overlay": overlay, "title": title})
            print(f"[{number}/{len(selected_images)}] Saved {filename}")
    finally:
        gradcam.close()

    summary_path = args.output_dir / "gradcam_summary.png"
    save_summary(results, summary_path)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
