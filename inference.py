import os
import argparse
import torch
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from model_train import get_model  # Adjust based on your project structure

def load_image_paths(folder_path):
    return [
        os.path.join(folder_path, fname)
        for fname in os.listdir(folder_path)
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]

def preprocess_image(image_path, img_size=224):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0)  # Add batch dimension

@torch.no_grad()
def run_inference(model, folder_path, device='cuda', img_size=224, threshold=0.5, class_names=None):
    model.to(device)
    model.eval()

    image_paths = load_image_paths(folder_path)
    results = {}

    for image_path in tqdm(image_paths, desc="Running Inference"):
        image = preprocess_image(image_path, img_size=img_size).to(device)
        outputs = model(image)
        probs = torch.sigmoid(outputs).cpu().numpy()[0]
        preds = (probs >= threshold).astype(int)

        results[os.path.basename(image_path)] = {
            "probs": probs,
            "preds": preds,
            "classes": [class_names[i] for i in range(len(preds)) if preds[i] == 1] if class_names else None
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Run inference on images in a folder using a trained PyTorch model.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model (.pth file)")
    parser.add_argument("--image_dir", type=str, required=True, help="Folder containing images for inference")
    parser.add_argument("--model_name", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"], help="Model architecture used")
    parser.add_argument("--num_classes", type=int, default=5, help="Number of classes in output")
    parser.add_argument("--img_size", type=int, default=224, help="Input image size (e.g., 224)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for multilabel classification")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run inference on")
    parser.add_argument("--class_names", nargs="+", default=["defect_0", "defect_1", "defect_2", "defect_3", "defect_4"], help="List of class names")
    
    args = parser.parse_args()

    # Load model and weights
    model = get_model(args.model_name, num_classes=args.num_classes)
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))

    # Run inference
    results = run_inference(model, args.image_dir, device=args.device, img_size=args.img_size, threshold=args.threshold, class_names=args.class_names)

    # Print results
    print("\n=== Inference Results ===")
    for img, output in results.items():
        print(f"{img}: {output['classes']}")

if __name__ == "__main__":
    main()
