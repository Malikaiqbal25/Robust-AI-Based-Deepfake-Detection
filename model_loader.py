from pathlib import Path
import torch
import timm
import joblib
from transformers import AutoImageProcessor, SiglipForImageClassification
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "Robust_AI_Models"

def load_models():
    """Load all locally saved models on CPU. Cached by Streamlit in app.py."""
    siglip_dir = MODEL_DIR / "SigLIP"
    xception_path = MODEL_DIR / "Xception" / "best_xception.pth"
    knn_path = MODEL_DIR / "KNN" / "KNN_Combined_Model.pkl"

    required = [siglip_dir / "config.json",
                siglip_dir / "model.safetensors",
                xception_path,
                knn_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Model package files are missing:\n" + "\n".join(missing)
        )

    device = torch.device("cpu")

    processor = AutoImageProcessor.from_pretrained(
        str(siglip_dir), local_files_only=True
    )
    siglip = SiglipForImageClassification.from_pretrained(
        str(siglip_dir), local_files_only=True
    ).to(device).eval()

    checkpoint = torch.load(
        xception_path, map_location=device, weights_only=True
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("Xception checkpoint does not contain model_state_dict.")

    state = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in checkpoint["model_state_dict"].items()
    }

    xception = timm.create_model(
        "xception", pretrained=False, num_classes=2
    ).to(device)
    xception.load_state_dict(state)
    xception.eval()

    knn = joblib.load(knn_path)

    xception_transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return {
        "device": device,
        "processor": processor,
        "siglip": siglip,
        "xception": xception,
        "knn": knn,
        "xception_transform": xception_transform
    }
