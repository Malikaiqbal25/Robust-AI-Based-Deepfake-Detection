from __future__ import annotations
import numpy as np
import torch
from PIL import Image

def _result(probabilities):
    probs = np.asarray(probabilities, dtype=float).reshape(-1)
    idx = int(np.argmax(probs))
    return {
        "label": "Fake" if idx == 0 else "Real",
        "score": float(probs[idx]),
        "probabilities": {"Fake": float(probs[0]), "Real": float(probs[1])},
    }

def analyze_image(image: Image.Image, models: dict) -> dict:
    """Analyze one image using the same 2816-D KNN feature pipeline as training."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL image")
    image = image.convert("RGB")
    processor, siglip = models["processor"], models["siglip"]
    xception, knn = models["xception"], models["knn"]
    x_transform, device = models["xception_transform"], models["device"]
    siglip.eval()
    xception.eval()

    sig_inputs = processor(images=image, return_tensors="pt")
    sig_inputs = {k: v.to(device) for k, v in sig_inputs.items()}
    x_input = x_transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        sig_out = siglip(**sig_inputs)
        sig_probs = torch.softmax(sig_out.logits, dim=1)[0].cpu().numpy()
        x_logits = xception(x_input)
        x_probs = torch.softmax(x_logits, dim=1)[0].cpu().numpy()

        # Match KNN training: SigLIP pooler_output (768) + Xception global_pool (2048).
        sig_features = siglip.vision_model(
            pixel_values=sig_inputs["pixel_values"]
        ).pooler_output
        x_features = xception.global_pool(xception.forward_features(x_input))
        if x_features.ndim > 2:
            x_features = x_features.flatten(1)
        combined = torch.cat((sig_features, x_features), dim=1)
        if combined.shape[1] != 2816:
            raise ValueError(f"KNN expects 2816 features; received {combined.shape[1]}.")
        knn_probs = knn.predict_proba(combined.cpu().numpy())[0]

    results = {
        "SigLIP": _result(sig_probs),
        "XceptionNet": _result(x_probs),
        "Combined KNN": _result(knn_probs),
    }
    labels = [r["label"] for r in results.values()]
    status = "Agreement" if len(set(labels)) == 1 else "Disagreement"
    return {
        "media_type": "Image",
        "models": results,
        "agreement_status": status,
        "agreement": (
            f"All three models predict {labels[0]}."
            if status == "Agreement"
            else "The three models do not all predict the same class."
        ),
        "frames": [],
        "frame_images": [],
    }
