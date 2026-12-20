
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


LABELS = {0: "Fake", 1: "Real"}
SAMPLE_POINTS = (0.20, 0.40, 0.60, 0.80)


def _result(probabilities):
    probs = np.asarray(probabilities, dtype=float).reshape(-1)

    if len(probs) != 2:
        raise ValueError(
            f"Expected 2 class probabilities, received {len(probs)}."
        )

    idx = int(np.argmax(probs))

    return {
        "label": LABELS[idx],
        "score": float(probs[idx]),
        "probabilities": {
            "Fake": float(probs[0]),
            "Real": float(probs[1]),
        },
    }


def _sample_frames(video_bytes, filename):
    temp_path = None
    cap = None

    try:
        suffix = Path(filename).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as f:
            f.write(video_bytes)
            temp_path = f.name

        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            raise ValueError(
                "Could not open this video. Check its format or codec."
            )

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)

        if total <= 0:
            raise ValueError(
                "No readable frames were found in this video."
            )

        metadata = {
            "frame_count": total,
            "fps": fps,
            "duration": total / fps if fps > 0 else None,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }

        sampled = []

        for frame_no, pos in enumerate(SAMPLE_POINTS, 1):

            frame_idx = min(
                total - 1,
                max(0, round((total - 1) * pos))
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

            ok, frame = cap.read()

            if ok and frame is not None:

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                sampled.append({
                    "frame_number": frame_no,
                    "position": pos,
                    "image": Image.fromarray(rgb),
                    "frame_index": frame_idx,
                })

        if not sampled:
            raise ValueError(
                "Could not decode any of the sampled frames."
            )

        return sampled, metadata

    finally:

        if cap is not None:
            cap.release()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _predict_frame(image, models):

    processor = models["processor"]
    siglip = models["siglip"]
    xception = models["xception"]
    knn = models["knn"]

    x_transform = models["xception_transform"]
    device = models["device"]

    sig_inputs = processor(
        images=image,
        return_tensors="pt"
    )

    sig_inputs = {
        k: v.to(device)
        for k, v in sig_inputs.items()
    }

    x_input = (
        x_transform(image)
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():

        # SigLIP prediction
        sig_probs = torch.softmax(
            siglip(**sig_inputs).logits,
            dim=1
        )[0].cpu().numpy()

        # XceptionNet prediction
        x_probs = torch.softmax(
            xception(x_input),
            dim=1
        )[0].cpu().numpy()

        # Extract features using the KNN training pipeline
        sig_feat = siglip.vision_model(
            pixel_values=sig_inputs["pixel_values"]
        ).pooler_output

        x_feat = xception.global_pool(
            xception.forward_features(x_input)
        )

        if x_feat.ndim > 2:
            x_feat = x_feat.flatten(1)

        features = torch.cat(
            (sig_feat, x_feat),
            dim=1
        )

        if features.shape[1] != 2816:
            raise ValueError(
                f"KNN expects 2816 features; "
                f"received {features.shape[1]}."
            )

        knn_probs = knn.predict_proba(
            features.cpu().numpy()
        )[0]

    return {
        "SigLIP": _result(sig_probs),
        "XceptionNet": _result(x_probs),
        "Combined KNN": _result(knn_probs),
    }


def analyze_video(
    video_bytes: bytes,
    filename: str,
    models: dict
) -> dict:

    models["siglip"].eval()
    models["xception"].eval()

    sampled, metadata = _sample_frames(
        video_bytes,
        filename
    )

    rows = []
    images = []

    probability_sets = {
        "SigLIP": [],
        "XceptionNet": [],
        "Combined KNN": [],
    }

    # Analyze each sampled frame
    for item in sampled:

        preds = _predict_frame(
            item["image"],
            models
        )

        rows.append({
            "Frame": item["frame_number"],
            "Approx. video position": (
                f'{item["position"]:.0%}'
            ),

            "SigLIP": preds["SigLIP"]["label"],
            "SigLIP score": preds["SigLIP"]["score"],

            "XceptionNet": preds["XceptionNet"]["label"],
            "Xception score": preds["XceptionNet"]["score"],

            "Combined KNN": preds["Combined KNN"]["label"],
            "KNN score": preds["Combined KNN"]["score"],
        })

        images.append({
            "frame_number": item["frame_number"],
            "position": item["position"],
            "image": item["image"],
        })

        for name in probability_sets:
            probability_sets[name].append(
                preds[name]["probabilities"]
            )

    # Correct probability aggregation
    model_results = {}

    for name, values in probability_sets.items():

        numeric_rows = np.asarray(
            [
                [
                    float(item["Fake"]),
                    float(item["Real"]),
                ]
                for item in values
            ],
            dtype=float
        )

        mean_probs = np.mean(
            numeric_rows,
            axis=0
        )

        model_results[name] = _result(mean_probs)

    # Check model agreement
    labels = [
        result["label"]
        for result in model_results.values()
    ]

    status = (
        "Agreement"
        if len(set(labels)) == 1
        else "Disagreement"
    )

    agreement_text = (
        f"All three models predict {labels[0]}."
        if status == "Agreement"
        else (
            "The three models do not all "
            "predict the same class."
        )
    )

    return {
        "media_type": "Video",
        "metadata": metadata,
        "frames": rows,
        "frame_images": images,
        "models": model_results,
        "agreement_status": status,
        "agreement": agreement_text,
    }
