import hashlib
import json
from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st

from model_loader import load_models, MODEL_DIR
from video_analyzer import analyze_video
from image_analyzer import analyze_image

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Robust AI | Deepfake Detection",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# THEME
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --bg:#0b0815; --sidebar:#120d20; --surface:#1b1630;
    --surface2:#211735; --border:#3b2b55; --purple:#a855f7;
    --text:#f3eaff; --muted:#b6a7ca; --green:#4ade80;
}
.stApp {background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;}
[data-testid="stSidebar"] {background:var(--sidebar);border-right:1px solid var(--border);}
[data-testid="stSidebar"] * {color:#e9d5ff;}
.block-container {padding-top:1.7rem;padding-bottom:3rem;max-width:1450px;}
h1,h2,h3,h4 {color:#f5eaff !important;font-weight:700 !important;}
p,label,.stCaption {color:var(--muted);}
.hero {
 background:linear-gradient(125deg,#28183f,#1b1530 60%,#302044);
 border:1px solid #65418e;border-radius:19px;padding:30px;margin-bottom:24px;
 box-shadow:0 8px 30px rgba(0,0,0,.18);
}
.hero-tag {color:#d8b4fe;font-size:10px;font-weight:800;letter-spacing:2px;}
.hero-title {font-size:32px;font-weight:800;color:#fff;margin-top:12px;}
.hero-description {color:#d1c1e4;font-size:13px;line-height:1.8;margin-top:10px;max-width:900px;}
.section-label {color:#c084fc;font-size:10px;font-weight:800;letter-spacing:2px;margin-bottom:10px;}
.metric-card {
 background:linear-gradient(145deg,#211735,#191328);border:1px solid var(--border);
 border-radius:15px;padding:19px;min-height:125px;
}
.metric-name {color:#b6a7ca;font-size:10px;font-weight:700;letter-spacing:1px;}
.metric-value {color:#f5eaff;font-size:27px;font-weight:800;margin-top:11px;}
.metric-note {color:#c084fc;font-size:10px;margin-top:6px;}
.feature-card {
 background:#1b1630;border:1px solid var(--border);border-radius:15px;
 padding:19px;min-height:145px;margin-bottom:10px;
}
.feature-icon {font-size:24px;margin-bottom:10px;}
.feature-title {color:#f3e8ff;font-weight:700;font-size:14px;}
.feature-description {color:#b6a7ca;font-size:11px;line-height:1.7;margin-top:8px;}
.info-panel {background:#211735;border:1px solid #513576;border-radius:13px;padding:18px;line-height:1.8;}
.model-card {background:#191328;border:1px solid #49316c;border-radius:14px;padding:17px;min-height:145px;}
.model-name {font-size:15px;color:#e9d5ff;font-weight:700;}
.model-type {font-size:10px;color:#b6a7ca;margin-top:7px;line-height:1.5;}
.model-status {color:#4ade80;font-size:10px;margin-top:11px;font-weight:700;}
.result-label {font-size:25px;font-weight:800;margin-top:12px;color:#f5eaff;}
.small-muted {font-size:10px;color:#b6a7ca;}
div[data-testid="stFileUploader"] {background:#191328;border:1px dashed #a855f7;border-radius:15px;padding:14px;}
.stButton>button,.stDownloadButton>button {
 background:linear-gradient(100deg,#7c3aed,#9333ea);color:white;
 border:1px solid #a855f7;border-radius:10px;font-weight:700;padding:9px 17px;
}
.stButton>button:hover,.stDownloadButton>button:hover {
 background:linear-gradient(100deg,#6d28d9,#7e22ce);border-color:#c084fc;color:white;
}
.stProgress>div>div>div>div {background-color:#a855f7;}
[data-testid="stMetric"] {background:#1b1630;border:1px solid #3b2b55;padding:13px;border-radius:12px;}
[data-testid="stMetricValue"] {color:#e9d5ff;}
.stTabs [data-baseweb="tab"] {color:#c4b5d8;}
.stTabs [aria-selected="true"] {color:#d8b4fe !important;}
hr {border-color:#3b2b55;}
footer,#MainMenu {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# =========================================================
# HELPERS
# =========================================================
def hero(tag, title, description):
    st.markdown(
        f'<div class="hero"><div class="hero-tag">{escape(tag)}</div>'
        f'<div class="hero-title">{escape(title)}</div>'
        f'<div class="hero-description">{escape(description)}</div></div>',
        unsafe_allow_html=True,
    )

def metric_card(name, value, note):
    st.markdown(
        f'<div class="metric-card"><div class="metric-name">{escape(str(name))}</div>'
        f'<div class="metric-value">{escape(str(value))}</div>'
        f'<div class="metric-note">{escape(str(note))}</div></div>',
        unsafe_allow_html=True,
    )

def feature_card(icon, title, description):
    st.markdown(
        f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
        f'<div class="feature-title">{escape(title)}</div>'
        f'<div class="feature-description">{escape(description)}</div></div>',
        unsafe_allow_html=True,
    )

def model_files_present():
    expected = [
        MODEL_DIR / "SigLIP" / "config.json",
        MODEL_DIR / "SigLIP" / "model.safetensors",
        MODEL_DIR / "Xception" / "best_xception.pth",
        MODEL_DIR / "KNN" / "KNN_Combined_Model.pkl",
    ]
    return all(path.exists() for path in expected)

@st.cache_resource(show_spinner=False)
def get_models():
    return load_models()

def result_summary(result, filename, video_hash):
    summary = {
        "filename": filename,
        "hash": video_hash,
        "media_type": result.get("media_type", "Video"),
        "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "agreement_status": result.get("agreement_status", "Not available"),
        "models": {},
        "metadata": result.get("metadata", {}),
    }
    for name, model_result in result.get("models", {}).items():
        summary["models"][name] = {
            "label": model_result.get("label", "N/A"),
            "score": float(model_result.get("score", 0)),
        }
    return summary

def get_model_rows(result):
    rows = []
    for name, model_result in result.get("models", {}).items():
        rows.append({
            "Model": name,
            "Prediction": model_result.get("label", "N/A"),
            "Predicted-class score (%)": round(float(model_result.get("score", 0)) * 100, 2),
        })
    return pd.DataFrame(rows)

def label_color(label):
    return "#fb7185" if str(label).lower() == "fake" else "#4ade80"

def show_model_result_card(name, model_result):
    label = str(model_result.get("label", "N/A"))
    score = float(model_result.get("score", 0)) * 100
    color = label_color(label)
    st.markdown(
        f'<div class="model-card"><div class="model-name">{escape(str(name))}</div>'
        f'<div class="model-type">Video-level classification</div>'
        f'<div class="result-label" style="color:{color}">{escape(label.upper())}</div>'
        f'<div class="model-status">Predicted-class score: {score:.1f}%</div></div>',
        unsafe_allow_html=True,
    )

def normalize_frame_data(frame_rows):
    df = pd.DataFrame(frame_rows)
    if df.empty:
        return df
    # Keep the supplied frame table intact; identify common column variants for charts.
    return df

def find_column(df, candidates):
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    for col in df.columns:
        normalized = str(col).strip().lower()
        if any(candidate.lower() in normalized for candidate in candidates):
            return col
    return None

# =========================================================
# SESSION STATE
# =========================================================
if "analysis_history" not in st.session_state:
    st.session_state["analysis_history"] = []
if "analysis_result" not in st.session_state:
    st.session_state["analysis_result"] = None
if "analysis_hash" not in st.session_state:
    st.session_state["analysis_hash"] = None

package_ready = model_files_present()

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("""
    <div style="padding:8px 0 12px 0;">
      <div style="font-size:26px;font-weight:800;color:#e9d5ff;">🔮 ROBUST AI</div>
      <div style="font-size:9px;letter-spacing:2px;color:#a78bca;">MEDIA AUTHENTICITY PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Analyze Media", "Model Comparison", "Frame Analysis",
         "Robustness Lab", "Analysis History", "About Project"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("### SYSTEM STATUS")
    st.markdown("🟢 Interface Online")
    st.markdown("🟢 Model files detected" if package_ready else "🔴 Model files missing")
    st.caption("LOCAL INFERENCE • ACADEMIC RESEARCH")
    st.caption("Session history resets when the app session ends.")

st.markdown(
    '<div class="section-label">AI-POWERED MEDIA AUTHENTICITY & FORENSICS</div>',
    unsafe_allow_html=True,
)

# =========================================================
# OVERVIEW
# =========================================================
if page == "Overview":
    history = st.session_state["analysis_history"]
    total = len(history)
    fake_count = sum(
        1 for item in history
        if any(str(v.get("label", "")).lower() == "fake" for v in item["models"].values())
    )
    real_count = sum(
        1 for item in history
        if any(str(v.get("label", "")).lower() == "real" for v in item["models"].values())
    )
    hero(
        "WELCOME TO ROBUST AI",
        "Deepfake Detection Platform",
        "A multi-model research platform for video authenticity classification, "
        "frame-level inspection and comparative analysis of three AI architectures.",
    )

    st.subheader("Platform at a Glance")
    st.caption("Live figures below are based on analyses completed in this current app session.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("VIDEOS ANALYZED", total, "Current session")
    with c2:
        metric_card("FAKE-PREDICTED VIDEOS", fake_count, "At least one model predicted Fake")
    with c3:
        metric_card("REAL-PREDICTED VIDEOS", real_count, "At least one model predicted Real")
    with c4:
        metric_card("AI ARCHITECTURES", "03", "SigLIP • Xception • KNN")

    st.write("")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Detection Architecture")
        model_cols = st.columns(3)
        architecture = [
            ("🧠 SigLIP", "Fine-tuned vision transformer", "768-dimensional visual features"),
            ("🔬 XceptionNet", "Fine-tuned CNN architecture", "2048-dimensional visual features"),
            ("⚙️ Combined KNN", "Feature-based classifier", "2816 combined dimensions"),
        ]
        for col, (name, desc, detail) in zip(model_cols, architecture):
            with col:
                st.markdown(
                    f'<div class="model-card"><div class="model-name">{name}</div>'
                    f'<div class="model-type">{desc}</div><div class="model-status">{detail}</div>'
                    f'<div class="small-muted">{"Model files detected" if package_ready else "Check model package"}</div></div>',
                    unsafe_allow_html=True,
                )
    with right:
        st.subheader("Analysis Snapshot")
        if history:
            recent = history[-1]
            st.markdown(f"**Latest file:** `{recent['filename']}`")
            st.caption(f"Analyzed: {recent['analyzed_at']}")
            snap = pd.DataFrame([
                {"Model": name, "Prediction": val["label"], "Score (%)": round(val["score"] * 100, 1)}
                for name, val in recent["models"].items()
            ])
            st.dataframe(snap, use_container_width=True, hide_index=True)
        else:
            st.markdown(
                '<div class="info-panel">No completed analysis in this session yet. '
                'Open <b>Analyze Media</b> to run your first video.</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    st.subheader("Research Modules")
    f1, f2, f3 = st.columns(3)
    with f1:
        feature_card("🎬", "Video Intelligence", "Preview videos and inspect model predictions.")
    with f2:
        feature_card("📊", "Model Comparison", "Compare three architectures and their predicted-class scores.")
    with f3:
        feature_card("🔎", "Frame Inspection", "Review sampled frames and frame-level outputs.")
    f4, f5, f6 = st.columns(3)
    with f4:
        feature_card("🛡️", "Robustness Lab", "Organize experiments on quality and unseen manipulations.")
    with f5:
        feature_card("🗂️", "Analysis History", "Review analyses completed during this session.")
    with f6:
        feature_card("📄", "Export Results", "Download frame-level predictions as CSV.")
    st.caption("A model prediction is not proof of authenticity. Confirm results against verified ground-truth labels.")

# =========================================================

# ANALYZE MEDIA
# =========================================================
elif page == "Analyze Media":
    hero(
        "MEDIA FORENSICS / IMAGE & VIDEO INSPECTION",
        "Analyze Your Media",
        "Upload a still image or a video and compare predictions from the locally stored "
        "SigLIP, XceptionNet and combined-feature KNN models.",
    )

    media_mode = st.radio(
        "SELECT ANALYSIS MODE",
        ["Image Analysis", "Video Analysis"],
        horizontal=True,
        key="media_analysis_mode",
    )

    if media_mode == "Image Analysis":
        st.subheader("01 / Upload Image")
        uploaded_file = st.file_uploader(
            "Select an image from your device",
            type=["jpg", "jpeg", "png", "webp"],
            help="Supported formats: JPG, JPEG, PNG and WEBP",
            key="image_uploader",
        )

        if uploaded_file is not None:
            image_bytes = uploaded_file.getvalue()
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            from PIL import Image
            import io
            preview_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            st.success("Image received successfully.")
            preview_col, details_col = st.columns([1.5, 1])
            with preview_col:
                st.image(preview_image, caption=uploaded_file.name, use_container_width=True)
            with details_col:
                st.metric("FILE SIZE", f"{len(image_bytes) / (1024 * 1024):.2f} MB")
                st.metric("IMAGE DIMENSIONS", f"{preview_image.width} × {preview_image.height}")
                st.metric("IMAGE FORMAT", (preview_image.format or uploaded_file.name.rsplit(".", 1)[-1]).upper())
                st.code(uploaded_file.name)

            st.divider()
            st.subheader("02 / Multi-Model Image Detection")
            st.caption(
                "The image is processed once. SigLIP and XceptionNet produce their predictions; "
                "KNN receives the concatenated 768 + 2048 = 2816 dimensional features."
            )
            if st.button("🔍  RUN IMAGE DETECTION", type="primary", use_container_width=True):
                try:
                    with st.spinner("Loading local models and analyzing the image..."):
                        models = get_models()
                        result = analyze_image(preview_image, models)
                        result["media_type"] = "Image"
                        result["metadata"] = {
                            "width": preview_image.width,
                            "height": preview_image.height,
                            "format": preview_image.format or uploaded_file.name.rsplit(".", 1)[-1].upper(),
                        }
                        st.session_state["analysis_result"] = result
                        st.session_state["analysis_hash"] = image_hash
                        summary = result_summary(result, uploaded_file.name, image_hash)
                        summary["media_type"] = "Image"
                        history = [item for item in st.session_state["analysis_history"]
                                   if item.get("hash") != image_hash]
                        history.append(summary)
                        st.session_state["analysis_history"] = history
                    st.success("Image analysis completed.")
                except Exception as error:
                    st.error("Image analysis could not be completed.")
                    st.exception(error)

            result = st.session_state.get("analysis_result")
            if result is not None and st.session_state.get("analysis_hash") == image_hash:
                st.divider()
                st.subheader("03 / Image-Level Detection Results")
                model_items = list(result.get("models", {}).items())
                cols = st.columns(max(1, len(model_items)))
                for col, (model_name, model_result) in zip(cols, model_items):
                    with col:
                        show_model_result_card(model_name, model_result)

                if result.get("agreement_status") == "Agreement":
                    st.success(result.get("agreement", "Models agree on the prediction."))
                else:
                    st.warning(result.get("agreement", "The models produced different predictions."))

                st.caption(
                    "Scores are model outputs, not verified probabilities of authenticity. "
                    "KNN uses features from both SigLIP and XceptionNet, so it is not an independent third source."
                )
                st.info(
                    "A model prediction is an automated assessment, not proof that an image is real or manipulated. "
                    "Use verified labels and additional forensic checks when evaluating results."
                )
        else:
            st.markdown(
                '<div class="info-panel"><div style="font-size:19px;font-weight:700;color:#e9d5ff;">🖼️ No image uploaded</div>'
                '<br>Upload a JPG, JPEG, PNG or WEBP image to preview it and run all three models.</div>',
                unsafe_allow_html=True,
            )

    else:
        st.subheader("01 / Upload Video")
        uploaded_file = st.file_uploader(
            "Select a video from your device",
            type=["mp4", "mov", "avi", "mkv"],
            help="Supported formats: MP4, MOV, AVI and MKV",
            key="video_uploader",
        )

        if uploaded_file is not None:
            video_bytes = uploaded_file.getvalue()
            video_hash = hashlib.sha256(video_bytes).hexdigest()

            if st.session_state.get("analysis_hash") != video_hash:
                st.session_state["analysis_result"] = None
                st.session_state["analysis_hash"] = video_hash

            st.success("Video received successfully.")
            st.divider()
            st.subheader("02 / Video Preview & File Details")
            preview_col, details_col = st.columns([1.6, 1])
            with preview_col:
                st.video(video_bytes)
            with details_col:
                st.metric("FILE SIZE", f"{len(video_bytes) / (1024 * 1024):.2f} MB")
                st.metric("VIDEO FORMAT", uploaded_file.name.rsplit(".", 1)[-1].upper())
                st.code(uploaded_file.name)

            st.divider()
            st.subheader("03 / Detection Workflow")
            p1, p2, p3 = st.columns(3)
            with p1:
                feature_card("📥", "Video Input", "The uploaded video is passed to the local analysis pipeline.")
            with p2:
                feature_card("🎞️", "Frame Sampling", "Frames are sampled near 20%, 40%, 60% and 80%.")
            with p3:
                feature_card("🧠", "Multi-Model Inference", "Three model outputs are compared at video and frame level.")

            st.divider()
            st.subheader("04 / Run Detection")
            st.caption("Inference runs locally. Processing time depends on video length and computer performance.")
            if st.button("▶  RUN VIDEO DETECTION", type="primary", use_container_width=True):
                try:
                    with st.spinner("Loading local models and analyzing sampled frames..."):
                        models = get_models()
                        result = analyze_video(video_bytes, uploaded_file.name, models)
                        result["media_type"] = "Video"
                        st.session_state["analysis_result"] = result
                        st.session_state["analysis_hash"] = video_hash
                        summary = result_summary(result, uploaded_file.name, video_hash)
                        summary["media_type"] = "Video"
                        history = [item for item in st.session_state["analysis_history"]
                                   if item.get("hash") != video_hash]
                        history.append(summary)
                        st.session_state["analysis_history"] = history
                    st.success("Video analysis completed.")
                except Exception as error:
                    st.error("Analysis could not be completed.")
                    st.exception(error)

            result = st.session_state.get("analysis_result")
            if result is not None and st.session_state.get("analysis_hash") == video_hash:
                st.divider()
                st.subheader("05 / Video-Level Detection Results")
                metadata = result.get("metadata", {})
                if metadata.get("duration") is not None:
                    st.caption(
                        f"Decoded frames: {metadata.get('frame_count', 'N/A')} • "
                        f"Duration: {metadata['duration']:.2f} seconds • "
                        f"FPS: {metadata.get('fps', 0):.2f}"
                    )

                model_items = list(result.get("models", {}).items())
                cols = st.columns(max(1, len(model_items)))
                for col, (model_name, model_result) in zip(cols, model_items):
                    with col:
                        show_model_result_card(model_name, model_result)

                if result.get("agreement_status") == "Agreement":
                    st.success(result.get("agreement", "Models agree on the prediction."))
                else:
                    st.warning(result.get("agreement", "The models produced different predictions."))

                st.caption(
                    "SigLIP and Xception scores are model outputs; they are not calibrated guarantees. "
                    "KNN uses features from both models and is not an independent third source."
                )

                st.divider()
                st.subheader("06 / Sampled Frame Preview")
                frame_images = result.get("frame_images", [])
                if frame_images:
                    image_cols = st.columns(min(4, len(frame_images)))
                    for idx, frame_item in enumerate(frame_images):
                        with image_cols[idx % len(image_cols)]:
                            st.image(
                                frame_item["image"],
                                caption=f"Frame {frame_item['frame_number']} • {frame_item['position']:.0%}",
                                use_container_width=True,
                            )

                st.subheader("07 / Frame-Level Results")
                frame_df = normalize_frame_data(result.get("frames", []))
                if not frame_df.empty:
                    st.dataframe(frame_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "⬇  DOWNLOAD FRAME RESULTS (CSV)",
                        data=frame_df.to_csv(index=False).encode("utf-8"),
                        file_name="robust_ai_frame_predictions.csv",
                        mime="text/csv",
                    )
                else:
                    st.info("The analyzer did not return frame-level rows.")
        else:
            st.markdown(
                '<div class="info-panel"><div style="font-size:19px;font-weight:700;color:#e9d5ff;">🎥 No video uploaded</div>'
                '<br>Upload an MP4, MOV, AVI or MKV video to preview it and run the detection workflow.</div>',
                unsafe_allow_html=True,
            )

# =========================================================
# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":
    hero(
        "MULTI-ARCHITECTURE ANALYTICS",
        "Model Comparison",
        "Compare video-level predictions from the three integrated models. "
        "Scores describe model outputs and should not be interpreted as measured accuracy.",
    )
    history = st.session_state["analysis_history"]
    if not history:
        st.info("Run at least one video analysis to populate model comparison.")
    else:
        selected_hash = st.selectbox(
            "Choose an analyzed video",
            options=list(range(len(history))),
            format_func=lambda i: f"{history[i]['filename']} — {history[i]['analyzed_at']}",
            index=len(history) - 1,
        )
        selected = history[selected_hash]
        st.caption(f"Analysis timestamp: {selected['analyzed_at']}")
        rows = []
        for name, item in selected["models"].items():
            rows.append({
                "Model": name,
                "Prediction": item["label"],
                "Predicted-class score (%)": round(item["score"] * 100, 2),
            })
        comparison = pd.DataFrame(rows)
        st.dataframe(comparison, use_container_width=True, hide_index=True)

        st.subheader("Predicted-Class Score Comparison")
        chart_df = comparison.set_index("Model")[["Predicted-class score (%)"]]
        st.bar_chart(chart_df, y="Predicted-class score (%)", use_container_width=True)

        st.subheader("Prediction Agreement")
        predictions = [str(item["label"]).lower() for item in selected["models"].values()]
        if predictions and len(set(predictions)) == 1:
            st.success(f"All {len(predictions)} models returned the same label: {predictions[0].upper()}.")
        elif predictions:
            st.warning("The models disagree. Review the individual outputs and sampled-frame results.")
        st.info(
            "Important: Combined KNN is trained using SigLIP and XceptionNet features, "
            "so it is not an independent third source of visual evidence. A high score "
            "does not establish that a prediction is correct."
        )

# =========================================================
# FRAME ANALYSIS
# =========================================================
elif page == "Frame Analysis":
    hero(
        "FRAME-LEVEL INSPECTION",
        "Sampled Frame Analysis",
        "Inspect the sampled positions and compare frame-level predictions returned "
        "by the video analyzer.",
    )
    history = [item for item in st.session_state["analysis_history"] if item.get("media_type", "Video") == "Video"]
    current_result = st.session_state.get("analysis_result")
    if not history:
        st.info("Run a video analysis first. Its frame-level results will appear here.")
    else:
        selected_index = st.selectbox(
            "Choose an analyzed video",
            options=list(range(len(history))),
            format_func=lambda i: f"{history[i]['filename']} — {history[i]['analyzed_at']}",
            index=len(history) - 1,
        )
        selected = history[selected_index]
        if current_result is not None and current_result.get("metadata") is not None:
            # The current in-memory result belongs to the most recently selected upload only.
            current_hash = st.session_state.get("analysis_hash")
        else:
            current_hash = None

        if current_hash == selected.get("hash") and current_result is not None:
            frame_df = normalize_frame_data(current_result.get("frames", []))
            if not frame_df.empty:
                st.subheader("Frame Predictions")
                st.dataframe(frame_df, use_container_width=True, hide_index=True)

                position_col = find_column(frame_df, ["approx video position", "position", "frame"])
                if position_col:
                    st.subheader("Sample Positions")
                    st.write("The table above shows the actual sampled positions returned by the analyzer.")
                score_cols = [
                    col for col in frame_df.columns
                    if "score" in str(col).lower() and pd.api.types.is_numeric_dtype(frame_df[col])
                ]
                if score_cols:
                    st.subheader("Frame Score Trends")
                    chart_data = frame_df[score_cols].copy()
                    chart_data.index = [f"Frame {i + 1}" for i in range(len(chart_data))]
                    st.line_chart(chart_data, use_container_width=True)
                st.download_button(
                    "⬇  DOWNLOAD FRAME DATA (CSV)",
                    data=frame_df.to_csv(index=False).encode("utf-8"),
                    file_name="robust_ai_frame_analysis.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No frame-level rows were returned for this analysis.")
        else:
            st.warning(
                "This entry is in session history, but its detailed frame data is no longer "
                "held in memory. Re-upload and re-run that video to inspect its frames."
            )

# =========================================================
# ROBUSTNESS LAB
# =========================================================
elif page == "Robustness Lab":
    hero(
        "RESEARCH & EXPERIMENTATION",
        "Robustness Testing Lab",
        "A workspace for organizing controlled tests on video quality, compression "
        "and manipulation-family generalization.",
    )
    st.subheader("Research Experiment Areas")
    experiments = [
        ("01", "Original Video", "Evaluate predictions on verified original video samples."),
        ("02", "Compressed Video", "Compare predictions before and after controlled compression."),
        ("03", "Low-Quality Video", "Study model behaviour on lower-resolution or degraded samples."),
        ("04", "External Video Testing", "Inspect predictions on external samples with verified labels."),
        ("05", "Unseen Manipulations", "Test a manipulation family excluded from training using a separate labeled set."),
    ]
    for number, title, description in experiments:
        st.markdown(
            f'<div class="feature-card" style="min-height:unset;">'
            f'<div style="color:#c084fc;font-size:10px;font-weight:800;">EXPERIMENT {number}</div>'
            f'<div class="feature-title">{escape(title)}</div>'
            f'<div class="feature-description">{escape(description)}</div></div>',
            unsafe_allow_html=True,
        )
    st.warning(
        "These are research experiment categories, not completed automated tests. "
        "Do not report accuracy or zero-day/generalization performance without verified "
        "ground-truth labels and a properly held-out test set."
    )

# =========================================================
# ANALYSIS HISTORY
# =========================================================
elif page == "Analysis History":
    hero(
        "SESSION ACTIVITY",
        "Analysis History",
        "Review videos analyzed during the current Streamlit session and export a summary.",
    )
    history = st.session_state["analysis_history"]
    if not history:
        st.info("No videos have been analyzed in this session yet.")
    else:
        rows = []
        for item in history:
            row = {
                "File": item["filename"],
                "Analyzed at": item["analyzed_at"],
                "Agreement": item.get("agreement_status", "N/A"),
            }
            for model_name, model_result in item["models"].items():
                row[f"{model_name} prediction"] = model_result["label"]
                row[f"{model_name} score (%)"] = round(model_result["score"] * 100, 2)
            rows.append(row)
        history_df = pd.DataFrame(rows)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇  EXPORT HISTORY (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="robust_ai_analysis_history.csv",
            mime="text/csv",
        )
        st.download_button(
            "⬇  EXPORT HISTORY (JSON)",
            data=json.dumps(history, indent=2, default=str).encode("utf-8"),
            file_name="robust_ai_analysis_history.json",
            mime="application/json",
        )
        if st.button("Clear Session History", type="secondary"):
            st.session_state["analysis_history"] = []
            st.session_state["analysis_result"] = None
            st.session_state["analysis_hash"] = None
            st.rerun()
    st.caption("History is stored in Streamlit session state only. It is not a permanent database.")

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":
    hero(
        "CYBERSECURITY & ARTIFICIAL INTELLIGENCE",
        "Robust AI-Based Deepfake Detection",
        "A research-oriented project focused on video authenticity classification "
        "and the evaluation of deepfake detection models.",
    )
    st.subheader("Research Focus")
    st.write(
        "Deepfake detection models may behave differently when they encounter "
        "unfamiliar video content, compression or manipulation techniques. This project "
        "investigates Real vs Fake video classification through fine-tuned deep learning "
        "architectures and a combined-feature classification approach."
    )
    st.subheader("Model Architectures")
    a, b, c = st.columns(3)
    with a:
        feature_card("🧠", "SigLIP", "Fine-tuned vision model used for frame classification and 768-dimensional feature extraction.")
    with b:
        feature_card("🔬", "XceptionNet", "Fine-tuned CNN architecture used for frame classification and 2048-dimensional feature extraction.")
    with c:
        feature_card("⚙️", "Combined KNN", "Classifier trained on concatenated 2816-dimensional SigLIP and XceptionNet features.")
    st.subheader("Technology Stack")
    st.markdown(
        "- **Python** — main programming language\n"
        "- **PyTorch** — deep learning framework\n"
        "- **Transformers** — SigLIP model integration\n"
        "- **timm** — XceptionNet architecture\n"
        "- **OpenCV** — video decoding and frame processing\n"
        "- **Scikit-learn** — KNN classification\n"
        "- **Streamlit** — interactive local interface"
    )
    st.subheader("Evaluation Metrics")
    st.write("Accuracy, precision, recall, F1-score and confusion matrix are relevant evaluation measures when calculated against verified labels.")
    st.warning(
        "The current training and test dataset has one documented manipulation family. "
        "A claim of reliable zero-day detection requires evaluation on separately labeled "
        "manipulation families that were excluded from training."
    )
    st.subheader("Interpretation Note")
    st.info(
        "Predicted-class scores are model outputs, not measured accuracy. KNN's score "
        "represents the proportion of its nearest neighbors voting for the predicted class."
    )

# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown(
    '<div style="text-align:center;color:#9b87b5;font-size:10px;letter-spacing:1px;padding:12px;">'
    'ROBUST AI • AI-POWERED DEEPFAKE DETECTION<br><br>ACADEMIC RESEARCH PROJECT</div>',
    unsafe_allow_html=True,
)
