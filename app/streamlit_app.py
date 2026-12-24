"""Local Streamlit botanical interface for the Phase 6 MobileNetV2 checkpoint."""

from __future__ import annotations

import hashlib
import os
from html import escape
from pathlib import Path

import streamlit as st

try:
    from app.inference import (
        DEFAULT_MAX_UPLOAD_MB,
        SUPPORTED_FORMATS,
        InputValidationError,
        PlantDiseasePredictor,
        is_healthy,
        load_uploaded_image,
        readable_class_name,
    )
except ModuleNotFoundError:  # Supports `streamlit run app/streamlit_app.py`.
    from inference import (  # type: ignore
        DEFAULT_MAX_UPLOAD_MB,
        SUPPORTED_FORMATS,
        InputValidationError,
        PlantDiseasePredictor,
        is_healthy,
        load_uploaded_image,
        readable_class_name,
    )


PROJECT_ROOT = Path(os.environ.get("PLANT_DISEASE_PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
CHECKPOINT = Path(os.environ.get("PLANT_DISEASE_CHECKPOINT", PROJECT_ROOT / "outputs/transfer_learning_mobilenetv2_run_01/best_model.keras")).resolve()
MAPPING = Path(os.environ.get("PLANT_DISEASE_LABEL_MAPPING", PROJECT_ROOT / "outputs/data_preparation/label_mapping.csv")).resolve()
ARTIFACT_HASHES = Path(os.environ.get("PLANT_DISEASE_ARTIFACT_HASHES", PROJECT_ROOT / "outputs/final_evaluation_gradcam_01/artifact_hashes.json")).resolve()
MAX_UPLOAD_MB = float(os.environ.get("PLANT_DISEASE_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
UI_CSS = Path(__file__).resolve().parent / "ui" / "styles.css"
MODEL_ARTIFACT_RELATIVE_PATHS = (
    "outputs/transfer_learning_mobilenetv2_run_01/best_model.keras",
    "outputs/data_preparation/label_mapping.csv",
    "outputs/final_evaluation_gradcam_01/artifact_hashes.json",
)
PUBLIC_CLASS_REGISTER = {
    0: "Pepper__bell___Bacterial_spot",
    1: "Pepper__bell___healthy",
    2: "Potato___Early_blight",
    3: "Potato___Late_blight",
    4: "Potato___healthy",
    5: "Tomato_Bacterial_spot",
    6: "Tomato_Early_blight",
    7: "Tomato_Late_blight",
    8: "Tomato_Leaf_Mold",
    9: "Tomato_Septoria_leaf_spot",
    10: "Tomato_Spider_mites_Two_spotted_spider_mite",
    11: "Tomato__Target_Spot",
    12: "Tomato__Tomato_YellowLeaf__Curl_Virus",
    13: "Tomato__Tomato_mosaic_virus",
    14: "Tomato_healthy",
}


@st.cache_resource(show_spinner="Loading the MobileNetV2 checkpoint once...")
def get_predictor(checkpoint: str, mapping: str, artifact_hashes: str) -> PlantDiseasePredictor:
    return PlantDiseasePredictor(Path(checkpoint), Path(mapping), Path(artifact_hashes))


def educational_guidance(class_name: str) -> str:
    readable = readable_class_name(class_name)
    if is_healthy(class_name):
        return (
            f"The model predicts the supported healthy class **{readable}**. "
            "This is not proof that a plant is free of every problem; continue routine observation and seek local expert advice if symptoms or changes appear."
        )
    return (
        f"The model predicts **{readable}** within its supported classes. "
        "Compare the visible symptoms with trusted local agricultural or extension resources, inspect more than one leaf, and consult a qualified agricultural expert or local authority before taking treatment action. "
        "No pesticide product, dosage, or treatment recommendation is provided here."
    )


def leaf_icon(color: str = "#197565", size: int = 28) -> str:
    """Original inline leaf mark with a vein; no external logo or icon asset."""
    return (
        f'<svg class="leaf-svg" width="{size}" height="{size}" viewBox="0 0 32 32" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        'aria-hidden="true" focusable="false">'
        '<path d="M26.5 5.5C17 5.7 8.5 8 6.2 15.6 4.7 20.4 7.6 25 12.4 26c6.4 1.3 11.5-3.7 13.1-9.2 1.1-3.7 1-7.8 1-11.3Z"/>'
        '<path d="M6.7 25.4C11.1 19.7 16.2 14.7 25.8 6.2"/>'
        '<path d="M12.2 18.8 9.2 18M17 14.2l-1-3M18.7 12.6l4.4.4"/>'
        '</svg>'
    )


def feature_icon(kind: str) -> str:
    colors = {"screen": "#197565", "attention": "#A85E46", "classes": "#5E8148", "guide": "#C58A3A"}
    color = colors[kind]
    if kind == "screen":
        body = '<rect x="5" y="6" width="22" height="20" rx="3"/><path d="m10 21 4-5 3 3 3-4 3 6"/>'
    elif kind == "attention":
        body = '<circle cx="16" cy="16" r="10"/><circle cx="16" cy="16" r="4"/><path d="M16 3v4M16 25v4M3 16h4M25 16h4"/>'
    elif kind == "classes":
        body = '<rect x="5" y="5" width="8" height="8" rx="2"/><rect x="19" y="5" width="8" height="8" rx="2"/><rect x="5" y="19" width="8" height="8" rx="2"/><rect x="19" y="19" width="8" height="8" rx="2"/>'
    else:
        body = '<circle cx="16" cy="16" r="11"/><path d="M16 14v7M16 10h.01"/>'
    return f'<svg class="feature-svg" width="24" height="24" viewBox="0 0 32 32" fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>'


def load_ui_css() -> None:
    st.markdown(f"<style>{UI_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def initialize_session() -> None:
    st.session_state.setdefault("scan_key", 0)
    st.session_state.setdefault("screening_requested", False)
    st.session_state.setdefault("active_panel", None)
    st.session_state.setdefault("screening_cache", None)


def toggle_panel(name: str) -> None:
    st.session_state["active_panel"] = None if st.session_state.get("active_panel") == name else name
    st.rerun()


def start_new_scan() -> None:
    st.session_state["scan_key"] += 1
    st.session_state["screening_requested"] = False
    st.session_state["active_panel"] = None
    st.session_state["screening_cache"] = None
    st.rerun()


def render_header(predictor: PlantDiseasePredictor | None) -> None:
    with st.container(key="botanical_header"):
        brand, section, status = st.columns([2.25, 1.35, 1.55], vertical_alignment="center")
        with brand:
            st.markdown(
                f'<div class="brand-lockup">{leaf_icon("#197565", 34)}<div><div class="brand-name">Plant Disease Aid</div><div class="brand-subtitle">Plant health screening</div></div></div>',
                unsafe_allow_html=True,
            )
        with section:
            st.markdown(
                '<div class="header-section"><span>SCREENING WORKSPACE</span><strong>Local screening</strong></div>',
                unsafe_allow_html=True,
            )
        with status:
            status_label = "Model ready" if predictor is not None else "Model unavailable"
            st.markdown(
                f'<div class="header-meta"><span><i class="status-dot"></i>{status_label}</span><span>15 classes</span></div>',
                unsafe_allow_html=True,
            )
            if st.button("New scan", key="header_new_scan", use_container_width=True):
                start_new_scan()
        with st.container(key="mobile_header_actions"):
            guide, classes = st.columns(2)
            with guide:
                if st.button("Guide", key="mobile_header_guide", use_container_width=True):
                    toggle_panel("guide")
            with classes:
                if st.button("Classes", key="mobile_header_classes", use_container_width=True):
                    toggle_panel("classes")


def render_botanical_intro() -> None:
    st.markdown(
        f'<section class="botanical-intro" aria-labelledby="intro-title"><div class="intro-copy">'
        '<div class="eyebrow">PLANT HEALTH SCREENING</div>'
        '<h1 id="intro-title">Understand your plant’s first signs.</h1>'
        '<p>Screen one clear leaf image and review the model’s prediction with a visual attention map.</p>'
        '<a class="intro-action" href="#upload-section">Start screening <span aria-hidden="true">→</span></a>'
        '</div><div class="intro-botanical" aria-hidden="true">'
        '<div class="stem-line"></div><div class="leaf-cluster leaf-one">'
        f'{leaf_icon("#F5EFE3", 92)}</div><div class="leaf-cluster leaf-two">{leaf_icon("#B8CFA5", 62)}</div>'
        '</div></section>',
        unsafe_allow_html=True,
    )


def render_feature_strip(predictor: PlantDiseasePredictor | None) -> None:
    class_count = len(predictor.mapping) if predictor is not None else len(PUBLIC_CLASS_REGISTER)
    items = (
        ("screen", "Image screening", "One clear specimen image"),
        ("attention", "Attention map", "See influential regions"),
        ("classes", f"{class_count} crop classes", "Stable model register"),
        ("guide", "Responsible review", "Confirm before action"),
    )
    cards = []
    for kind, title, copy in items:
        cards.append(f'<div class="feature-item">{feature_icon(kind)}<div><strong>{escape(title)}</strong><span>{escape(copy)}</span></div></div>')
    st.markdown(f'<div class="feature-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_active_panel(predictor: PlantDiseasePredictor | None) -> None:
    active = st.session_state.get("active_panel")
    if active == "guide":
        st.markdown('<div class="organic-panel"><div class="panel-kicker">FIELD GUIDE</div><h2>Screening notes</h2></div>', unsafe_allow_html=True)
        st.markdown(
            "1. Choose a clear image of a leaf or plant part.\n"
            "2. Review the prediction, confidence, and heatmap together.\n"
            "3. Treat the result as an educational screening aid and confirm symptoms with a qualified expert.\n\n"
            "The model was evaluated on a controlled PlantVillage-derived test set, not real farm photographs. "
            "The project test accuracy was 86.125% on 3,092 held-out images; the >90% target was not achieved. "
            "Near-duplicate or related plant captures may still cross dataset splits."
        )
    elif active == "classes":
        rows = []
        mapping = predictor.mapping if predictor is not None else PUBLIC_CLASS_REGISTER
        for index, class_name in mapping.items():
            kind = "HEALTHY" if is_healthy(class_name) else "CONDITION"
            rows.append(f'<div class="class-row"><span>{index:02d}</span><strong>{escape(readable_class_name(class_name))}</strong><em>{kind}</em></div>')
        st.markdown(
            '<div class="organic-panel"><div class="panel-kicker">CLASS REGISTER</div><h2>Supported plants and classes</h2>'
            f'<div class="class-register">{"".join(rows)}</div></div>',
            unsafe_allow_html=True,
        )


def render_desktop_nav() -> None:
    with st.container(key="desktop_nav"):
        guide, classes = st.columns(2)
        with guide:
            if st.button("Guide", key="desktop_guide", use_container_width=True):
                toggle_panel("guide")
        with classes:
            if st.button("Classes", key="desktop_classes", use_container_width=True):
                toggle_panel("classes")


def render_mobile_nav() -> None:
    with st.container(key="mobile_nav"):
        home, screen = st.columns(2)
        with home:
            if st.button("Home", key="mobile_home", use_container_width=True):
                st.session_state["active_panel"] = None
                st.rerun()
        with screen:
            if st.button("Screen", key="mobile_screen", use_container_width=True):
                st.session_state["active_panel"] = None
                st.rerun()


def render_metadata_strip(uploaded, image) -> None:
    file_type = Path(uploaded.name).suffix.replace(".", "").upper() or "IMAGE"
    st.markdown(
        '<div class="metadata-strip">'
        f'<div><span>FILE</span><strong>{escape(uploaded.name)}</strong></div>'
        f'<div><span>TYPE</span><strong>{escape(file_type)}</strong></div>'
        f'<div><span>DIMENSIONS</span><strong>{image.width} × {image.height}px</strong></div>'
        '<div><span>COLOR</span><strong>RGB</strong></div></div>',
        unsafe_allow_html=True,
    )


def render_preflight_panel(predictor: PlantDiseasePredictor | None) -> None:
    if predictor is None:
        st.markdown(
            '<div class="evidence-panel model-preview-panel">'
            '<div class="panel-kicker">PREVIEW ONLY</div><h2>Screening record is paused</h2>'
            '<div class="evidence-row"><span>MODEL STATUS</span><strong><i class="status-dot unavailable-dot"></i> UNAVAILABLE</strong></div>'
            f'<div class="evidence-row"><span>SUPPORTED CLASSES</span><strong>{len(PUBLIC_CLASS_REGISTER)}</strong></div>'
            '<div class="evidence-row"><span>INPUT</span><strong>Preview only · no inference</strong></div>'
            '<div class="evidence-row"><span>PRIVACY</span><strong>In-memory processing</strong></div>'
            '<div class="soft-note">Your image can be previewed locally in this session, but no prediction, confidence score, or Grad-CAM map will be generated.</div></div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        '<div class="evidence-panel">'
        '<div class="panel-kicker">READY TO REVIEW</div><h2>Your screening record</h2>'
        '<div class="evidence-row"><span>MODEL STATUS</span><strong><i class="status-dot"></i> READY</strong></div>'
        f'<div class="evidence-row"><span>SUPPORTED CLASSES</span><strong>{len(predictor.mapping)}</strong></div>'
        '<div class="evidence-row"><span>INPUT</span><strong>RGB image · 224 × 224 model input</strong></div>'
        '<div class="evidence-row"><span>PRIVACY</span><strong>In-memory processing</strong></div>'
        '<div class="soft-note">Use a clear, well-lit view of a leaf or plant part. The classifier always selects one supported class.</div></div>',
        unsafe_allow_html=True,
    )


def render_model_unavailable_panel() -> None:
    st.markdown(
        '<div class="model-unavailable-panel">'
        '<div class="model-unavailable-kicker">MODEL STATUS</div>'
        '<h2>Model unavailable</h2>'
        '<p>The public demo interface is available, but the trained screening model is not included in this repository. '
        'Run the application locally with approved model assets to enable prediction and Grad-CAM.</p>'
        '<div class="model-unavailable-note">No prediction is being generated in this public demo.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Why is this unavailable?"):
        st.markdown(
            "The model checkpoint and its supporting mapping/hash files are kept out of the public repository because their redistribution permissions are unresolved. "
            "This page remains usable for interface review without inventing a disease label, confidence value, or attention map."
        )
    with st.expander("Run locally with approved model assets"):
        st.markdown(
            "Place lawfully obtained artifacts outside the public repository and configure the existing application without changing inference code:\n\n"
            "```bash\n"
            "export PLANT_DISEASE_CHECKPOINT=/path/to/best_model.keras\n"
            "export PLANT_DISEASE_LABEL_MAPPING=/path/to/label_mapping.csv\n"
            "export PLANT_DISEASE_ARTIFACT_HASHES=/path/to/artifact_hashes.json\n"
            "streamlit run app/streamlit_app.py\n"
            "```\n\n"
            "Use only approved model assets and keep them private."
        )
    with st.expander("Technical details"):
        st.markdown("The following relative runtime artifacts are absent from this public copy:")
        st.code("\n".join(MODEL_ARTIFACT_RELATIVE_PATHS), language="text")


def render_result_panel(prediction, gradcam) -> None:
    confidence = max(0.0, min(1.0, float(prediction.confidence)))
    st.markdown(
        '<div class="result-panel">'
        '<div class="panel-kicker">SCREENING RESULT</div>'
        f'<div class="prediction-label">{escape(prediction.display_name)}</div>'
        '<div class="prediction-subtitle">Model prediction · not a confirmed diagnosis</div>'
        f'<div class="confidence-head"><span>MODEL CONFIDENCE</span><strong>{confidence:.1%}</strong></div>'
        f'<div class="confidence-track"><div class="confidence-fill" style="width:{confidence * 100:.2f}%"></div></div>'
        '<div class="result-details">'
        f'<div><span>CLASS INDEX</span><strong>{prediction.class_index}</strong></div>'
        f'<div><span>GRAD-CAM LAYER</span><strong>{escape(gradcam.target_layer)}</strong></div></div>'
        '<div class="review-warning"><span>REVIEW</span><p>Review visible symptoms and the attention overlay before any action. Confirm with a qualified agricultural expert or local authority.</p></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_attention_section(image, gradcam) -> None:
    st.markdown(
        '<div class="attention-heading"><div><div class="panel-kicker">VISUAL EXPLANATION</div>'
        '<h2>Look closer at the leaf</h2></div><span>MODEL ATTENTION</span></div>',
        unsafe_allow_html=True,
    )
    original, overlay = st.columns(2, gap="medium")
    with original:
        st.markdown('<div class="image-label">UPLOADED LEAF</div>', unsafe_allow_html=True)
        st.image(image, caption="Original specimen", use_container_width=True)
    with overlay:
        st.markdown('<div class="image-label terracotta-label">ATTENTION OVERLAY</div>', unsafe_allow_html=True)
        st.image(gradcam.overlay, caption="Grad-CAM overlay", use_container_width=True)
    st.caption(
        "The Grad-CAM overlay highlights image regions that contributed to the selected class score in this model. "
        "It is coarse, model-specific, and not proof of causal reasoning or a disease diagnosis. "
        "If the heatmap is diffuse or focuses on background, treat the prediction with extra caution."
    )


def render_limitations() -> None:
    st.info(
        "Closed-set model: it always chooses one of these 15 supported classes, even for an unrelated plant or image. "
        "Confidence is a model score, not proof of correctness or an out-of-scope detector."
    )


def render_upload_section(predictor: PlantDiseasePredictor | None):
    st.markdown('<div id="upload-section" class="section-anchor"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-heading"><div><div class="panel-kicker">01 / START WITH A SPECIMEN</div>'
        '<h2>Upload one clear leaf image</h2></div><span>JPG · PNG · WEBP · up to 10 MB</span></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload one clear leaf image",
        type=list(SUPPORTED_FORMATS),
        key=f"botanical_upload_{st.session_state['scan_key']}",
        help=f"Supported formats: {', '.join(format.upper() for format in SUPPORTED_FORMATS)}. Maximum size: {MAX_UPLOAD_MB:g} MB.",
    )
    return uploaded


def main() -> None:
    st.set_page_config(page_title="Plant Disease Screening Aid", page_icon="🌿", layout="wide")
    initialize_session()
    load_ui_css()
    try:
        predictor = get_predictor(str(CHECKPOINT), str(MAPPING), str(ARTIFACT_HASHES))
    except Exception:
        predictor = None

    render_header(predictor)
    render_desktop_nav()
    render_botanical_intro()
    render_feature_strip(predictor)
    render_active_panel(predictor)
    if predictor is None:
        render_model_unavailable_panel()
    render_limitations()

    uploaded = render_upload_section(predictor)
    image = None
    upload_error = None
    if uploaded is None:
        st.markdown(
            '<div class="upload-guidance"><span class="guidance-leaf">' + leaf_icon("#5E8148", 22) + '</span>'
            '<div><strong>Good lighting helps.</strong><span>Frame one leaf or plant part with minimal background obstruction.</span></div></div>',
            unsafe_allow_html=True,
        )
    else:
        try:
            image = load_uploaded_image(uploaded.getvalue(), MAX_UPLOAD_BYTES)
        except InputValidationError as exc:
            upload_error = str(exc)
            st.warning(f"Upload not accepted: {exc}")

    if predictor is None:
        if uploaded is not None and image is not None and not upload_error:
            st.markdown('<div class="image-label">INPUT SPECIMEN PREVIEW</div>', unsafe_allow_html=True)
            st.image(image, caption="Preview only — no screening performed", use_container_width=True)
            render_metadata_strip(uploaded, image)
            st.markdown(
                '<div class="upload-unavailable-note"><strong>Screening is paused in the public demo.</strong>'
                '<span>No prediction, confidence value, or Grad-CAM overlay is being generated.</span></div>',
                unsafe_allow_html=True,
            )
        render_preflight_panel(None)
        with st.expander("Instructions and limitations"):
            st.markdown(
                "Upload preview is available for interface review only. To screen an image, run this application locally with approved model assets.\n\n"
                "The app remains an educational screening aid, not a confirmed diagnosis. Uploaded images are handled in memory and are not intentionally persisted."
            )
        render_mobile_nav()
        return

    if uploaded is None or image is None or upload_error:
        render_preflight_panel(predictor)
        with st.expander("Instructions and limitations"):
            st.markdown(
                "1. Choose a clear image of a leaf or plant part.\n"
                "2. Review the prediction, confidence, and heatmap together.\n"
                "3. Treat the result as an educational screening aid and confirm symptoms with a qualified expert.\n\n"
                "The model was evaluated on a controlled PlantVillage-derived test set, not real farm photographs. "
                "The project test accuracy was 86.125% on 3,092 held-out images; the >90% target was not achieved. "
                "Near-duplicate or related plant captures may still cross dataset splits."
            )
        render_mobile_nav()
        return

    st.markdown('<div class="image-label">INPUT SPECIMEN</div>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)
    render_metadata_strip(uploaded, image)
    if not st.session_state["screening_requested"]:
        if st.button("Run screening", type="primary", key="run_screening", use_container_width=False):
            st.session_state["screening_requested"] = True
            st.rerun()
        st.caption("The model runs only after you start screening.")
        render_preflight_panel(predictor)
        render_mobile_nav()
        return

    raw_upload = uploaded.getvalue()
    raw_hash = hashlib.sha256(raw_upload).hexdigest()
    cached = st.session_state.get("screening_cache")
    if cached and cached.get("raw_hash") == raw_hash:
        prediction = cached["prediction"]
        gradcam = cached["gradcam"]
    else:
        try:
            with st.spinner("Reading the leaf and preparing the attention map…"):
                prediction = predictor.predict_bytes(raw_upload, image)
                gradcam = predictor.gradcam_bytes(raw_upload, prediction.class_index, image)
        except Exception:
            st.error("The image could not be processed safely. Try another supported image.")
            render_mobile_nav()
            return
        st.session_state["screening_cache"] = {"raw_hash": raw_hash, "prediction": prediction, "gradcam": gradcam}

    st.markdown('<div class="section-heading result-heading"><div><div class="panel-kicker">02 / REVIEW YOUR RESULT</div><h2>What the model found</h2></div><span>MODEL SCREENING</span></div>', unsafe_allow_html=True)
    result_col, guidance_col = st.columns([1.15, 0.85], gap="large")
    with result_col:
        render_result_panel(prediction, gradcam)
    with guidance_col:
        if is_healthy(prediction.class_name):
            st.info(educational_guidance(prediction.class_name))
        else:
            st.warning(educational_guidance(prediction.class_name))

    render_attention_section(image, gradcam)
    st.markdown(
        '<div class="review-footer"><span>RESPONSIBLE REVIEW</span><strong>Confirm symptoms with a qualified agricultural expert or local authority before treatment decisions.</strong></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Instructions and limitations"):
        st.markdown(
            "- Use a clear, well-lit image and review more than one view when possible.\n"
            "- This closed-set classifier can return a supported label for an unsupported plant, unrelated image, or unfamiliar disease.\n"
            "- Confidence is an uncalibrated heuristic score; it is not a reliable out-of-scope detector.\n"
            "- Confirm symptoms with a qualified agricultural expert or local authority before treatment decisions.\n"
            "- The app keeps uploads in memory for the current interaction and does not intentionally persist them."
        )
    render_mobile_nav()


if __name__ == "__main__":
    main()
