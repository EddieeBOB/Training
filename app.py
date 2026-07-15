import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from defectlog import clear_counts, load_counts, record_detections

MODEL_PATH = Path(__file__).parent / "runs" / "detect" / "train" / "weights" / "best.pt"
CONF_DEFAULT = 0.444  # best-F1 operating threshold, see README

TEST_ASSETS_DIR = Path(__file__).parent / "test_assets"
SAMPLE_VIDEOS = {
    "Conveyor belt (generic potatoes)": TEST_ASSETS_DIR / "potato_conveyor.mp4",
    "Class coverage demo (all 5 classes)": TEST_ASSETS_DIR / "potato_classes_demo.mp4",
}

MODE_UPLOAD = "Upload image(s)"
MODE_CAMERA = "Camera snapshot"
MODE_VIDEO = "Video (test mode)"


# ---------------------------------------------------------------------------
# Detection + logging helpers, shared by every input mode
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def run_inference(model, image_bgr, conf):
    """Run YOLO on a BGR image, returning (detections, annotated RGB image)."""
    results = model.predict(image_bgr, conf=conf, verbose=False)[0]
    detections = [
        {
            "class_name": results.names[int(box.cls.item())],
            "confidence": float(box.conf.item()),
        }
        for box in results.boxes
    ]
    annotated_rgb = cv2.cvtColor(results.plot(), cv2.COLOR_BGR2RGB)
    return detections, annotated_rgb


def log_defects(class_names) -> int:
    """Record detections and return how many were defect classes (non-Potato)."""
    class_names = list(class_names)
    record_detections(class_names)
    return sum(1 for name in class_names if name != "Potato")


def image_hash(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def frame_changed(frame_bgr, prev_frame_bgr, threshold=2.0) -> bool:
    """True if frame_bgr looks visibly different from prev_frame_bgr.
    Used to avoid re-logging the same defects on every sampled frame of a
    static or paused scene."""
    if prev_frame_bgr is None or frame_bgr.shape != prev_frame_bgr.shape:
        return True
    return cv2.absdiff(frame_bgr, prev_frame_bgr).mean() >= threshold


# ---------------------------------------------------------------------------
# Detect tab - image upload / camera snapshot
# ---------------------------------------------------------------------------

def get_image_files(mode):
    """Return the list of image-like files to run detection on for this mode."""
    if mode == MODE_UPLOAD:
        uploads = st.file_uploader(
            "Upload potato image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
        )
        return uploads or []
    if mode == MODE_CAMERA:
        cam_file = st.camera_input("Take a photo")
        return [cam_file] if cam_file is not None else []
    return []


def process_uploaded_image(uploaded_file, model, conf):
    data = uploaded_file.getvalue()
    file_hash = image_hash(data)
    image = Image.open(uploaded_file).convert("RGB")
    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    detections, annotated_rgb = run_inference(model, image_bgr, conf)

    st.subheader(getattr(uploaded_file, "name", None) or "Camera snapshot")
    col1, col2 = st.columns(2)
    col1.image(image, caption="Original", width="stretch")
    col2.image(annotated_rgb, caption=f"Detections ({len(detections)})", width="stretch")

    if detections:
        st.dataframe(pd.DataFrame(detections)[["class_name", "confidence"]])

    if file_hash in st.session_state.logged_hashes:
        st.caption("Already logged this image.")
        return

    defect_count = log_defects(d["class_name"] for d in detections)
    st.session_state.logged_hashes.add(file_hash)
    if defect_count:
        st.success(f"Logged {defect_count} defect(s).")


def render_image_mode(mode, model, conf):
    for uploaded_file in get_image_files(mode):
        process_uploaded_image(uploaded_file, model, conf)


# ---------------------------------------------------------------------------
# Detect tab - video test mode
# ---------------------------------------------------------------------------

def choose_video_source():
    """Let the user pick a bundled sample video or upload their own.

    Returns (video_path, video_name, cleanup_path). cleanup_path is the path
    of a temp file to delete after processing, or None for bundled samples.
    """
    available_samples = {name: path for name, path in SAMPLE_VIDEOS.items() if path.exists()}
    source_choice = st.radio("Video source", [*available_samples, "Upload your own"])

    if source_choice in available_samples:
        sample_path = available_samples[source_choice]
        return sample_path, sample_path.name, None

    video_upload = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    if video_upload is None:
        return None, None, None

    tmp = tempfile.NamedTemporaryFile(suffix=Path(video_upload.name).suffix, delete=False)
    tmp.write(video_upload.getvalue())
    tmp.close()
    return tmp.name, video_upload.name, tmp.name


def process_video(video_path, model, conf, frame_stride):
    """Step through the video, run detection every Nth frame, and log
    defects once per visibly-changed frame. Updates a live preview as it goes.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    preview = st.empty()
    progress = st.progress(0.0)
    status = st.empty()

    defects_seen = 0
    prev_frame_bgr = None
    frame_idx = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if frame_idx % frame_stride == 0:
            detections, annotated_rgb = run_inference(model, frame_bgr, conf)
            if frame_changed(frame_bgr, prev_frame_bgr):
                defects_seen += log_defects(d["class_name"] for d in detections)
            prev_frame_bgr = frame_bgr
            preview.image(annotated_rgb, caption=f"Frame {frame_idx}", width="stretch")
            status.write(f"Defects logged so far: {defects_seen}")

        progress.progress(min(frame_idx / total_frames, 1.0))
        frame_idx += 1

    cap.release()
    progress.progress(1.0)
    return defects_seen


def render_video_mode(model, conf):
    st.caption("Runs detection frame by frame and tallies every non-Potato (defect) detection seen.")

    video_path, video_name, cleanup_path = choose_video_source()
    frame_stride = st.slider("Process every Nth frame", 1, 15, 3)

    if not video_name or not st.button("Run detection on video", type="primary"):
        return

    defects_seen = process_video(video_path, model, conf, frame_stride)
    if cleanup_path:
        os.unlink(cleanup_path)

    if defects_seen:
        st.success(f"Video processed: logged {defects_seen} defect detection(s).")
    else:
        st.info("Video processed: no defects detected.")


# ---------------------------------------------------------------------------
# Log tab
# ---------------------------------------------------------------------------

def render_log_tab():
    st.header("Defect log")
    counts = load_counts()
    total = sum(counts.values())

    if total == 0:
        st.info("No defects logged yet.")
        return

    cols = st.columns(len(counts) + 1)
    cols[0].metric("Total defects", total)
    for col, (class_name, count) in zip(cols[1:], counts.items()):
        col.metric(class_name, count)

    counts_df = pd.DataFrame(counts.items(), columns=["class_name", "count"]).set_index("class_name")
    st.bar_chart(counts_df)

    csv_bytes = counts_df.reset_index().to_csv(index=False).encode("utf-8")
    st.download_button("Download counts as CSV", csv_bytes, "defect_counts.csv", "text/csv")

    with st.expander("Danger zone"):
        if st.button("Clear defect log"):
            clear_counts()
            st.session_state.logged_hashes = set()
            st.rerun()


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Potato Detection", page_icon="\U0001F954", layout="wide")
st.title("\U0001F954 Potato Detection")

if "logged_hashes" not in st.session_state:
    st.session_state.logged_hashes = set()

model = load_model()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, CONF_DEFAULT, 0.01)
    mode = st.radio("Input source", [MODE_UPLOAD, MODE_CAMERA, MODE_VIDEO])

tab_detect, tab_log = st.tabs(["Detect", "Log"])

with tab_detect:
    if mode in (MODE_UPLOAD, MODE_CAMERA):
        render_image_mode(mode, model, conf)
    elif mode == MODE_VIDEO:
        render_video_mode(model, conf)

with tab_log:
    render_log_tab()
