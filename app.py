import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from process import process_video_2, process_webcam_frame
import os
import cv2
import numpy as np
from PIL import Image
from datetime import datetime
import supervision as sv
from streamlit_image_coordinates import streamlit_image_coordinates
from ultralytics import YOLO
from sahi import AutoDetectionModel

st.set_page_config(page_title="Vehicle Speed Dashboard", layout="centered")
st.title("Vehicle Speed & Count Dashboard")


# --- MODEL CACHING ---
@st.cache_resource
def load_models():
    """
    Load AI models into memory only once to prevent VRAM overflow and Streamlit re-run lag.
    """
    model_path = "yolov8ft.pt"
    yolo = YOLO(model_path)
    sahi = AutoDetectionModel.from_pretrained(
        model_path=model_path,
        model_type='yolov8',
        confidence_threshold=0.25,
        device="cuda"  # Change to "cpu" if running on a machine without a dedicated GPU
    )
    return yolo, sahi


# Load models from cache
yolo_model, sahi_model = load_models()

# --- DIRECTORY SETUP ---
upload_dir = Path("data/uploads")
output_dir = Path("data/outputs")
log_dir = Path("data/logs")

upload_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)
log_dir.mkdir(parents=True, exist_ok=True)

current_time = datetime.now()

# --- SESSION STATE INITIALIZATION ---
if "video_processed" not in st.session_state:
    st.session_state["video_processed"] = False
if "webcam_running" not in st.session_state:
    st.session_state["webcam_running"] = False

video_source = st.radio("Video Source:", ["Upload File", "Live Webcam"])

if video_source == "Upload File":
    uploaded_file = st.file_uploader("Upload video (.mp4 or .avi)", type=["mp4", "avi"])
    if uploaded_file:
        input_path = upload_dir / f'{current_time.strftime("%Y%m%d_%H%M%S")}_{uploaded_file.name}'
        with open(input_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success(f"Uploaded: {uploaded_file.name}")

        # Extract the first frame to select ROI
        cap = cv2.VideoCapture(str(input_path))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            st.error("Failed to read the first frame!")
            st.stop()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ==== Resize frame for ROI selection (Fit screen, maintain aspect ratio) ====
        max_width = 1000
        orig_h, orig_w = frame_rgb.shape[:2]
        if orig_w > max_width:
            scale = max_width / orig_w
            new_w = max_width
            new_h = int(orig_h * scale)
            resized_img = Image.fromarray(frame_rgb).resize((new_w, new_h))
        else:
            scale = 1.0
            resized_img = Image.fromarray(frame_rgb)

        st.write("Click to select exactly 4 points in order on the image to define the ROI.")
        coords = streamlit_image_coordinates(resized_img, key="roi_img")

        # Reset points if a new video is uploaded
        if "last_uploaded" not in st.session_state or st.session_state["last_uploaded"] != uploaded_file.name:
            st.session_state["roi_points"] = []
            st.session_state["last_uploaded"] = uploaded_file.name

        if coords is not None and len(st.session_state["roi_points"]) < 4:
            # Revert click coordinates back to original scale
            x = int(coords["x"] / scale)
            y = int(coords["y"] / scale)
            st.session_state["roi_points"].append([x, y])

        for i, pt in enumerate(st.session_state["roi_points"]):
            st.write(f"Point {i + 1}: {pt}")

        if len(st.session_state["roi_points"]) < 4:
            st.info("Insufficient points. Please continue clicking on the image.")
            st.stop()
        else:
            st.success("Successfully selected 4 ROI points!")
            roi_points = np.array(st.session_state["roi_points"])

            output_path = output_dir / f"annotated_{uploaded_file.name}_{current_time.strftime('%Y%m%d_%H%M%S')}.mp4"
            log_path = log_dir / f"log_{uploaded_file.name.replace('.mp4', '.csv')}"

            # Create an image placeholder and a callback function to display realtime frames
            image_placeholder = st.empty()


            def show_frame_on_web(annotated_frame):
                image_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")


            if st.button("Process and view realtime"):
                with st.spinner("Processing video and streaming realtime..."):
                    process_video_2(
                        input_path=str(input_path),
                        output_path=str(output_path),
                        log_path=str(log_path),
                        roi_points=roi_points,
                        yolo_model=yolo_model,
                        sahi_model=sahi_model,
                        frame_callback=show_frame_on_web
                    )
                st.success("Video processing completed!")

            # Display resulting video
            if output_path.exists() and os.path.getsize(output_path) > 0:
                st.subheader("Video Results")
                with open(output_path, "rb") as video_file:
                    video_bytes = video_file.read()
                st.video(video_bytes)

            # Load logs and charts
            if log_path.exists():
                df = pd.read_csv(log_path)
                count_by_sec = df.groupby("timestamp")["object_id"].nunique()

                st.subheader("Vehicle Count Over Time")
                fig, ax = plt.subplots()
                count_by_sec.plot(ax=ax)
                ax.set_xlabel("Time (Seconds)")
                ax.set_ylabel("Vehicle Count")
                st.pyplot(fig)

                # Download button (Will not trigger re-run for model loading due to caching)
                st.download_button(
                    "Download CSV Log",
                    df.to_csv(index=False),
                    file_name=log_path.name,
                    mime="text/csv"
                )

elif video_source == "Live Webcam":
    st.info("Press 'Start' to open the realtime feed. Press 'Stop' to release the camera.")
    col1, col2 = st.columns(2)
    start = col1.button("Start")
    stop = col2.button("Stop")

    image_placeholder = st.empty()

    if start:
        st.session_state["webcam_running"] = True

    if stop:
        st.session_state["webcam_running"] = False

    if st.session_state["webcam_running"]:
        cap = cv2.VideoCapture(0)

        # Determine actual camera properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 20

        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        if h == 0 or w == 0:  # Fallback resolution
            h, w = 480, 640

        roi_points = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

        # Initialize the global Tracker before the loop to persist IDs
        byte_track = sv.ByteTrack(frame_rate=fps)

        # Initialize VideoWriter before the loop to write directly to disk (prevents RAM bloat)
        now = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_annotated_path = output_dir / f"webcam_annotated_{now}.mp4"
        fourcc_ann = cv2.VideoWriter_fourcc(*'avc1')
        writer_ann = cv2.VideoWriter(str(video_annotated_path), fourcc_ann, fps, (w, h))

        stop_realtime = st.button("Emergency Direct Stop")

        while cap.isOpened() and st.session_state["webcam_running"]:
            ret, frame = cap.read()
            if not ret or stop_realtime:
                st.session_state["webcam_running"] = False
                break

            # Lightweight processing: Detection + ROI + Tracking (No SAHI, No Speed)
            annotated_frame, _ = process_webcam_frame(
                frame=frame,
                roi_points=roi_points,
                yolo_model=yolo_model,
                tracker=byte_track
            )

            # Smoothly update UI
            image_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

            # Write immediately to storage and free from memory
            writer_ann.write(annotated_frame)

        # Cleanup process
        cap.release()
        writer_ann.release()

        if video_annotated_path.exists() and os.path.getsize(video_annotated_path) > 0:
            st.success("Surveillance video successfully saved!")
            with open(video_annotated_path, "rb") as vfile:
                st.video(vfile.read())