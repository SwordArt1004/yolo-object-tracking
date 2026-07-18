import cv2
from collections import defaultdict, deque
import supervision as sv
import numpy as np
import pandas as pd
from sahi.predict import get_sliced_prediction


def process_video_2(
        input_path,
        output_path,
        log_path,
        roi_points,
        yolo_model,
        sahi_model,
        frame_callback=None,
        frame_skip=2,  # Frequency of normal YOLO run (skip 1/2 of frames)
        sahi_interval=30,  # SAHI run frequency (e.g., scan once every 30 frames)
        meter_per_pixel=0.05
):
    source = np.array(roi_points)
    path = input_path
    video_info = sv.VideoInfo.from_video_path(path)

    # Calculate effective FPS after Frame Skipping
    effective_fps = video_info.fps / frame_skip
    byte_track = sv.ByteTrack(frame_rate=int(effective_fps))
    class_names = yolo_model.model.names if hasattr(yolo_model, 'model') else yolo_model.names

    thickness = sv.calculate_optimal_line_thickness(resolution_wh=video_info.resolution_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=video_info.resolution_wh)
    bounding_box_annotator = sv.BoxAnnotator(thickness=thickness)
    label_annotator = sv.LabelAnnotator(
        text_thickness=thickness,
        text_scale=text_scale,
        text_position=sv.Position.TOP_CENTER
    )
    trace_annotator = sv.TraceAnnotator(
        thickness=thickness,
        trace_length=int(effective_fps),
        position=sv.Position.BOTTOM_CENTER
    )

    frame_generator = sv.get_video_frames_generator(path)
    polygon_zone = sv.PolygonZone(source)

    coordinates = defaultdict(lambda: deque(maxlen=int(effective_fps)))
    frame_id = 0
    logs = []
    last_annotated_frame = None

    with sv.VideoSink(target_path=output_path, video_info=video_info, codec='avc1') as sink:
        for frame in frame_generator:
            # --- 1. FRAME SKIPPING TECHNIQUE ---
            if frame_id % frame_skip != 0 and last_annotated_frame is not None:
                if frame_callback is not None:
                    frame_callback(last_annotated_frame)
                sink.write_frame(frame=last_annotated_frame)
                frame_id += 1
                continue

            # --- 2. DEFAULT YOLO DETECTION ---
            result = yolo_model(frame)[0]
            yolo_raw = sv.Detections.from_ultralytics(result)

            # SYNCHRONIZATION: Recreate a clean detections object without redundant data
            # This fixes the ValueError when merging with SAHI results
            detections = sv.Detections(
                xyxy=yolo_raw.xyxy,
                confidence=yolo_raw.confidence,
                class_id=yolo_raw.class_id
            )

            # --- 3. PULSED SAHI & DYNAMIC ROI ---
            # Only activate SAHI periodically (e.g., 1 time/sec for 30fps video)
            if frame_id % sahi_interval == 0:
                h, w, _ = frame.shape

                # Dynamic ROI: Only crop the upper half of the video (where objects are far/small)
                crop_y1, crop_y2 = 0, int(h / 2)
                crop_x1, crop_x2 = 0, w
                frame_cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                # Run SAHI on the small cropped area with very low overlap
                sahi_result = get_sliced_prediction(
                    frame_cropped,
                    sahi_model,
                    slice_height=640,
                    slice_width=640,
                    overlap_height_ratio=0.1,
                    overlap_width_ratio=0.1
                )

                boxes, scores, class_ids = [], [], []
                for obj in sahi_result.object_prediction_list:
                    x1, y1, x2, y2 = obj.bbox.to_xyxy()
                    # Map coordinates from the upper half crop back to the original screen coordinates
                    boxes.append([x1 + crop_x1, y1 + crop_y1, x2 + crop_x1, y2 + crop_y1])
                    scores.append(obj.score.value)
                    class_ids.append(obj.category.id)

                if boxes:
                    sahi_detections = sv.Detections(
                        xyxy=np.array(boxes),
                        confidence=np.array(scores),
                        class_id=np.array(class_ids)
                    )
                    # Smoothly merge the detection boxes of standard YOLO and SAHI
                    detections = sv.Detections.merge([detections, sahi_detections])

            # --- 4. ROI FILTERING & TRACKING ---
            detections = detections[polygon_zone.trigger(detections)]
            detections = byte_track.update_with_detections(detections=detections)
            object_count = len(detections)

            time_sec = round(frame_id / video_info.fps, 2)
            labels = []

            for tracker_id, class_id, box in zip(detections.tracker_id, detections.class_id, detections.xyxy):
                x1, y1, x2, y2 = box
                y = (y1 + y2) / 2
                coordinates[tracker_id].append(y)

                if len(coordinates[tracker_id]) < effective_fps / 2:
                    labels.append(f"#{tracker_id} {class_names[class_id]}")
                else:
                    coor_start = coordinates[tracker_id][-1]
                    coor_end = coordinates[tracker_id][0]
                    distance_pixel = abs(coor_start - coor_end)
                    distance_meter = distance_pixel * meter_per_pixel

                    # Compensate time calculation due to Frame Skipping
                    time = (len(coordinates[tracker_id]) * frame_skip) / video_info.fps
                    speed = distance_meter / time * 3.6
                    labels.append(f"#{tracker_id} {class_names[class_id]} {speed:.2f} km/h")

                    logs.append({
                        "frame_id": frame_id,
                        "timestamp": time_sec,
                        "object_id": tracker_id,
                        "speed_kmph": speed,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    })

            # --- 5. ANNOTATION ---
            annotated_frame = frame.copy()
            annotated_frame = sv.draw_polygon(scene=annotated_frame, polygon=source, color=sv.Color.RED)
            annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = bounding_box_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

            text = f"Objects Count: {object_count}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness_text = 2
            (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness_text)
            text_x = annotated_frame.shape[1] - text_width - 30
            text_y = 40
            cv2.putText(annotated_frame, text, (text_x, text_y), font, font_scale, (255, 0, 0), thickness_text,
                        cv2.LINE_AA)

            last_annotated_frame = annotated_frame

            if frame_callback is not None:
                frame_callback(annotated_frame)
            sink.write_frame(frame=annotated_frame)

            frame_id += 1

    if logs:
        df = pd.DataFrame(logs)
        df.to_csv(log_path, index=False)


def process_webcam_frame(frame, roi_points, yolo_model, tracker):
    """
    Fast and lightweight processing for real-time webcam streams.
    Includes Detection + ROI Filtering + Tracking. (No SAHI, No Speed Calculation)
    """
    source = np.array(roi_points)
    class_names = yolo_model.model.names if hasattr(yolo_model, 'model') else yolo_model.names

    # 1. Detection
    result = yolo_model(frame)[0]
    detections = sv.Detections.from_ultralytics(result)

    # 2. ROI Filtering
    polygon_zone = sv.PolygonZone(source)
    detections = detections[polygon_zone.trigger(detections)]

    # 3. Tracking (Update IDs)
    detections = tracker.update_with_detections(detections=detections)
    object_count = len(detections)

    # 4. Annotation
    annotated_frame = frame.copy()
    annotated_frame = sv.draw_polygon(scene=annotated_frame, polygon=source, color=sv.Color.RED)

    bounding_box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(
        text_thickness=2,
        text_scale=1,
        text_position=sv.Position.TOP_CENTER
    )

    labels = []
    for tracker_id, class_id in zip(detections.tracker_id, detections.class_id):
        class_name = class_names[class_id] if class_names else "object"
        labels.append(f"#{tracker_id} {class_name}")

    annotated_frame = bounding_box_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

    # Draw Count Text
    text = f"Objects Count: {object_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness_text = 2
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness_text)
    text_x = annotated_frame.shape[1] - text_width - 30
    text_y = 40
    cv2.putText(annotated_frame, text, (text_x, text_y), font, font_scale, (255, 0, 0), thickness_text, cv2.LINE_AA)

    return annotated_frame, object_count