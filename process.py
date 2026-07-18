import cv2
from collections import defaultdict, deque
import supervision as sv
from ultralytics import YOLO
import numpy as np
import pandas as pd
from sahi.predict import get_sliced_prediction
from sahi import AutoDetectionModel

# =====================================================================
# KHỞI TẠO MÔ HÌNH TOÀN CỤC
# =====================================================================
MODEL_PATH = "yolov8ft.pt"
yolo_model = YOLO(MODEL_PATH)
class_names = yolo_model.model.names

# Khởi tạo SAHI (Được gọi định kỳ để tiết kiệm tài nguyên)
sahi_model = AutoDetectionModel.from_pretrained(
    model_path=MODEL_PATH,
    model_type='yolov8',
    confidence_threshold=0.25,
    device="cuda"  # Đổi thành "cpu" nếu máy không có GPU rời
)


def process_video_2(
        input_path,
        output_path,
        log_path,
        roi_points,
        frame_callback=None,
        frame_skip=2,  # Tần suất chạy YOLO thường (bỏ qua 1/2 số frame)
        sahi_interval=30,  # Tần suất chạy SAHI (ví dụ: quét 1 lần mỗi 30 frame)
        meter_per_pixel=0.05
):
    source = np.array(roi_points)
    path = input_path
    video_info = sv.VideoInfo.from_video_path(path)

    # Tính toán FPS thực tế sau khi Frame Skipping
    effective_fps = video_info.fps / frame_skip
    byte_track = sv.ByteTrack(frame_rate=int(effective_fps))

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
            # --- 1. KỸ THUẬT FRAME SKIPPING ---
            if frame_id % frame_skip != 0 and last_annotated_frame is not None:
                if frame_callback is not None:
                    frame_callback(last_annotated_frame)
                sink.write_frame(frame=last_annotated_frame)
                frame_id += 1
                continue

            # --- 2. NHẬN DIỆN YOLO MẶC ĐỊNH ---
            result = yolo_model(frame)[0]
            yolo_raw = sv.Detections.from_ultralytics(result)

            # ĐỒNG BỘ HÓA: Tạo lại đối tượng detections sạch sẽ không chứa data dư thừa
            # Việc này khắc phục lỗi ValueError khi gộp với kết quả của SAHI
            detections = sv.Detections(
                xyxy=yolo_raw.xyxy,
                confidence=yolo_raw.confidence,
                class_id=yolo_raw.class_id
            )

            # --- 3. SAHI ĐỊNH KỲ & GIỚI HẠN VÙNG QUÉT (DYNAMIC ROI) ---
            # Chỉ kích hoạt SAHI theo chu kỳ (ví dụ 1 lần/giây đối với video 30fps)
            if frame_id % sahi_interval == 0:
                h, w, _ = frame.shape

                # Giới hạn ROI: Chỉ lấy nửa trên của video (nơi xe ở xa, kích thước bé)
                crop_y1, crop_y2 = 0, int(h / 2)
                crop_x1, crop_x2 = 0, w
                frame_cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]

                # Chạy SAHI trên vùng ảnh nhỏ với overlap cực thấp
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
                    # Ánh xạ tọa độ từ vùng ảnh nửa trên về lại tọa độ màn hình gốc
                    boxes.append([x1 + crop_x1, y1 + crop_y1, x2 + crop_x1, y2 + crop_y1])
                    scores.append(obj.score.value)
                    class_ids.append(obj.category.id)

                if boxes:
                    sahi_detections = sv.Detections(
                        xyxy=np.array(boxes),
                        confidence=np.array(scores),
                        class_id=np.array(class_ids)
                    )
                    # Hợp nhất mượt mà hộp nhận diện của YOLO thường và SAHI
                    detections = sv.Detections.merge([detections, sahi_detections])

            # --- 4. LỌC THEO VÙNG CHỌN & THEO DÕI (TRACKING) ---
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

                    # Bù đắp thời gian do Frame Skipping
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

            # --- 5. VẼ KẾT QUẢ ---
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


def process_video_frame(frame, roi_points, meter_per_pixel=0.05):
    """
    Hàm xử lý nhanh từng khung hình độc lập (Dùng cho nhánh Webcam trực tiếp)
    """
    source = np.array(roi_points)
    result = yolo_model(frame)[0]
    detections = sv.Detections.from_ultralytics(result)
    polygon_zone = sv.PolygonZone(source)
    detections = detections[polygon_zone.trigger(detections)]
    object_count = len(detections) if detections is not None else 0

    annotated_frame = frame.copy()
    annotated_frame = sv.draw_polygon(scene=annotated_frame, polygon=source, color=sv.Color.RED)

    bounding_box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(
        text_thickness=2,
        text_scale=1,
        text_position=sv.Position.TOP_CENTER
    )

    labels = []
    try:
        if detections.class_id is not None:
            for class_id in detections.class_id:
                labels.append(class_names[class_id])
        else:
            labels = ["object"] * len(detections)
    except Exception:
        labels = ["object"] * len(detections)

    annotated_frame = bounding_box_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

    text = f"Objects Count: {object_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness_text = 2
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness_text)
    text_x = annotated_frame.shape[1] - text_width - 30
    text_y = 40
    cv2.putText(annotated_frame, text, (text_x, text_y), font, font_scale, (255, 0, 0), thickness_text, cv2.LINE_AA)

    return annotated_frame, object_count