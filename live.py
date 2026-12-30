import os
import time
from collections import deque

import cv2
import numpy as np
import paho.mqtt.client as mqtt
import streamlit as st
from ultralytics import YOLO

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolov8_best.pt")
VN = {"fire": "Lửa", "normal": "Bình thường", "smoke": "Khói"}
COLOR = {"fire": (0, 0, 220), "smoke": (0, 140, 255), "normal": (0, 160, 0)}  # BGR
CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
MQTT_HOST = "broker.hivemq.com"
MQTT_PORT = 1883
TOPIC_AI = "tung-fire-ml/node01/ai"  # phải trùng TOPIC_AI trong sketch.ino
SEND_EVERY_S = 1.0  # ESP32 coi như hết báo sau 5s không nhận tin


@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)


@st.cache_resource
def get_mqtt():
    try:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # paho-mqtt 2.x
    except AttributeError:
        c = mqtt.Client()  # paho-mqtt 1.x
    c.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
    c.loop_start()  # chạy nền, tự nối lại khi rớt mạng
    return c


st.set_page_config(page_title="Live - phát hiện cháy và khói", layout="centered")
st.title("🔥 Phát hiện cháy và khói theo thời gian thực")
st.caption("YOLOv8n-cls đọc camera liên tục. Model phân loại cả khung hình, không khoanh vùng lửa.")

cam_index = st.sidebar.number_input("Số thứ tự camera", 0, 5, 0)
every = st.sidebar.slider("Dự đoán mỗi N khung hình", 1, 10, 2)
window = st.sidebar.slider("Làm mượt: trung bình N lần dự đoán gần nhất", 1, 10, 5)
send_mqtt = st.sidebar.checkbox("Gửi kết quả sang ESP32 (MQTT)", value=True)
conf_min = st.sidebar.slider("Ngưỡng tin cậy để gửi báo động", 0.50, 0.99, 0.85, 0.01)
phien = st.sidebar.radio("Lưu frame vào phiên", ["A", "B"], horizontal=True)
if st.sidebar.button("📸 Lưu frame"):
    f = st.session_state.get("last_frame")
    if f is None:
        st.sidebar.warning("Chưa có frame nào, bật camera trước.")
    else:
        folder = os.path.join(CAPTURE_DIR, phien)
        os.makedirs(folder, exist_ok=True)
        lb = st.session_state.get("last_label") or "none"
        path = os.path.join(folder, f"{time.strftime('%Y%m%d_%H%M%S')}_{lb}.jpg")
        cv2.imwrite(path, f)
        st.sidebar.success(f"Đã lưu: {os.path.basename(path)}")
if not os.path.exists(MODEL_PATH):
    st.error(f"Không thấy file model: {MODEL_PATH}")
    st.stop()

model = load_model()
names = model.names  # {0: 'fire', 1: 'normal', 2: 'smoke'}
client = get_mqtt() if send_mqtt else None

run = st.toggle("Bật camera")
frame_box = st.empty()
status_box = st.empty()

if run:
    cap = cv2.VideoCapture(int(cam_index), cv2.CAP_MSMF)
    if not cap.isOpened():
        st.error("Không mở được camera. Đóng app khác đang dùng camera (tab app.py cũ, Zalo, Teams...) rồi thử lại, "
                 "hoặc đổi số thứ tự camera ở thanh bên.")
        st.stop()
    for _ in range(30):
        ok, _f = cap.read()
        if ok:
            break
        time.sleep(0.1)

    history = deque(maxlen=window)
    label, conf = None, 0.0
    n, fps, last = 0, 0.0, time.time()
    last_pub = 0.0
    try:
        while True:
            for _ in range(30):
                ok, frame = cap.read()
                if ok:
                    break
                time.sleep(0.1)
            if not ok:
                st.warning("Không đọc được hình từ camera.")
                break
            n += 1
            st.session_state["last_frame"] = frame.copy()

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3)
            last = now

            if n % every == 0:
                r = model.predict(frame, imgsz=224, verbose=False)[0]
                history.append(r.probs.data.cpu().numpy())
                avg = np.mean(history, axis=0)
                k = int(avg.argmax())
                label, conf = names[k], float(avg[k])
                st.session_state["last_label"] = label
                
                if client is not None and now - last_pub >= SEND_EVERY_S:
                    gui = label if (label == "normal" or conf >= conf_min) else "normal"
                    client.publish(TOPIC_AI, gui)
                    last_pub = now

                if client is None:
                    mq_text = "MQTT tắt"
                else:
                    mq_text = "MQTT ✓" if client.is_connected() else "MQTT ✗ (chưa nối được broker)"
                text = f"**{VN[label]}** ({conf:.0%}) · {fps:.0f} khung hình/giây · {mq_text}"
                {"fire": status_box.error,
                 "smoke": status_box.warning,
                 "normal": status_box.success}[label](text)

            if label:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), COLOR[label], -1)
                cv2.putText(frame, f"{label.upper()} {conf:.0%}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            ok_jpg, buf = cv2.imencode(".jpg", frame)
            if ok_jpg:
                frame_box.image(buf.tobytes(), width="stretch")
    finally:
        if client is not None:
            client.publish(TOPIC_AI, "normal")  # tắt camera thì xoá báo động bên ESP32
        cap.release()