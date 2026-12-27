import os
import torch
import torch.nn as nn
import pandas as pd
import streamlit as st
from eda import render_eda
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FILES = {
    "CNN v2": "cnn_v2_split2.pt",
    "MobileNetV2": "mobilenetv2_split2.pt",
    "YOLOv8n-cls": "yolov8_best.pt",
}
CLASSES = ["fire", "normal", "smoke"]
VN = {"fire": "Lửa", "normal": "Bình thường", "smoke": "Khói"}

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))


@st.cache_resource
def load_cnn():
    m = nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128), block(128, 256),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(0.4), nn.Linear(256, 3))
    m.load_state_dict(torch.load(os.path.join(MODEL_DIR, FILES["CNN v2"]), map_location="cpu"))
    return m.eval()


@st.cache_resource
def load_mobilenet():
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, 3)
    m.load_state_dict(torch.load(os.path.join(MODEL_DIR, FILES["MobileNetV2"]), map_location="cpu"))
    return m.eval()


@st.cache_resource
def load_yolo():
    return YOLO(os.path.join(MODEL_DIR, FILES["YOLOv8n-cls"]))


def predict(name, img):
    """Trả về dict {lớp: xác suất}."""
    if name == "YOLOv8n-cls":
        r = load_yolo().predict(img, imgsz=224, verbose=False)[0]
        p = r.probs.data.cpu().numpy()
        return {r.names[i]: float(p[i]) for i in range(len(p))}
    model = load_cnn() if name == "CNN v2" else load_mobilenet()
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        p = model(x).softmax(1)[0].numpy()
    return {c: float(p[i]) for i, c in enumerate(CLASSES)}


def show_result(probs):
    top = max(probs, key=probs.get)
    msg = f"{VN[top]} ({probs[top]:.1%})"
    if top == "fire":
        st.error(f"🔥 CẢNH BÁO: {msg}")
    elif top == "smoke":
        st.warning(f"💨 Phát hiện khói: {msg}")
    else:
        st.success(f"✅ {msg}")
    df = pd.DataFrame({"Xác suất": [probs[c] for c in CLASSES]},
                      index=[VN[c] for c in CLASSES])
    st.bar_chart(df)


# ---------------- Giao diện ----------------
st.set_page_config(page_title="Phát hiện cháy và khói", layout="centered")
st.title("🔥 Phát hiện cháy và khói từ hình ảnh")
st.caption("Demo 3 mô hình học sâu: CNN tự build, MobileNetV2, YOLOv8n-cls")
page = st.sidebar.radio("Trang", ["Nhận diện", "EDA dữ liệu"])
if page == "EDA dữ liệu":
    render_eda()
    st.stop()
    
missing = [f for f in FILES.values() if not os.path.exists(os.path.join(MODEL_DIR, f))]
if missing:
    st.error(f"Thiếu file model trong thư mục models: {missing}")
    st.stop()

choice = st.sidebar.radio("Mô hình", list(FILES) + ["So sánh cả 3 model"])

img = None
tab_up, tab_cam = st.tabs(["Tải ảnh lên", "Chụp từ camera"])
with tab_up:
    f = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png"])
    if f:
        img = Image.open(f).convert("RGB")
with tab_cam:
    c = st.camera_input("Chụp ảnh")
    if c:
        img = Image.open(c).convert("RGB")  # nếu có cả hai thì ảnh chụp được ưu tiên

if img is not None:
    st.image(img, caption="Ảnh đầu vào", use_container_width=True)
    with st.spinner("Đang chạy mô hình..."):
        if choice == "So sánh cả 3 model":
            rows = []
            for name in FILES:
                probs = predict(name, img)
                top = max(probs, key=probs.get)
                rows.append({"Mô hình": name, "Dự đoán": VN[top], "Độ tự tin": f"{probs[top]:.1%}"})
            st.table(pd.DataFrame(rows))
        else:
            show_result(predict(choice, img))