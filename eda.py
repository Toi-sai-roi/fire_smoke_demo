import os
import random

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

CLASSES = ["fire", "normal", "smoke"]
VN = {"fire": "Lửa", "normal": "Bình thường", "smoke": "Khói"}
SPLITS = ["train", "val", "test"]
EXTS = (".jpg", ".jpeg", ".png")

# Số ảnh theo báo cáo sau khi loại trùng chéo tập (Bảng 1.2), dùng để vẽ biểu đồ 1 và đối chiếu với dữ liệu thật
REPORT_COUNTS = {
    "train": {"fire": 887, "normal": 674, "smoke": 698},
    "val": {"fire": 194, "normal": 145, "smoke": 150},
    "test": {"fire": 207, "normal": 146, "smoke": 149},
}


@st.cache_data
def list_files(root):
    """Trả về {'train/fire': [đường dẫn ảnh, ...], ...}"""
    out = {}
    for s in SPLITS:
        for c in CLASSES:
            d = os.path.join(root, s, c)
            if os.path.isdir(d):
                out[f"{s}/{c}"] = sorted(
                    os.path.join(d, f) for f in os.listdir(d)
                    if f.lower().endswith(EXTS)
                )
    return out


def all_paths(files, c):
    return [p for s in SPLITS for p in files.get(f"{s}/{c}", [])]


@st.cache_data
def color_stats(root, n):
    files = list_files(root)
    rng = random.Random(0)
    rows = []
    for c in CLASSES:
        paths = all_paths(files, c)
        rng.shuffle(paths)
        for p in paths[:n]:
            try:
                a = np.asarray(
                    Image.open(p).convert("RGB").resize((64, 64)), dtype=np.float32
                )
            except Exception:
                continue
            rows.append({
                "class": c,
                "R": float(a[..., 0].mean()),
                "G": float(a[..., 1].mean()),
                "B": float(a[..., 2].mean()),
                "bright": float(a.mean()),
            })
    return pd.DataFrame(rows)


@st.cache_data
def size_stats(root, n):
    files = list_files(root)
    rng = random.Random(1)
    rows = []
    for c in CLASSES:
        paths = all_paths(files, c)
        rng.shuffle(paths)
        for p in paths[:n]:
            try:
                with Image.open(p) as im:  # chỉ đọc header, không giải mã ảnh
                    w, h = im.size
            except Exception:
                continue
            rows.append({"class": VN[c], "width": w, "height": h})
    return pd.DataFrame(rows)


def render_eda():
    st.header("Phân tích khám phá dữ liệu (EDA)")

    # ---- 1. Phân bố số ảnh (số lấy từ báo cáo, không cần dữ liệu) ----
    st.subheader("1. Phân bố số ảnh theo lớp và theo tập")
    df = pd.DataFrame(REPORT_COUNTS)  # cột = tập, hàng = lớp
    df.index = [VN[c] for c in df.index]
    st.bar_chart(df, horizontal=True)
    total = df.sum(axis=1)
    n_all = int(total.sum())
    st.caption(
        f"Tổng {n_all} ảnh sau khi loại trùng chéo tập. Lửa {total['Lửa']} ({total['Lửa'] / n_all:.1%}), "
        f"Khói {total['Khói']} ({total['Khói'] / n_all:.1%}), "
        f"Bình thường {total['Bình thường']} ({total['Bình thường'] / n_all:.1%}). "
        "Hơi nghiêng về Lửa nhưng chưa lệch nặng; dùng thêm Macro-F1."
    )

    # ---- Đặc trưng thị giác (mục 1.7 trong báo cáo) ----
    st.subheader("Đặc trưng thị giác của lửa và khói")
    st.image(os.path.join(os.path.dirname(__file__), "eda_17.png"),
             use_container_width=True)

    # ---- Chọn thư mục dữ liệu ----
    st.subheader("Thư mục dữ liệu")
    root = st.text_input(
        "Đường dẫn tới thư mục chứa train / val / test",
        # value=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_split_clean"),
        value=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_split_dedup_3250"),
    ).strip().strip('"')
    if not root:
        st.info("Nhập đường dẫn để xem các biểu đồ 2, 3, 4 (cần ảnh thật).")
        return
    if not os.path.isdir(root):
        st.error("Không tìm thấy thư mục này.")
        return

    files = list_files(root)
    if not files:
        st.error(
            "Không thấy ảnh. App đang giả định cấu trúc: "
            "<thư mục>/train|val|test/fire|normal|smoke/*.jpg. "
            "Hãy kiểm tra lại đường dẫn."
        )
        return

    # Đối chiếu số ảnh thật với báo cáo
    diff = []
    for s in SPLITS:
        for c in CLASSES:
            real = len(files.get(f"{s}/{c}", []))
            if real != REPORT_COUNTS[s][c]:
                diff.append(f"{s}/{c}: thật {real}, báo cáo {REPORT_COUNTS[s][c]}")
    n_real = sum(len(v) for v in files.values())
    if diff:
        st.warning("Số ảnh khác báo cáo: " + "; ".join(diff))
    else:
        st.success("Số ảnh khớp báo cáo (Train/Val/Test: 2.259 / 489 / 502).")

    # ---- 2. Lưới ảnh mẫu ----
    st.subheader("2. Ảnh mẫu từng lớp")
    k = st.slider("Số ảnh mỗi lớp", 3, 6, 4)
    seed = st.number_input("Seed lấy mẫu (đổi số để ra ảnh khác)", value=0, step=1)
    rng = random.Random(int(seed))
    for c in CLASSES:
        paths = all_paths(files, c)
        st.markdown(f"**{VN[c]}** ({len(paths)} ảnh)")
        if not paths:
            continue
        pick = rng.sample(paths, min(k, len(paths)))
        cols = st.columns(len(pick))
        for col, p in zip(cols, pick):
            col.image(p, use_container_width=True)

    # ---- 3. Màu sắc và độ sáng ----
    st.subheader("3. Màu sắc và độ sáng theo lớp")
    n = 10**9  # dùng toàn bộ 3.250 ảnh trong data_split_dedup_3250 để đo EDA đồng nhất với báo cáo
    with st.spinner("Đang tính..."):
        cs = color_stats(root, n)
    if cs.empty:
        st.warning("Không đọc được ảnh nào.")
    else:
        mean = cs.groupby("class")[["R", "G", "B"]].mean()
        mean.index = [VN[c] for c in mean.index]
        st.markdown("Giá trị trung bình kênh R, G, B (0–255)")
        st.bar_chart(mean, color=["#e74c3c", "#2ecc71", "#3498db"], stack=False)

        bins = np.linspace(0, 255, 27)
        hist = {}
        for c in CLASSES:
            v = cs.loc[cs["class"] == c, "bright"].to_numpy()
            h = np.histogram(v, bins=bins)[0]
            hist[VN[c]] = 100 * h / h.sum()
        hdf = pd.DataFrame(hist, index=bins[:-1].astype(int))
        st.markdown("Phân bố độ sáng trung bình mỗi ảnh (% số ảnh của lớp)")
        st.line_chart(hdf)
        st.caption(
            "Lửa nghiêng đỏ và tối hơn, Khói gần như xám. "
            "Ba lớp vẫn chồng lấn nhiều nên khó tách chỉ bằng màu và độ sáng. (2)"
        )

    # ---- 4. Kích thước ảnh gốc ----
    st.subheader("4. Kích thước ảnh gốc")
    sz = size_stats(root, 10**9)
    sizes = sorted(set(zip(sz["width"], sz["height"])))
    if len(sizes) == 1:
        w, h = sizes[0]
        st.write(f"Tất cả {len(sz)} ảnh đều có kích thước {w}×{h}.")
    else:
        st.scatter_chart(sz, x="width", y="height", color="class")
    st.caption("Ảnh được đưa về 224×224 cho khớp đầu vào mô hình.")