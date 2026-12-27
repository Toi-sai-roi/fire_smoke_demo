# 🔥 Fire and Smoke Detection using Deep Learning

Hệ thống phát hiện lửa và khói từ hình ảnh, video camera theo thời gian thực bằng các mô hình Deep Learning. Dự án sử dụng ba mô hình CNN, MobileNetV2 và YOLOv8n-cls để phân loại hình ảnh thành ba nhóm: **Fire (Lửa), Smoke (Khói), Normal (Bình thường)**.

Ngoài chức năng nhận diện từ hình ảnh, hệ thống còn hỗ trợ giám sát camera trực tiếp và gửi kết quả cảnh báo đến ESP32 thông qua giao thức MQTT.

## 1. Giới thiệu

Dự án được xây dựng nhằm ứng dụng Deep Learning vào bài toán nhận diện cháy và khói, hỗ trợ phát hiện sớm các dấu hiệu nguy hiểm thông qua hình ảnh.

Hệ thống có hai chế độ hoạt động:

- **Image Detection:** Phân tích hình ảnh được tải lên hoặc chụp trực tiếp từ camera.
- **Real-time Detection:** Sử dụng camera để nhận diện liên tục và truyền kết quả cảnh báo đến ESP32 thông qua MQTT.

## 2. Các mô hình sử dụng

Dự án tích hợp ba mô hình học sâu:

| Mô hình | Mô tả |
|---|---|
| CNN v2 | Mạng CNN tự xây dựng với các lớp Conv2D, BatchNorm, ReLU và MaxPooling |
| MobileNetV2 | Kiến trúc CNN tối ưu, sử dụng cho bài toán phân loại hình ảnh |
| YOLOv8n-cls | Mô hình YOLO phiên bản nano dành cho phân loại hình ảnh |

**Các lớp phân loại:**
- `fire`: Lửa
- `smoke`: Khói
- `normal`: Bình thường

## 3. Công nghệ sử dụng

- Python
- PyTorch
- Torchvision
- Ultralytics YOLOv8
- Streamlit
- OpenCV
- NumPy
- Pandas
- Paho MQTT
- Pillow (PIL)

## 4. Cấu trúc thư mục

```text
fire_smoke_demo/
│
├── app.py
├── live.py
├── eda.py
├── eda_17.png
│
├── models/
│   ├── cnn_v2_split2.pt
│   ├── mobilenetv2_split2.pt
│   └── yolov8_best.pt
│
├── data_split_clean/
│   ├── train/
│   ├── val/
│   └── test/
│
├── wokwi/
│   ├── sketch.ino
│   ├── diagram.json
│   └── libraries.txt
│
├── captures/
│   ├── A/
│   └── B/
│
└── README.md
```

*Lưu ý: Thư mục `captures/` và các thư mục phiên A, B được tạo tự động khi lưu ảnh từ camera.*

## 5. Cài đặt

### Yêu cầu

- Python 3.12 (phiên bản đã chạy thử).
- Chế độ nhận diện thời gian thực (`live.py`) cần camera và máy chạy Windows.
- Kết nối Internet nếu sử dụng MQTT broker công khai.

### Bước 1: Clone repository

```bash
git clone https://github.com/Toi-sai-roi/fire_smoke_demo.git
cd fire_smoke_demo
```

### Bước 2: Tạo môi trường ảo

```bash
python -m venv venv
```

Kích hoạt môi trường:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Bước 3: Cài đặt thư viện

```bash
pip install torch torchvision
pip install streamlit ultralytics
pip install opencv-python numpy pandas pillow paho-mqtt
```

### Bước 4: Chuẩn bị mô hình

Ba file trọng số đã huấn luyện đi kèm mã nguồn trong thư mục `models/`, không cần tải thêm:

- `cnn_v2_split2.pt`
- `mobilenetv2_split2.pt`
- `yolov8_best.pt`

Đảm bảo tên file chính xác để chương trình có thể tải mô hình.

## 6. Hướng dẫn sử dụng

Các lệnh dưới đây chạy trong thư mục dự án, sau khi đã kích hoạt môi trường ảo.

### 6.1. Nhận diện từ hình ảnh

Chạy ứng dụng:

```bash
streamlit run app.py
```

Truy cập địa chỉ được Streamlit cung cấp, thông thường là:

```text
http://localhost:8501
```

Các chức năng:

1. Chọn mô hình CNN v2, MobileNetV2 hoặc YOLOv8n-cls.
2. Có thể chọn chế độ so sánh cả ba mô hình.
3. Tải ảnh JPG, JPEG, PNG hoặc chụp ảnh trực tiếp từ camera.
4. Hệ thống tiến hành phân tích và hiển thị kết quả.
5. Hiển thị xác suất dự đoán của ba lớp phân loại.

Kết quả được hiển thị theo ba trạng thái:
- Cảnh báo khi nhận diện lửa.
- Cảnh báo khi nhận diện khói.
- Thông báo bình thường khi không phát hiện dấu hiệu cháy.

Trang **EDA dữ liệu** (chọn ở thanh bên) đọc bộ ảnh trong thư mục `data_split_clean/`, đường dẫn đã được điền sẵn.

### 6.2. Nhận diện thời gian thực

Chạy ứng dụng:

```bash
streamlit run live.py
```

Ứng dụng sử dụng mô hình YOLOv8n-cls để phân loại hình ảnh từ camera liên tục.

Các chức năng cấu hình:

- **Camera Index:** Chọn thiết bị camera.
- **Prediction Interval:** Điều chỉnh số khung hình giữa các lần dự đoán.
- **Smoothing Window:** Làm mượt kết quả bằng trung bình xác suất của các lần dự đoán gần nhất.
- **MQTT:** Bật hoặc tắt gửi kết quả đến ESP32.
- **Confidence Threshold:** Thiết lập ngưỡng tin cậy để gửi cảnh báo.
- **Capture Session:** Chọn phiên lưu ảnh A hoặc B.

Kết quả nhận diện được hiển thị trực tiếp trên giao diện cùng với độ tin cậy và FPS.

### 6.3. Kết nối ESP32 qua MQTT

Hệ thống sử dụng MQTT để truyền trạng thái nhận diện đến ESP32.

Thông tin kết nối mặc định:

| Thông số | Giá trị |
|---|---|
| Broker | test.mosquitto.org |
| Port | 1883 |
| Topic | tung-fire-ml/node01/ai |
| Chu kỳ gửi | 1 giây |

Các trạng thái truyền đi:

- `fire`: Phát hiện lửa.
- `smoke`: Phát hiện khói.
- `normal`: Bình thường.

Khi độ tin cậy của kết quả lửa hoặc khói thấp hơn ngưỡng cấu hình, hệ thống gửi trạng thái `normal` thay vì trạng thái cảnh báo.

Khi tắt camera, chương trình gửi trạng thái `normal` để xóa trạng thái cảnh báo trên ESP32.

**Chạy mô phỏng ESP32 trên Wokwi:**

1. Mở https://wokwi.com/projects/483813859981181953 và bấm nút Start. Mã nguồn cũng có trong thư mục `wokwi/`.
2. Đợi Serial Monitor báo `[MQTT] dang noi broker... OK`.
3. Chạy `streamlit run live.py`, bật **Gửi kết quả sang ESP32** và **Bật camera**, rồi đưa ảnh lửa hoặc khói trước camera.

Tín hiệu từ mô hình AI một mình chỉ bật đèn **vàng** (cần chú ý). Đèn **đỏ** và còi bật khi có thêm một tín hiệu nữa (nhiệt độ từ 40 °C hoặc cảm biến MQ-2 báo khói), hoặc khi nhiệt độ từ 55 °C.

## 7. Lưu ảnh từ camera

Trong chế độ nhận diện thời gian thực, người dùng có thể lưu khung hình hiện tại bằng nút **Lưu frame**.

Ảnh được lưu theo phiên:

```text
captures/
├── A/
│   └── YYYYMMDD_HHMMSS_label.jpg
└── B/
    └── YYYYMMDD_HHMMSS_label.jpg
```

Tên file bao gồm thời gian lưu và nhãn nhận diện tại thời điểm chụp.

## 8. Lưu ý

- Các file trọng số mô hình phải được đặt đúng vị trí trong thư mục `models/`.
- Camera có thể không hoạt động nếu đang được sử dụng bởi ứng dụng khác.
- MQTT broker công khai phụ thuộc vào kết nối Internet và không đảm bảo tính sẵn sàng liên tục.
- Hệ thống là sản phẩm nghiên cứu và thử nghiệm, không thay thế thiết bị báo cháy hoặc hệ thống an toàn phòng cháy chữa cháy chuyên dụng.

## 9. License

Bộ ảnh lấy từ [fire smoke Computer Vision Dataset](https://universe.roboflow.com/fire-p49px/fire-smoke-jgfgk) trên Roboflow Universe (giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), được nhóm gộp và chia lại theo tỷ lệ 70/15/15.

Dự án phục vụ mục đích học tập, nghiên cứu và thử nghiệm ứng dụng Deep Learning trong nhận diện lửa và khói.