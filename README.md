# Giam_Sat_Tai_Xe (Nhóm 13)

Bài báo cáo kết thúc học phần **Học máy** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.

> **Trạng thái hiện tại (`DMS-ML-02`):**
> - **EAR Computer Vision Baseline (`DMS-BASE-03`, commit `b0835ea`):** Đã tích hợp **MediaPipe Tasks API (`FaceLandmarker`)**, hiệu chuẩn **adaptive calibration** (tối đa `10` giây, phím `c`), cảnh báo âm thanh 3 cấp tăng dần (`1.2s / 2.0s / 4.0s`) trên 1 worker duy nhất, cơ chế phục hồi `0.5s`, phát hiện frame đen và cửa sổ OpenCV hỗ trợ phóng to/fullscreen giữ tỷ lệ. Baseline này được **giữ nguyên để đối chứng thực nghiệm** (vẫn đang chờ hoàn tất các kịch bản manual seated verification).
> - **Mô hình Học máy HOG + Linear SVM (`DMS-ML-02`, nhánh `dms-ml-02`):** Đã hoàn tất Data Integrity Gate (kèm kiểm tra decoded-pixel), huấn luyện phân giai đoạn trên MRL Eye Dataset (ảnh hồng ngoại IR — `59,506` Train / `12,654` Val), Model Freeze Gate và đánh giá độc lập duy nhất một lần trên Locked Test (`12,667` ảnh / `5` chủ thể: `Macro F1 = 0.8500`, `ROC-AUC = 0.9334`, `1-eye median = 1.054 ms`). **Chưa tích hợp SVM vào webcam runtime** (dự kiến triển khai và kiểm chứng IR→RGB ở `DMS-ML-03`).

---

## Kiến trúc & Thành phần hiện có

- `main.py`: Điểm vào dòng lệnh (CLI) hỗ trợ cả webcam và tệp video.
- `configs/baseline_config.json`: Cấu hình tập trung cho ngưỡng thử nghiệm (EAR, thời lượng đóng mắt, cảnh báo, logging).
- `src/face_landmarker.py`: Bộ bọc **MediaPipe Tasks API** (`FaceLandmarker`, `RunningMode.VIDEO`) với timestamp millisecond tăng nghiêm ngặt.
- `src/video_source.py`: Đọc thống nhất webcam (đồng hồ monotonic độ phân giải cao) và video file (timestamp nguồn + fallback theo FPS).
- `src/face_metrics.py`: Tính toán EAR 2 mắt (có bảo vệ chia 0), MAR vành môi trong (đã sửa lỗi từ baseline A1) và ước lượng Head Pose tương thích NumPy 2.x.
- `src/calibration.py`: Hiệu chuẩn đầu phiên theo trimmed median cho EAR cá nhân hóa và góc đầu trung tính (R04/R05).
- `src/temporal_detector.py`: Bộ phân tích hành vi theo thời gian thực (tách biệt trạng thái theo R01–R03, phân biệt chớp mắt ngắn với nhắm mắt kéo dài, không cộng thời gian `TRACKING_LOST`).
- `src/alert_system.py`: Cảnh báo âm thanh không chặn luồng bằng `sounddevice` (tổng hợp sóng sine NumPy, fallback `winsound`), ưu tiên leo thang mức cảnh báo.
- `src/session_logger.py` & `src/analyze_session.py`: Ghi log CSV theo chu kỳ/sự kiện + metadata JSON và vẽ biểu đồ hậu kỳ.
- `src/hud.py` & `src/pipeline.py`: Hiển thị HUD OpenCV tách biệt trạng thái và điều phối vòng lặp xử lý (giữ nguyên làm baseline đối chứng).
- `src/eye_preprocessing.py`: Module tiền xử lý ảnh mắt dùng chung (hỗ trợ rõ ràng `GRAY`/`BGR`/`RGB`, resize, chuẩn hóa per-image, bảo vệ ảnh lỗi/đồng nhất).
- `src/ml_data/`: Pipeline tải an toàn, kiểm định streaming, chia tập độc lập chủ thể (`seed=42`) và EDA cho MRL Eye Dataset (`DMS-ML-01`).
- `src/ml/` & `configs/ml_training_config.json`: Data Integrity Gate, trích xuất HOG có memmap cache resumable, huấn luyện `LinearSVC` phân giai đoạn, Model Freeze Gate, đánh giá Locked Test và benchmark offline (`DMS-ML-02`).
- `tests/`: Bộ kiểm thử tự động `unittest` (**46 tests**: 34 baseline + 5 MRL dataset + 7 HOG+SVM pipeline).

---

## Cài đặt & Chuẩn bị model

Môi trường sử dụng virtual environment có sẵn `.venv` (Python 3.12.8, OpenCV 5.1.0, MediaPipe 1.3.0, NumPy 2.5.5, scikit-learn 1.10.0, scikit-image 0.26.0, sounddevice 0.5.6).

Nếu chưa có tệp model `models/face_landmarker.task`, tải từ nguồn chính thức MediaPipe (Apache-2.0):

```powershell
.\.venv\Scripts\python.exe -m src.model_downloader
```

---

## Hướng dẫn chạy

> **An toàn thử nghiệm:** Chỉ thử nghiệm khi ngồi cố định tại bàn/phòng an toàn. **Tuyệt đối không** thử nghiệm khi đang điều khiển phương tiện giao thông.

### 1. Chạy với Webcam

```powershell
# Chạy webcam mặc định (index 0)
.\.venv\Scripts\python.exe main.py --source 0

# Chạy kèm hiệu chuẩn EAR cá nhân hóa thích ứng đầu phiên (tối đa 10 giây, khuyến nghị)
.\.venv\Scripts\python.exe main.py --source 0 --calibrate

# Chạy không bật âm thanh hoặc không ghi log CSV
.\.venv\Scripts\python.exe main.py --source 0 --no-audio --no-log
```

Phím tắt trong cửa sổ hiển thị (hỗ trợ thay đổi kích thước, maximize và giữ nguyên tỷ lệ khung hình): `q` hoặc `ESC` để thoát an toàn, `c` để hiệu chuẩn lại (re-calibrate), `f` để bật/tắt fullscreen, `r` để đặt lại bộ đếm phiên, `v` để bật/tắt viền mắt.

### 2. Chạy với tệp Video có sẵn

```powershell
.\.venv\Scripts\python.exe main.py --source path\to\sample_video.mp4
```

### 3. Phân tích hậu kỳ log phiên

```powershell
.\.venv\Scripts\python.exe -m src.analyze_session
```

### 4. Chuẩn bị & Kiểm định MRL Eye Dataset (`DMS-ML-01`)

```powershell
# Tải và giải nén an toàn (kiểm tra Zip Slip) vào data/raw/mrl_eye/
.\.venv\Scripts\python.exe -m src.ml_data.acquisition

# Kiểm định toàn bộ ảnh, phát hiện trùng lặp và sinh manifest CSV
.\.venv\Scripts\python.exe -m src.ml_data.validate_mrl

# Chia tập độc lập chủ thể tái lập (seed=42) + kiểm tra leakage
.\.venv\Scripts\python.exe -m src.ml_data.split_mrl --seed 42

# Sinh biểu đồ EDA
.\.venv\Scripts\python.exe -m src.ml_data.eda_mrl
```

### 5. Huấn luyện & Đánh giá HOG + Linear SVM (`DMS-ML-02`, trên MRL IR)

> **Lưu ý:** Mô hình hiện tại được huấn luyện trên **MRL Eye Dataset (ảnh mắt hồng ngoại IR)** và **chưa tích hợp vào webcam runtime**. Binary `models/eye_state_svm.joblib` được gitignore; chạy các lệnh dưới đây để tái tạo cục bộ.

```powershell
# Kiểm định toàn vẹn dữ liệu & decoded-pixel leakage gate
.\.venv\Scripts\python.exe -m src.ml.data_integrity

# Huấn luyện phân giai đoạn (Train/Val) và Model Freeze Gate
.\.venv\Scripts\python.exe -m src.ml.train_svm --config configs/ml_training_config.json

# Đánh giá duy nhất một lần trên Locked Test + offline benchmark + biểu đồ
.\.venv\Scripts\python.exe -m src.ml.evaluate_svm --config configs/ml_training_config.json
```

### 6. Chạy kiểm thử tự động (46 tests)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Tài liệu liên quan

- [Báo cáo nghiên cứu mã nguồn mở](docs/research/REPOSITORY_REVIEW.md)
- [Báo cáo kiểm định & chia tập MRL Eye Dataset (DMS-ML-01)](docs/research/MRL_DATASET_REVIEW.md)
- [Báo cáo huấn luyện & đánh giá HOG + Linear SVM (DMS-ML-02)](docs/implementation/ML_TRAINING_REPORT.md)
- [Báo cáo tích hợp Baseline (DMS-BASE-01)](docs/implementation/BASELINE_INTEGRATION.md)
- [Thông báo bản quyền & mã nguồn bên thứ ba](THIRD_PARTY_NOTICES.md)
- [Tiến độ dự án](PROGRESS.md)
