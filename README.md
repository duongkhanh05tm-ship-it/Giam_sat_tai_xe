# Giam_Sat_Tai_Xe (Nhóm 13)

Bài báo cáo kết thúc học phần **Học máy** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.

> **Trạng thái hiện tại (`DMS-ML-03`, nhánh `dms-ml-03`):**
> - **EAR Computer Vision Baseline (`DMS-BASE-03`, `b0835ea`):** Chạy trên MediaPipe Tasks API (`FaceLandmarker`), adaptive calibration (tối đa `10` giây, phím `c`), cảnh báo âm thanh 3 cấp (`1.2s / 2.0s / 4.0s`) trên 1 worker duy nhất, recovery `0.5s`, phát hiện frame đen và cửa sổ OpenCV resize/fullscreen giữ tỷ lệ. **Được giữ nguyên làm đối chứng** (manual seated verification vẫn đang chờ Owner nghiệm thu).
> - **Mô hình HOG + Linear SVM đóng băng (`DMS-ML-02`, `0cdcc50`):** Huấn luyện trên MRL Eye Dataset (gần hồng ngoại IR — `59,506` Train / `12,654` Val), Locked Test (`12,667` ảnh / `5` subjects): `Accuracy = 85.03%`, `Macro F1 = 0.8500`, `CLOSED Recall = 79.28%`, `ROC-AUC = 0.9334`. **Các số liệu này thuộc ảnh IR, không chứng minh hiệu năng webcam RGB.**
> - **Tích hợp thời gian thực (`DMS-ML-03`):** Đã tích hợp cắt Eye ROI giải phẫu có căn chỉnh roll (`src/eye_roi.py`), nạp mô hình đóng băng 1 lần có kiểm tra SHA-256 (`src/svm_eye_classifier.py`), chế độ CLI `--mode ear`, `--mode svm`, `--compare` / `--shadow-svm`, `--debug-roi`, logging `dms_ml_03_v1` và benchmark pipeline. **Chưa triển khai Hybrid Fusion hoàn chỉnh (`DMS-ML-04`).**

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
- `src/eye_roi.py` & `src/svm_eye_classifier.py`: Cắt vuông vùng mắt giải phẫu có căn chỉnh roll cục bộ, cổng chất lượng ROI thử nghiệm, nạp mô hình SVM đóng băng 1 lần có xác minh SHA-256 và tổng hợp 2 mắt (`DMS-ML-03`).
- `src/ml_data/`: Pipeline tải an toàn, kiểm định streaming, chia tập độc lập chủ thể (`seed=42`) và EDA cho MRL Eye Dataset (`DMS-ML-01`).
- `src/ml/` & `configs/ml_training_config.json`: Data Integrity Gate, trích xuất HOG có memmap cache resumable, huấn luyện `LinearSVC` phân giai đoạn, Model Freeze Gate, đánh giá Locked Test và benchmark pipeline (`DMS-ML-02`, `DMS-ML-03`).
- `tests/`: Bộ kiểm thử tự động `unittest` (**52 tests**: 34 baseline + 5 MRL dataset + 7 HOG+SVM training + 6 real-time SVM integration).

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
# Chạy webcam chế độ EAR baseline kèm hiệu chuẩn thích ứng (tối đa 10 giây, không nạp SVM)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate

# Chạy webcam chế độ SVM thời gian thực (mô hình đóng băng HOG + LinearSVC)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm

# Chạy chế độ so sánh EAR vs SVM (ghi log cả 2; EAR điều khiển cảnh báo)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate --compare

# Chạy chế độ Debug Eye ROI (hiển thị 2 khung cắt mắt giải phẫu, không lưu ảnh)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm --compare --debug-roi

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

### 6. Chạy kiểm thử tự động (52 tests)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Tài liệu liên quan

- [Báo cáo nghiên cứu mã nguồn mở](docs/research/REPOSITORY_REVIEW.md)
- [Báo cáo kiểm định & chia tập MRL Eye Dataset (DMS-ML-01)](docs/research/MRL_DATASET_REVIEW.md)
- [Báo cáo huấn luyện & đánh giá HOG + Linear SVM (DMS-ML-02)](docs/implementation/ML_TRAINING_REPORT.md)
- [Báo cáo tích hợp SVM thời gian thực & sẵn sàng RGB (DMS-ML-03)](docs/implementation/SVM_RUNTIME_INTEGRATION.md)
- [Báo cáo tích hợp Baseline (DMS-BASE-01)](docs/implementation/BASELINE_INTEGRATION.md)
- [Thông báo bản quyền & mã nguồn bên thứ ba](THIRD_PARTY_NOTICES.md)
- [Tiến độ dự án](PROGRESS.md)
