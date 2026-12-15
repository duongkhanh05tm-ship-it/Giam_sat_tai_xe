# Giam_Sat_Tai_Xe (Nhóm 13)

Bài báo cáo kết thúc học phần **Học máy** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.

> **Trạng thái hiện tại (`DMS-UI-01`, nhánh `dms-ui-01`, checkpoint `DMS_UI_01_READY_FOR_REVIEW`):**
> - **Ứng dụng Desktop Giám sát Tài xế PySide6 (`src/monitoring_engine.py`, `src/ui/*`, `run.bat`):**
>   - Giao diện desktop dark-mode hiện đại tiếng Việt (`PySide6 6.12.1`, không cần cài thêm framework web) với **5 màn hình**: *(1) Giám sát trực tiếp* (mặc định **`Hybrid H3a + C1`** + Hướng đầu `Method A / P2`, chuyển linh hoạt **Cơ bản ↔ Kỹ thuật** kèm 2 vùng ảnh mắt giải phẫu trên 1 pipeline duy nhất), *(2) Phân tích video cục bộ*, *(3) Lịch sử phiên* (đọc bất đồng bộ `logs/session_*.csv`), *(4) Thống kê & Biểu đồ* (Matplotlib nhúng, không tạo số liệu Accuracy/F1 giả trên phiên không nhãn), *(5) Cài đặt & Thông số khoa học đóng băng (chỉ đọc)*.
>   - **Single Canonical Owner:** Trích xuất `MonitoringEngine` dùng chung cho cả PySide6 và CLI OpenCV (`src/pipeline.py`), xác minh khớp 100% theo từng khung hình (`180/180 frames`) với pipeline đóng băng; bộ đệm hiển thị giới hạn `LatestFrameSlot(max_size=1)` không bỏ khung suy luận; dừng worker hợp tác không dùng `QThread.terminate()`.
>   - **Hiệu năng đo được (`QT_QPA_PLATFORM=offscreen`, `artifacts/evaluation/ui_runtime_benchmark.json`):** `41.05–45.89 FPS` (480p `1366×768`), `36.49–37.70 FPS` (720p `1366×768`), `33.99 FPS` (720p `1920×1080` Kỹ thuật, `e2e med 32.62ms`, `render med 7.42ms`, `ui_lag p95 6.24ms`, `dropped=0`), kiểm tra 5 chu kỳ Bắt đầu/Dừng: `delta RSS = +0.11 MB`, `0` OS thread leak (`39 -> 39`). Lưu ý: webcam trực tiếp, loa vật lý và GPU compositing Windows giữ trạng thái `NOT_VERIFIED` đến khi Owner nghiệm thu trực tiếp.
> - **Pipeline Nhận diện Mắt & Hướng đầu Đóng băng (bảo toàn 13/13 SHA-256 checksums, `0` thay đổi thuật toán):**
>   - `Hybrid H3a + C1` (`DMS-EVAL-01`, `424d45a`): `Eyeblink8 Locked Test` (`Macro F1 Pen = 0.8448`, `OPEN FPR = 2.08%`, `Blink F1 = 0.9231`, `FA = 3`), `NITYMED+FL3D Held-out Test` (`Macro F1 Pen = 0.9431`, `Prolonged Rec = 64/70 = 91.4%`, `Confirmed OPEN FA = 5`), `MRL Locked IR Test` (`Acc = 85.03%`, `Macro F1 = 0.8500`, `ROC-AUC = 0.9334`).
>   - `Head Pose Method A + P2 + AlertArbitrator` (`DMS-POSE-01`, `96a5f98`): `AFLW2000-3D` `Mean MAE = 3.08° (Dev) / 3.26° (Test)` trong `±35°` (cảnh báo hướng đầu mặc định tắt theo R05, bật opt-in trong giao diện hoặc `--head-pose`).

---

## Khởi chạy nhanh trên Windows (Khuyến nghị)

> **An toàn thử nghiệm:** Chỉ thử nghiệm khi ngồi cố định tại bàn/phòng an toàn. **Tuyệt đối không** thử nghiệm khi đang điều khiển phương tiện giao thông. Hệ thống là sản phẩm học phần, không phải thiết bị an toàn ô tô đã được chứng nhận và không đảm bảo đánh thức người đang ngủ.

### Bước 1: Thiết lập môi trường (chỉ cần chạy lần đầu hoặc khi thiếu thư viện)

Nhấp đúp **`setup.bat`** tại thư mục gốc dự án. Script sẽ:
- Kiểm tra Python tương thích (`3.10 – 3.12`) và tạo `.venv` (giữ nguyên `.venv` nếu đã tồn tại, không xóa/ghi đè).
- Hỏi xác nhận `[Y/N]` trước khi cài đặt từ `requirements.txt` và chạy `pip check`.
- Kiểm tra sự tồn tại của các tệp model cục bộ (`models/face_landmarker.task`, `models/eye_state_svm.joblib`, `models/eye_state_svm.metadata.json`) mà không tự tải dataset hay tự huấn luyện lại.

### Bước 2: Mở ứng dụng Desktop PySide6

Nhấp đúp **`run.bat`** tại thư mục gốc dự án (hoặc chạy `.\.venv\Scripts\python.exe -m src.ui.app`) để mở trực tiếp **Bảng điều khiển Giám sát Tài xế (PySide6 Desktop Dashboard)**:

| Màn hình | Chức năng chính |
|---|---|
| **1. Giám sát trực tiếp** | Mặc định chạy **`Hybrid H3a + C1`** + Hướng đầu `Method A / P2` (1 camera, 1 pipeline); chọn camera, **Bắt đầu/Dừng**, **Hiệu chuẩn lại (`C`)**, bật/tắt **Âm thanh**, **Overlay**, **Hướng đầu (R05, mặc định tắt)**, **Chế độ kỹ thuật** (hiện 2 vùng ảnh mắt giải phẫu, EAR/SVM margin/Hybrid/Y-P-R), **Toàn màn hình (`F11`/`Esc`)**. |
| **2. Phân tích video** | Chọn tệp video cục bộ (hỗ trợ khoảng trắng & Unicode), tiến trình theo timestamp gốc của video (không bỏ khung suy luận), Tạm dừng/Tiếp tục/Dừng, tùy chọn phát theo tốc độ thực + âm thanh (mặc định tắt). |
| **3. Lịch sử phiên** | Đọc bất đồng bộ nhật ký `logs/session_*.csv`, bảng tóm tắt, khung chi tiết phiên, mở thư mục `logs/`, xuất báo cáo tóm tắt `.txt`. |
| **4. Thống kê** | Biểu đồ Matplotlib tối (phân bố mẫu cảnh báo L1/L2/L3/Hướng đầu, chuỗi thời gian EAR, chuỗi thời gian Yaw/Pitch); có lưu ý khoa học không tính Accuracy/F1 trên phiên không có nhãn. |
| **5. Cài đặt** | Tùy chỉnh an toàn lưu tại `configs/ui_preferences.json` (camera mặc định, âm lượng giới hạn `<= 0.45`, R05 opt-in), nghe thử âm thanh chuẩn (Cấp 1/2/3 & Hướng đầu), xem thông số thuật toán đóng băng (chỉ đọc) & cam kết quyền riêng tư cục bộ 100%. |

> **Lưu ý cho nhà phát triển:** Toàn bộ CLI thực nghiệm (`main.py --mode ear|svm|hybrid ...`, `--test-audio`, `--headless`) vẫn được giữ nguyên vẹn và chia sẻ cùng động cơ suy luận `src/monitoring_engine.py`.

---

## Hệ thống âm thanh cảnh báo 3 cấp (Cấu hình thử nghiệm)

Các ngưỡng thời lượng nhắm mắt liên tục (`1.2s / 2.0s / 4.0s`) và phục hồi mắt mở (`0.5s`) được giữ nguyên từ `DMS-BASE-03` và có thể cấu hình tại `configs/baseline_config.json`:

| Cấp | Ngưỡng nhắm mắt | Dạng âm thanh (Experimental Default) | Thời lượng mẫu | Chu kỳ lặp (start-to-start) | Âm lượng (tối đa `0.45`) |
|---|---|---|---:|---:|---:|
| **L0** | `< 1.2s` | Không phát âm thanh | — | — | — |
| **L1 — Nhắc nhở** | `>= 1.2s` | 2 tiếng dài `880 Hz` (`700ms` + nghỉ `200ms` + `700ms`) | `1.60s` | `3.00s` | `0.28` |
| **L2 — Cảnh báo nguy hiểm** | `>= 2.0s` | Luân phiên cao/thấp `900 / 1200 Hz` (`8 × 250ms`) | `2.00s` | `2.40s` | `0.34` |
| **L3 — Cảnh báo khẩn cấp** | `>= 4.0s` | Còi biến thiên liên tục FM `850 – 1500 Hz` (`4 × 600ms`) | `2.40s` | `2.65s` | `0.40` |

- **Ưu tiên & Ngắt:** Tăng cấp (`L1 -> L2 -> L3`) hoặc phục hồi mắt mở (`clear()`) sẽ ngắt ngay âm thanh cũ trên backend `sounddevice` (không chờ phát hết mẫu cũ, không tạo hàng đợi tồn đọng).
- **Giới hạn fallback `winsound`:** Nếu `sounddevice` không khả dụng, hệ thống chuyển sang `winsound.Beep` chia lát `<= 150ms`; do Win32 `Beep` là lệnh đồng bộ, việc ngắt chỉ xảy ra ở biên lát (không tức thời như `sounddevice`).

---

## Hướng dẫn chạy qua dòng lệnh (CLI cho nhà phát triển)

### 1. Chạy với Webcam & Video

```powershell
# Chế độ EAR baseline kèm hiệu chuẩn thích ứng (không nạp model SVM)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate

# Chế độ SVM thời gian thực (mô hình đóng băng HOG + LinearSVC)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm

# Chế độ Hybrid EAR + Frozen SVM (DMS-HYBRID-01, thử nghiệm qua CLI; run.bat chưa đổi mặc định)
.\.venv\Scripts\python.exe main.py --source 0 --mode hybrid --calibrate --debug-roi

# Chế độ Hybrid kèm giám sát & cảnh báo hướng đầu (DMS-POSE-01, thử nghiệm trên video công khai)
.\.venv\Scripts\python.exe main.py --source "data\external_rgb\nitymed\DSM_Dataset-HDTV720\Microsleep\Female\HDTV720\P1043089_720.mp4" --mode hybrid --calibrate --debug-roi --head-pose --no-audio

# Chế độ so sánh EAR vs SVM (ghi log cả 2; EAR điều khiển cảnh báo)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate --compare

# Chế độ Debug Eye ROI (hiển thị 2 khung cắt mắt giải phẫu, không lưu ảnh)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm --compare --debug-roi

# Phân tích tệp video có sẵn
.\.venv\Scripts\python.exe main.py --source "path\to\sample_video.mp4" --mode ear

# Nghe thử âm thanh cảnh báo (level 1, 2 hoặc 3; không cần webcam/model)
.\.venv\Scripts\python.exe main.py --test-audio 1
.\.venv\Scripts\python.exe main.py --test-audio 2
.\.venv\Scripts\python.exe main.py --test-audio 3

# Tắt âm thanh hoặc tắt ghi log CSV
.\.venv\Scripts\python.exe main.py --source 0 --no-audio --no-log
```

**Phím tắt trong cửa sổ giám sát** (hỗ trợ thay đổi kích thước, phóng to, toàn màn hình và giữ nguyên tỷ lệ khung hình):
- `Q` hoặc `ESC`: Thoát an toàn
- `C`: Hiệu chuẩn lại (re-calibrate EAR & góc đầu trung tính)
- `F`: Bật/tắt toàn màn hình (fullscreen)
- `V`: Bật/tắt vẽ viền mắt
- `R`: Đặt lại bộ đếm phiên

### 2. Phân tích hậu kỳ log phiên & Tải model MediaPipe

```powershell
# Tải model MediaPipe Face Landmarker chính thức (Apache-2.0) nếu chưa có
.\.venv\Scripts\python.exe -m src.model_downloader

# Vẽ biểu đồ phân tích hậu kỳ từ log CSV phiên gần nhất
.\.venv\Scripts\python.exe -m src.analyze_session
```

### 3. Quy trình Dữ liệu & Huấn luyện mô hình (Chỉ chạy qua CLI)

```powershell
# DMS-ML-01: Chuẩn bị & kiểm định MRL Eye Dataset
.\.venv\Scripts\python.exe -m src.ml_data.acquisition
.\.venv\Scripts\python.exe -m src.ml_data.validate_mrl
.\.venv\Scripts\python.exe -m src.ml_data.split_mrl --seed 42
.\.venv\Scripts\python.exe -m src.ml_data.eda_mrl

# DMS-ML-02: Kiểm định toàn vẹn dữ liệu, huấn luyện HOG + LinearSVC và đánh giá Locked Test
.\.venv\Scripts\python.exe -m src.ml.data_integrity
.\.venv\Scripts\python.exe -m src.ml.train_svm --config configs/ml_training_config.json
.\.venv\Scripts\python.exe -m src.ml.evaluate_svm --config configs/ml_training_config.json

# Benchmark hiệu năng pipeline (EAR / SVM / Compare / Unicode HUD / Audio)
.\.venv\Scripts\python.exe -m src.ml.benchmark_pipeline

# DMS-ML-04: Chạy thực nghiệm EAR vs Frozen SVM trên 5 video DEV công khai (Eyeblink8 + Talking Face)
.\.venv\Scripts\python.exe -m src.evaluation.run_external_rgb_experiments --out artifacts/evaluation/external_rgb_dev_experiments.json
# DMS-HYBRID-01: So sánh H0 (EAR A3) vs H1 (SVM R0) vs H2/H3/H4 (Hybrid Fusion) trên 5 video DEV
.\.venv\Scripts\python.exe -m src.evaluation.run_hybrid_dev_experiments --out artifacts/evaluation/hybrid_dev_experiments.json
# DMS-HYBRID-02: Kiểm chứng độ bền vững trên NITYMED+FL3D Dev (nhắm mắt kéo dài & ngáp) và Simuletic DMS
.\.venv\Scripts\python.exe -m src.evaluation.run_supplementary_robustness --out artifacts/evaluation/supplementary_robustness_dev.json
# DMS-HYBRID-03: Benchmark ứng viên hiệu chuẩn bền vững C0..C3 cùng H3a đóng băng trên toàn bộ 30 video Dev
.\.venv\Scripts\python.exe -m src.evaluation.run_calibration_dev_experiments --out artifacts/evaluation/calibration_dev_experiments.json
# DMS-EVAL-01: Đánh giá Độc lập Cuối cùng trên 2 Locked RGB Tests + Benchmark Runtime + Biểu đồ
.\.venv\Scripts\python.exe -m src.evaluation.run_locked_rgb_evaluation --out artifacts/evaluation/locked_rgb_evaluation.json
.\.venv\Scripts\python.exe -m src.evaluation.run_runtime_verification --out artifacts/evaluation/runtime_benchmark.json
.\.venv\Scripts\python.exe -m src.evaluation.generate_eval_charts
# DMS-POSE-01: Benchmark sai số góc đầu AFLW2000-3D (Method A vs B) & khảo sát ổn định 30 video Dev
.\.venv\Scripts\python.exe -m src.evaluation.run_head_pose_dev_evaluation --out artifacts/evaluation/head_pose_evaluation.json
```

### 4. Chạy toàn bộ kiểm thử tự động (128 tests)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Kiến trúc & Thành phần chính

- `setup.bat` & `run.bat`: Bộ khởi chạy Windows tối giản (kiểm tra `.venv`, `PySide6`, `pip check`, model cục bộ; `run.bat` mở trực tiếp ứng dụng desktop PySide6 `python -m src.ui.app`, bảo vệ đường dẫn dấu cách/Unicode).
- `src/monitoring_engine.py`: Động cơ suy luận chuẩn duy nhất (`MonitoringEngine`) dùng chung cho cả PySide6 Desktop và OpenCV CLI (`src/pipeline.py`), bảo toàn tuyệt đối 13 thành phần đóng băng.
- `src/ui/*`: Ứng dụng desktop PySide6 5 màn hình (`app.py`, `main_window.py`, `views_monitoring.py`, `views_analytics.py`, `views_settings.py`, `worker.py` với `LatestFrameSlot(max_size=1)`, `widgets.py`, `theme.py`, `icons.py`, `preferences.py`).
- `main.py`: Điểm vào CLI thực nghiệm hỗ trợ webcam, video (`--source` / `--source-prompt`) và nghe thử âm thanh (`--test-audio`).
- `configs/baseline_config.json` & `src/config.py`: Cấu hình tập trung (EAR, temporal thresholds, âm thanh 3 cấp, ROI/SVM) có kiểm định đầu vào chặt chẽ.
- `src/alert_system.py`: Bộ phát âm thanh cảnh báo 1 worker duy nhất, tổng hợp sóng `float32` có fade-in/out không clipping, cache 3 mẫu giới hạn, ưu tiên ngắt khi tăng cấp và phục hồi.
- `src/localization.py` & `src/unicode_text.py`: Bảng Việt hóa chuẩn cho lớp hiển thị và trình vẽ chữ Unicode tiếng Việt bằng Pillow + cache mặt nạ alpha LRU giới hạn (không cần cài thêm thư viện).
- `src/hud.py` & `src/pipeline.py`: Giao diện HUD tối tương phản cao theo phân cấp thông tin (nhãn trạng thái + màu ngữ nghĩa + số monospace ổn định khung hình) và vòng lặp giám sát chính.
- `src/face_landmarker.py`, `src/video_source.py`, `src/face_metrics.py`, `src/calibration.py`, `src/temporal_detector.py`, `src/session_logger.py`: Nền tảng Computer Vision theo quy tắc R01–R08.
- `src/eye_preprocessing.py`, `src/eye_roi.py`, `src/svm_eye_classifier.py`, `src/eye_fusion.py`, `src/ml_data/`, `src/ml/`: Pipeline dữ liệu MRL, huấn luyện HOG + Linear SVM đóng băng, suy luận thời gian thực và bộ hợp nhất chuẩn duy nhất Hybrid EAR + SVM (`DMS-HYBRID-01`).
- `src/head_pose.py` & `configs/head_pose_freeze.json`: Ước lượng hướng đầu Method A (`transform_matrix`), hiệu chuẩn tư thế trung tính độc lập (`HeadPoseCalibrator`), phát hiện mất tập trung theo thời gian (`HeadDistractionAnalyzer`), và phân xử ưu tiên cảnh báo thống nhất (`AlertArbitrator`).
- `src/evaluation/`: `external_rgb_adapter.py`, `supplementary_rgb_adapter.py`, `run_external_rgb_experiments.py`, `run_hybrid_dev_experiments.py`, `run_supplementary_robustness.py`, `run_calibration_dev_experiments.py`, `run_locked_rgb_evaluation.py`, `run_runtime_verification.py`, `run_head_pose_dev_evaluation.py`, `generate_eval_charts.py`, `rgb_eval.py` & `rgb_annotator.py`.
- `configs/eye_recognition_freeze.json`, `docs/evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md` & `docs/evaluation/HEAD_POSE_EVALUATION.md`: Bản đặc tả đóng băng và báo cáo đánh giá độc lập cuối cùng kèm 5 biểu đồ (`artifacts/evaluation/charts/`).
- `tests/`: **119 automated tests** (`34` baseline + `5` MRL dataset + `7` ML training + `6` real-time SVM + `21` audio/concurrency/localization/HUD/Windows launcher + `15` DMS-ML-04 + `9` DMS-HYBRID-01 + `4` DMS-HYBRID-02 + `6` DMS-HYBRID-03 + `3` DMS-EVAL-01 + `9` DMS-POSE-01 head pose, distraction, arbitration & frozen eye parity).

---

## Xử lý sự cố thường gặp

- **Thiếu `.venv`:** Chạy `setup.bat` để tạo môi trường ảo và kiểm tra thư viện.
- **Thiếu `models/face_landmarker.task`:** Chạy `.\.venv\Scripts\python.exe -m src.model_downloader`.
- **Thiếu `models/eye_state_svm.joblib`:** Chế độ giám sát mặc định (EAR + SVM) trong `run.bat` yêu cầu cả hai model; nhà phát triển vẫn có thể chạy chế độ EAR thuần qua CLI (`main.py --source 0 --mode ear --calibrate`) hoặc tái lập model SVM bằng `src.ml.train_svm`.
- **Không mở được webcam / hình đen:** Đảm bảo không có ứng dụng khác chiếm webcam và kiểm tra nắp che camera; HUD sẽ báo rõ *"Không có hình ảnh camera"* thay vì đếm nhầm thời gian nhắm mắt.
- **Không nghe thấy âm thanh:** Kiểm tra loa Windows và chạy mục `[3]` trong `run.bat` (`--test-audio 1|2|3`). Nếu máy không có thiết bị âm thanh, hệ thống tự chuyển sang chế độ cảnh báo hình ảnh (`visual_only`) mà không bị lỗi dừng chương trình.

---

## Tài liệu liên quan

- [Báo cáo nghiên cứu mã nguồn mở](docs/research/REPOSITORY_REVIEW.md)
- [Báo cáo kiểm định & chia tập MRL Eye Dataset (DMS-ML-01)](docs/research/MRL_DATASET_REVIEW.md)
- [Báo cáo huấn luyện & đánh giá HOG + Linear SVM (DMS-ML-02)](docs/implementation/ML_TRAINING_REPORT.md)
- [Quy trình thực nghiệm & gán nhãn RGB (DMS-ML-04)](docs/evaluation/RGB_EVALUATION_PROTOCOL.md)
- [Báo cáo tích hợp SVM thời gian thực & sẵn sàng RGB (DMS-ML-03)](docs/implementation/SVM_RUNTIME_INTEGRATION.md)
- [Báo cáo tích hợp Baseline (DMS-BASE-01)](docs/implementation/BASELINE_INTEGRATION.md)
- [Thông báo bản quyền & mã nguồn bên thứ ba](THIRD_PARTY_NOTICES.md)
- [Tiến độ dự án](PROGRESS.md)
