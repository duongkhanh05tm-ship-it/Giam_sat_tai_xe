# Giam_Sat_Tai_Xe (Nhóm 13)

Bài báo cáo kết thúc học phần **Học máy** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.

> **Trạng thái hiện tại (`DMS-EVAL-01`, nhánh `dms-eval-01`, checkpoint `DMS_EVAL_01_READY_FOR_REVIEW`):**
> - **EAR Computer Vision Baseline (`DMS-BASE-03`, `b0835ea`):** MediaPipe Tasks API (`FaceLandmarker`), adaptive calibration (tối đa `10` giây, phím `C`), cảnh báo 3 cấp (`1.2s / 2.0s / 4.0s`), recovery `0.5s`, phát hiện frame đen và cửa sổ OpenCV resize/maximize/fullscreen giữ tỷ lệ.
> - **Mô hình HOG + Linear SVM đóng băng (`DMS-ML-02`, `0cdcc50`):** Huấn luyện trên MRL Eye Dataset (gần hồng ngoại IR — `59,506` Train / `12,654` Val), Locked IR Test (`12,667` ảnh / `5` subjects): `Accuracy = 85.03%`, `Macro F1 = 0.8500`, `CLOSED Recall = 79.28%`, `ROC-AUC = 0.9334`. **Tách biệt hoàn toàn khỏi kết quả RGB.**
> - **Tích hợp SVM thời gian thực & UX (`DMS-ML-03` / `DMS-ML-03B`, `06f2410`):** Cắt Eye ROI giải phẫu (`R0`), nạp mô hình đóng băng 1 lần có xác minh SHA-256, âm thanh 3 cấp kéo dài trên 1 worker duy nhất, Việt hóa HUD Unicode sắc nét, bộ khởi chạy Windows tối giản (`setup.bat`, `run.bat`).
> - **Đánh giá Độc lập Cuối cùng trên 2 Locked RGB Tests (`DMS-EVAL-01`, one-shot không tuning — `docs/evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md`):**
>   - **Eyeblink8 Locked Test (`RGB_DAYTIME`, `2` chủ thể mới `EB8_S3/EB8_S4`, `4` video gồm `vid11_glasses`, `29,627` dòng nhãn, `186` blinks):** **`Hybrid H3a + C1`** đạt **`Macro F1 (Pen) = 0.8448`** (`+6.74 pp` vs `EAR+C1` `0.7774`, `+11.98 pp` vs `SVM R0` `0.7250`), `CLOSED Rec (+UNK) = 99.00%`, `OPEN FPR = 2.08%` (`-43.9%`), `Blink F1 = 0.9231`, `FA = 3` (`0.18/phút`, `-50%`).
>   - **NITYMED+FL3D Held-out Test (`RGB_NIGHT_REAL_CAR`, `8` chủ thể mới, `19` video xe thật ban đêm, `70` sự kiện `>= 1.2s`):** **`Hybrid H3a + C1`** đạt **`Macro F1 (Pen) = 0.9431`** (`+3.34 pp` vs `EAR+C1` `0.9097`, `+16.08 pp` vs `SVM R0` `0.7823`), `CLOSED Rec (+UNK) = 95.28%`, `OPEN FPR = 3.82%` (`-57.9%`), **`Prolonged Recall = 64/70 (91.4%)`** (`L2=27/32`, `L3=1/2`), **`Confirmed OPEN FA = 5` (`0.28/phút`, `-61.5%` vs EAR)**.
>   - **Hiệu năng runtime (video công khai, `artifacts/evaluation/runtime_benchmark.json`):** `Hybrid H3a + C1` đạt **`68.27 FPS`** headless 480p / **`50.06 FPS`** (`med 19.67ms`, `p95 22.28ms`) với HUD tiếng Việt + 2 ROI + letterbox 1080p, và **`34.84 FPS`** (`med 26.57ms`) từ nguồn 720p (`alerts=[1,2,3]`, `recovery=True`, `EOF=True`). `run.bat` mặc định giữ nguyên chờ phê duyệt chuyển sang giai đoạn tiếp theo.

---

## Khởi chạy nhanh trên Windows (Khuyến nghị)

> **An toàn thử nghiệm:** Chỉ thử nghiệm khi ngồi cố định tại bàn/phòng an toàn. **Tuyệt đối không** thử nghiệm khi đang điều khiển phương tiện giao thông. Hệ thống là sản phẩm học phần, không phải thiết bị an toàn ô tô đã được chứng nhận và không đảm bảo đánh thức người đang ngủ.

### Bước 1: Thiết lập môi trường (chỉ cần chạy lần đầu hoặc khi thiếu thư viện)

Nhấp đúp **`setup.bat`** tại thư mục gốc dự án. Script sẽ:
- Kiểm tra Python tương thích (`3.10 – 3.12`) và tạo `.venv` (giữ nguyên `.venv` nếu đã tồn tại, không xóa/ghi đè).
- Hỏi xác nhận `[Y/N]` trước khi cài đặt từ `requirements.txt` và chạy `pip check`.
- Kiểm tra sự tồn tại của các tệp model cục bộ (`models/face_landmarker.task`, `models/eye_state_svm.joblib`, `models/eye_state_svm.metadata.json`) mà không tự tải dataset hay tự huấn luyện lại.

### Bước 2: Mở menu giám sát

Nhấp đúp **`run.bat`** tại thư mục gốc dự án để mở menu đơn giản hóa:

| Phím | Chức năng | Lệnh mặc định tương ứng |
|---|---|---|
| `[1]` | **Giám sát trực tiếp bằng camera** | `main.py --source 0 --mode ear --calibrate --compare --debug-roi` (chạy đồng thời EAR + SVM trên 1 camera & 1 cửa sổ, hiển thị sẵn 2 vùng ảnh mắt trái/phải; EAR điều khiển cảnh báo) |
| `[2]` | **Phân tích video có sẵn** | `main.py --source-prompt --mode ear --compare --debug-roi` (nhập đường dẫn video an toàn, chạy đồng thời EAR + SVM kèm 2 vùng ảnh mắt) |
| `[3]` | **Nghe thử âm thanh cảnh báo** (`Cấp 1 / Cấp 2 / Cấp 3`) | `main.py --test-audio 1|2|3` (không cần webcam hay model) |
| `[0]` | **Thoát** | Thoát sạch |

> **Lưu ý cho thực nghiệm:** Các chế độ tách riêng (`--mode ear`, `--mode svm`, bật/tắt `--compare`, `--debug-roi`) vẫn được giữ đầy đủ qua CLI bên dưới.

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
```

### 4. Chạy toàn bộ kiểm thử tự động (110 tests)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Kiến trúc & Thành phần chính

- `setup.bat` & `run.bat`: Bộ khởi chạy Windows tối giản (kiểm tra môi trường, kiểm tra model theo từng chế độ, menu tiếng Việt, bảo vệ đường dẫn có dấu cách/ký tự đặc biệt).
- `main.py`: Điểm vào CLI hỗ trợ webcam, video (`--source` / `--source-prompt`) và nghe thử âm thanh (`--test-audio`).
- `configs/baseline_config.json` & `src/config.py`: Cấu hình tập trung (EAR, temporal thresholds, âm thanh 3 cấp, ROI/SVM) có kiểm định đầu vào chặt chẽ.
- `src/alert_system.py`: Bộ phát âm thanh cảnh báo 1 worker duy nhất, tổng hợp sóng `float32` có fade-in/out không clipping, cache 3 mẫu giới hạn, ưu tiên ngắt khi tăng cấp và phục hồi.
- `src/localization.py` & `src/unicode_text.py`: Bảng Việt hóa chuẩn cho lớp hiển thị và trình vẽ chữ Unicode tiếng Việt bằng Pillow + cache mặt nạ alpha LRU giới hạn (không cần cài thêm thư viện).
- `src/hud.py` & `src/pipeline.py`: Giao diện HUD tối tương phản cao theo phân cấp thông tin (nhãn trạng thái + màu ngữ nghĩa + số monospace ổn định khung hình) và vòng lặp giám sát chính.
- `src/face_landmarker.py`, `src/video_source.py`, `src/face_metrics.py`, `src/calibration.py`, `src/temporal_detector.py`, `src/session_logger.py`: Nền tảng Computer Vision theo quy tắc R01–R08.
- `src/eye_preprocessing.py`, `src/eye_roi.py`, `src/svm_eye_classifier.py`, `src/eye_fusion.py`, `src/ml_data/`, `src/ml/`: Pipeline dữ liệu MRL, huấn luyện HOG + Linear SVM đóng băng, suy luận thời gian thực và bộ hợp nhất chuẩn duy nhất Hybrid EAR + SVM (`DMS-HYBRID-01`).
- `src/evaluation/`: `external_rgb_adapter.py`, `supplementary_rgb_adapter.py`, `run_external_rgb_experiments.py`, `run_hybrid_dev_experiments.py`, `run_supplementary_robustness.py`, `run_calibration_dev_experiments.py`, `run_locked_rgb_evaluation.py`, `run_runtime_verification.py`, `generate_eval_charts.py`, `rgb_eval.py` & `rgb_annotator.py`.
- `configs/eye_recognition_freeze.json` & `docs/evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md`: Bản đặc tả đóng băng toàn bộ pipeline nhận diện mắt và báo cáo đánh giá độc lập cuối cùng kèm 5 biểu đồ (`artifacts/evaluation/charts/`).
- `tests/`: **110 automated tests** (`34` baseline + `5` MRL dataset + `7` ML training + `6` real-time SVM + `21` audio/concurrency/localization/HUD/Windows launcher + `15` DMS-ML-04 + `9` DMS-HYBRID-01 + `4` DMS-HYBRID-02 + `6` DMS-HYBRID-03 + `3` DMS-EVAL-01 freeze integrity & locked evaluator).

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
