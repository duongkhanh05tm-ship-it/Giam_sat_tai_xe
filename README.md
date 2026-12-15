# Giam_Sat_Tai_Xe (Nhóm 13)

Bài báo cáo kết thúc học phần **Học máy** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.

**DMS-DEMO-01** · [Hướng dẫn trình diễn và số đo startup](docs/evaluation/DMS_DEMO_01.md) · [6 video Dev trong `data/demo_videos/`](data/demo_videos/README.md)

Dùng `run.bat` để khởi chạy với cấu hình webcam Windows đã đo. Camera 0 cho hình xem trước sau 0,70 và 1,14 giây trong hai lượt Qt offscreen. Khi còn dòng **Chưa giám sát**, mô hình đang nạp. Chờ hiệu chuẩn xong trước khi minh họa cảnh báo.

**DMS-UI-02** · Nhánh `dms-ui-02` · [Biên bản kiểm chứng](docs/evaluation/DMS_UI_02.md) · [Ảnh trước/sau và đủ năm màn hình](artifacts/ui_screenshots/ui_02/README.md)

**DMS_UI_02_READY_FOR_REVIEW** · 175/175 test, 13/13 SHA-256 khớp, `pip check` không có xung đột. Benchmark Windows cuối **PARTIAL** với 11/24 lượt. Vòng đầu 720p đạt 22,68–29,60 FPS, dưới mục tiêu 30 FPS.

Bản nền `a549c97` đã được duyệt với trạng thái `DMS_HANDOVER_QA_01_ACCEPTED_WITH_WARNINGS`. Các kết quả [kiểm thử bàn giao](docs/evaluation/HANDOVER_QA_01.md) thuộc bản nền.

`run.bat` mở trực tiếp ứng dụng desktop. Cả hai màn hình giám sát dùng **Hybrid H3a + C1** và ước lượng hướng đầu Method A. CLI mặc định dùng EAR. Hai đường chạy chia sẻ `MonitoringEngine`. Bộ đệm hiển thị giữ một khung mới nhất, còn video ngoại tuyến được suy luận tuần tự theo thời gian nguồn.

**R05** chỉ bật cảnh báo lệch hướng đầu kéo dài theo cấu hình thử nghiệm P2. Mặc định cảnh báo này tắt. Góc đầu mô tả tư thế so với hướng trung tính, không đo hướng nhìn của mắt hoặc mức tập trung nhận thức. Webcam và loa vật lý còn chờ Owner kiểm tra tại bàn an toàn.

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
| **1. Giám sát trực tiếp** | Chọn camera rồi nhấn **Bắt đầu giám sát**. Dùng **Tổng quan** để xem trạng thái và số sự kiện. **Kỹ thuật** hiển thị hai vùng mắt, EAR, biên SVM, quyết định Hybrid, góc đầu, thời gian nhắm mắt và bằng chứng. |
| **2. Phân tích video** | Chọn tệp rồi nhấn **Bắt đầu**. Mặc định xử lý nhanh, tắt âm thanh. Chế độ thời gian thực phát theo dấu thời gian nguồn và tùy chọn âm thanh. Có tạm dừng, tiếp tục, dừng và tổng kết khi hết video. |
| **3. Lịch sử phiên** | Lọc theo nguồn, chọn một dòng để xem chi tiết, mở thư mục hoặc xuất tóm tắt TXT. Đọc CSV bất đồng bộ, tối đa 100 phiên gần nhất. |
| **4. Thống kê** | Các thẻ tổng hợp đếm sự kiện của tất cả phiên đã nạp. Biểu đồ cột đếm mẫu nhật ký cảnh báo của một phiên. Đồ thị EAR, Yaw và Pitch dùng chung trục thời gian, tối đa 600 điểm mỗi phiên. |
| **5. Cài đặt** | Chọn các giá trị mặc định, âm lượng, quyền ghi nhật ký và chế độ phát. Nghe thử sau khi dừng phiên. Mục thuật toán nâng cao chỉ cho đọc và sao chép thông số đóng băng. |

**Phím tắt desktop** · `Ctrl+1` đến `Ctrl+5` chuyển trang, `Tab` di chuyển tiêu điểm, `Space` kích hoạt nút hay công tắc, `C` hiệu chuẩn lại trên trang Giám sát, `F11` mở toàn màn hình và `Esc` trở về. Khi cửa sổ hẹp, thanh bên thu gọn thành biểu tượng có chú thích.

**Viền mắt** · Bật/tắt ngay ở Giám sát hoặc Video. Viền bình thường dùng Muted Teal `#65B8A6` ở độ đục 72%, khử răng cưa và giữ màu khi chớp mắt thông thường. Viền camera và hai vùng mắt dùng chung màu trạng thái. Dải cảnh báo bên dưới ảnh nêu rõ cấp 1, 2 hoặc 3. Xem [ảnh trước](artifacts/ui_screenshots/ui_02/before_1366x768.png) và [sau](artifacts/ui_screenshots/ui_02/live_1366x768.png) ở cùng khung mô phỏng.

`configs/ui_preferences.json` lưu tùy chọn cục bộ của người dùng. Ứng dụng kiểm tra kiểu và giới hạn giá trị trước khi áp dụng vào bản sao cấu hình. Ba tệp `baseline_config.json`, `eye_recognition_freeze.json` và `head_pose_freeze.json` thuộc cấu hình đóng băng, chỉ đọc từ giao diện.

> **Lưu ý cho nhà phát triển:** Toàn bộ CLI thực nghiệm (`main.py --mode ear|svm|hybrid ...`, `--test-audio`, `--headless`) vẫn được giữ nguyên vẹn và chia sẻ cùng động cơ suy luận `src/monitoring_engine.py`.

---

## Hệ thống âm thanh cảnh báo 3 cấp (Cấu hình thử nghiệm)

Các ngưỡng nhắm mắt liên tục (`1.2s / 2.0s / 4.0s`) và phục hồi mắt mở (`0.5s`) thuộc cấu hình đóng băng trong `configs/baseline_config.json`.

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

# Chế độ Hybrid mặc định trên desktop, bật tường minh ở CLI
.\.venv\Scripts\python.exe main.py --source 0 --mode hybrid --calibrate --debug-roi

# Chế độ Hybrid kèm giám sát & cảnh báo hướng đầu (DMS-POSE-01, thử nghiệm trên video công khai)
.\.venv\Scripts\python.exe main.py --source "data\external_rgb\nitymed\DSM_Dataset-HDTV720\Microsleep\Female\HDTV720\P1042787_720.mp4" --mode hybrid --calibrate --debug-roi --head-pose --no-audio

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

**Phím tắt riêng của cửa sổ OpenCV CLI** (hỗ trợ thay đổi kích thước, phóng to, toàn màn hình và giữ nguyên tỷ lệ khung hình):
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

### 3. Quy trình nghiên cứu đã thực hiện

Các lệnh ở mục này mô tả lịch sử tái lập trên môi trường nghiên cứu riêng. Không chạy lại huấn luyện hoặc đánh giá Locked trên bản đã đóng băng. Xem [kết quả đã lưu](docs/evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md). Để kiểm tra bản hiện tại, dùng mục 4.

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
# DMS-POSE-01: Benchmark sai số góc đầu AFLW2000-3D (Method A vs B) & khảo sát ổn định 30 video Dev
.\.venv\Scripts\python.exe -m src.evaluation.run_head_pose_dev_evaluation --out artifacts/evaluation/head_pose_evaluation.json
```

### 4. Kiểm thử hồi quy và kiểm chứng video Dev

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

Các kiểm tra giao diện dùng Qt offscreen và dữ liệu Dev có sẵn. Chạy từng phép đo khi máy rảnh. `--label local` lưu số đo riêng trong `artifacts/evaluation/ui_02/`. Đối chiếu đại diện dùng hai video ngắn đến EOF cùng bốn đoạn Dev. Chạy trong bản sao riêng nếu cần giữ nguyên `dev_parity.json`.

```powershell
.\.venv\Scripts\python.exe -m pip check
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m src.evaluation.run_ui_parity
.\.venv\Scripts\python.exe -m src.evaluation.run_ui_benchmark --label local --rounds 3
$env:QT_QPA_PLATFORM = "windows"
.\.venv\Scripts\python.exe -m src.evaluation.run_ui_benchmark --label local --rounds 3
.\.venv\Scripts\python.exe -m src.evaluation.profile_desktop --label local --isolated
```

Bằng chứng cũ về 36 video và lượt chạy bền thuộc [DMS-HANDOVER-QA-01](docs/evaluation/HANDOVER_QA_01.md). Xem [biên bản UI-02](docs/evaluation/DMS_UI_02.md) để biết điều kiện đo mới, giới hạn DPI và cách chụp ảnh bằng dữ liệu mô phỏng.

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
- `tests/` gồm 128 test nền, 24 test tiếp quản trong `test_handover_qa.py`, 23 test desktop trong `test_dms_ui_02.py` và 5 test startup trong `test_demo_startup.py` (180 test).

---

## Xử lý sự cố thường gặp

- **Đang nạp mô hình** · Một số lần khởi tạo MediaPipe trên Windows mất khoảng 7–10 giây. Nút Dừng ghi nhận yêu cầu hủy ngay, sau đó ứng dụng chờ thư viện trả quyền điều khiển để đóng tài nguyên.
- **Thiếu `.venv`:** Chạy `setup.bat` để tạo môi trường ảo và kiểm tra thư viện.
- **Thiếu `models/face_landmarker.task`:** Chạy `.\.venv\Scripts\python.exe -m src.model_downloader`.
- **Thiếu `models/eye_state_svm.joblib`** — Khôi phục đúng bản SVM đóng băng và kiểm tra SHA-256 theo `configs/eye_recognition_freeze.json`. Chế độ Hybrid trong `run.bat` yêu cầu cả hai model. Có thể chạy EAR thuần qua CLI (`main.py --source 0 --mode ear --calibrate`).
- **Không mở được webcam / hình đen:** Đảm bảo không có ứng dụng khác chiếm webcam và kiểm tra nắp che camera; HUD sẽ báo rõ *"Không có hình ảnh camera"* thay vì đếm nhầm thời gian nhắm mắt.
- **Không nghe thấy âm thanh** — Dừng giám sát, mở **Cài đặt**, bật âm thanh và nghe thử từng cấp. Kiểm tra thiết bị đầu ra của Windows. Có thể kiểm tra riêng qua CLI bằng `main.py --test-audio 1` (hoặc 2, 3).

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
