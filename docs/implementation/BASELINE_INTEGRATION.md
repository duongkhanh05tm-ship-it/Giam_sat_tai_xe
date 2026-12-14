# BÁO CÁO TÍCH HỢP NỀN TẢNG BASELINE — DMS-BASE-01

- **Dự án:** `Giam_Sat_Tai_Xe` (Nhóm 13 — Báo cáo kết thúc học phần Học máy)
- **Nhiệm vụ:** `DMS-BASE-01` — Repository Cloning, Baseline Integration & Compatibility
- **Checkpoint tiền nhiệm:** `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS`
- **Ngày hoàn thành:** 2026-12-14

---

## 1. Baseline Repository được lựa chọn

**A1 — `murugavel03/AI-Driver-Drowsiness-Distraction-Monitor`** (MIT License, commit `0863f68d29bc67cc84259d56567799db9bcac574`) được lựa chọn làm **nền tảng chính (primary baseline)**.

Các thành phần bổ trợ được tích hợp có chọn lọc từ:
- **A2 (`imprvhub/somnolence-detection`, MIT):** Mẫu kiểm thử lỗi camera/frame read và xác minh giải phóng tài nguyên (`tests/test_robustness.py`).
- **A4 (`esraaH2/DrowSim-FYP`, MIT):** Ý tưởng hiệu chuẩn theo `median` và cơ chế phân rã `hysteresis` chuyển đổi sang đơn vị thời gian thực (không tích hợp PyTorch, BiLSTM, Attention hay FastAPI).
- **B6 (`kishore1035/Drowsiness-Detector`, MIT):** Mẫu logging xoay vòng (`RotatingFileHandler`), giải phóng tài nguyên an toàn và tiện ích tải model (`download_model.py`).

---

## 2. Lý do lựa chọn nền tảng A1

| Tiêu chí đánh giá | Đánh giá A1 (`murugavel03`) | So sánh với ứng viên khác |
|---|---|---|
| **Khối lượng mã tái sử dụng** | Cao nhất: có sẵn CLI hỗ trợ webcam + video file, HUD trực quan, `face_metrics`, `alert_system`, `session_logger`, `analyze_session`, calibration. | `A2` quá tối giản (chỉ 1 file, không audio/log/video file); `A4` gắn chặt kiến trúc edge–cloud FastAPI/PyTorch; `B6` dùng `dlib` không tương thích stack MediaPipe. |
| **Khả năng chuyển MediaPipe Tasks API** | Tốt: toàn bộ truy cập landmark gói gọn ở vòng lặp `monitor.py` và các hàm nhận danh sách landmark trong `utils/face_metrics.py`. | Dễ tách thành `src/face_landmarker.py` sạch mà vẫn kế thừa phần còn lại. |
| **Phụ thuộc thư viện** | Nhẹ sau khi loại bỏ `pygame` và `playsound` (không dùng) -> chạy 100% trên `.venv` hiện có. | Không cần cài thêm bất kỳ thư viện nào. |
| **Khả năng mở rộng HOG + Linear SVM** | Tốt: có sẵn tách hàm metrics, pipeline và cấu hình; dễ gắn thêm `eye_roi_extractor` + `eye_classifier` (`HOG + LinearSVC`) ở giai đoạn sau. | Phù hợp với lộ trình so sánh phương án A/B/C/D. |
| **Công sức sửa lỗi vs tự viết lại** | Sửa có mục tiêu các lỗi đã xác định trong `REPOSITORY_REVIEW.md` tiết kiệm công sức đáng kể và bảo toàn cấu trúc dễ giải thích cho học phần. | Tuân thủ đúng chiến lược tái sử dụng MIT của Owner. |

---

## 3. Danh sách Repository đã clone vào `_references/`

Thời điểm clone: `2026-12-14T11:34:35Z` (sử dụng `GIT_LFS_SKIP_SMUDGE=1` và shallow clone `--depth 1`, giữ nguyên trạng, không chỉnh sửa, đã loại trừ khỏi Git qua `.gitignore`).

```text
_references/
├── A1_driver_monitor/
├── A2_somnolence/
├── A4_drowsim/
└── B6_drowsiness_detector/
```

---

## 4. Commit SHA và Giấy phép đã xác minh

| Mã | Thư mục local | URL nguồn | Commit SHA đã checkout | Khớp `REPOSITORY_REVIEW.md` | License file | Giấy phép |
|---|---|---|---|---|---|---|
| **A1** | `_references/A1_driver_monitor` | `https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor.git` | `0863f68d29bc67cc84259d56567799db9bcac574` | Khớp | `LICENSE` | MIT |
| **A2** | `_references/A2_somnolence` | `https://github.com/imprvhub/somnolence-detection.git` | `a9172a13c993d551bf70c885bd2726cb7e069643` | Khớp | `LICENSE.md` | MIT |
| **A4** | `_references/A4_drowsim` | `https://github.com/esraaH2/DrowSim-FYP.git` | `b16531f7eb9f97964ca0f8d3b56c23aafafb12ce` | Khớp | `LICENSE` | MIT |
| **B6** | `_references/B6_drowsiness_detector` | `https://github.com/kishore1035/Drowsiness-Detector.git` | `960777e3489fa2a2dc731b6195aeb4ab13917232` | Khớp | `LICENSE` | MIT |

### Thông tin Model MediaPipe Face Landmarker

- **Tệp cục bộ (gitignored):** `models/face_landmarker.task` (`3,758,596` bytes)
- **Metadata tracked:** `models/face_landmarker.metadata.json`
- **URL chính thức:** `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- **Phiên bản:** `float16/1` | **Giấy phép:** Apache-2.0 (Google AI Edge / MediaPipe)
- **SHA-256 tự tính sau khi tải:** `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` *(lưu ý: không có checksum chính thức từ nhà phát hành kèm URL để đối chiếu)*

---

## 5. Bảng Mapping mã nguồn kế thừa

| Nguồn gốc | File nguồn | File đích trong project | Phân loại |
|---|---|---|---|
| A1 | `utils/face_metrics.py` | `src/face_metrics.py` | **ADAPTED** |
| A1 | `utils/alert_system.py` | `src/alert_system.py` | **ADAPTED** |
| A1 + B6 | `A1: utils/session_logger.py`, `B6: main.py` (`RotatingFileHandler`) | `src/session_logger.py` | **ADAPTED** |
| A1 | `monitor.py` (HUD helpers L68–230) | `src/hud.py` | **ADAPTED** |
| A1 | `monitor.py` (`run_monitor`, CLI argparse) | `src/pipeline.py`, `main.py` | **ADAPTED** |
| A1 | `analyze_session.py` | `src/analyze_session.py` | **ADAPTED** |
| A1 + A4 | `A1: monitor.py::calibrate`, `A4: server/server4.py` (median calibration) | `src/calibration.py` | **ADAPTED** |
| B6 | `download_model.py` | `src/model_downloader.py` | **ADAPTED** |
| A2 | `tests/test_robustness.py`, `tests/conftest.py` (mẫu test lỗi camera/release) | `tests/test_landmarker_and_io.py` | **ADAPTED** |
| Nhóm 13 | — | `src/face_landmarker.py`, `src/video_source.py`, `src/temporal_detector.py`, `src/config.py`, `configs/baseline_config.json`, `tests/test_metrics_and_calibration.py`, `tests/test_temporal_detector.py` | **NEW** |

---

## 6. Những phần giữ nguyên (từ nền tảng A1 & tiện ích MIT)

- Bộ 6 chỉ số điểm mốc mắt MediaPipe chuẩn giải phẫu (`LEFT_EYE_IDX = (362, 385, 387, 263, 373, 380)`, `RIGHT_EYE_IDX = (33, 160, 158, 133, 153, 144)`).
- Công thức EAR chuẩn (Soukupová & Čech, 2016) tính trên tọa độ float.
- Bố cục trực quan HUD OpenCV (banner trạng thái trên cùng, thanh tiến độ metric bên trái, banner cảnh báo dưới cùng, phím tắt `q`, `r`, `c`).
- Ý tưởng cấu trúc `SessionLogger` ghi CSV và script hậu kỳ `analyze_session.py` vẽ biểu đồ Matplotlib.
- Ý tưởng tổng hợp sóng sine NumPy cho âm báo không cần file `.wav/.mp3` từ A1 và `RotatingFileHandler` từ B6.

---

## 7. Những phần sửa đổi

- **Chuyển MediaPipe Tasks API:** Thay `mp.solutions.face_mesh` bằng `mediapipe.tasks.python.vision.FaceLandmarker` (`RunningMode.VIDEO`) với timestamp millisecond tăng nghiêm ngặt.
- **Sửa MAR & Head Pose (`src/face_metrics.py`):** Đổi sang vành môi trong 3 cặp dọc; phân rã góc Euler bằng `cv2.RQDecomp3x3` và ép kiểu `.item()` an toàn trên NumPy 2.x; hỗ trợ trích trực tiếp từ `facial_transformation_matrixes` của MediaPipe với `solvePnP` làm fallback.
- **Sửa HUD (`src/hud.py`):** Thêm `higher_is_bad` sửa lỗi đảo màu EAR; thay `img.copy()` toàn khung bằng ROI-only alpha blending; tách hiển thị `TRACKING`, `EYE`, `HEAD`, `PROLONGED_EYE_CLOSURE`, `DROWSINESS_WARNING`.
- **Sửa Calibration (`src/calibration.py`):** Chuyển `np.mean` của A1 sang trimmed upper median (kế thừa ý tưởng median từ A4), lưu baseline từng mắt + góc đầu trung tính (R04/R05), kiểm tra số mẫu tối thiểu.
- **Sửa Alert (`src/alert_system.py`):** Loại `pygame` và `time.sleep`/`pygame.time.wait`; chuyển sang `sounddevice` (`blocking=False`) kèm fallback `winsound` không chặn và ưu tiên leo thang vượt cooldown.
- **Sửa Logging (`src/session_logger.py`):** Thay điều kiện lỗi `int(elapsed) % 1 == 0` bằng ghi theo chu kỳ `csv_log_interval_sec` + sự kiện/đổi trạng thái, flush định kỳ và luôn đóng sạch handler trên Windows.

---

## 8. Những phần phát triển mới

- `src/face_landmarker.py`: Bộ bọc vòng đời `MediaPipeFaceLandmarker` (context manager, kiểm tra timestamp tăng nghiêm ngặt, chuyển `BGR -> RGB`).
- `src/video_source.py`: Nguồn đọc thống nhất webcam (`time.perf_counter()` monotonic) và file video (`CAP_PROP_POS_MSEC` có fallback `frame_index / nominal_fps`).
- `src/temporal_detector.py`: Bộ phân tích hành vi theo thời gian thực thực thi nghiêm ngặt **R01–R05**:
  - Tách độc lập `tracking_status`, `eye_state`, `drowsiness_state`, `head_state` (R01).
  - Thuật ngữ khoa học `PROLONGED_EYE_CLOSURE`, `DROWSINESS_WARNING`, `DISTRACTION_WARNING`, `TRACKING_LOST` (R02).
  - Phân biệt `observed_closed_sec` và `closure_evidence_sec`; không cộng thời gian mất tracking, không coi `UNKNOWN` là `CLOSED` (R03).
  - Kẹp `dt <= max_dt_sec` và kiểm tra timestamp hợp lệ.
  - Sẵn trường mở rộng (`svm_decision_score`, `svm_eye_label`) cho giai đoạn ML tiếp theo mà không dùng giá trị giả.
- `src/config.py` & `configs/baseline_config.json`: Quản lý tập trung toàn bộ ngưỡng thử nghiệm và tham số runtime.

---

## 9. Những lỗi đã khắc phục

| Lỗi trong baseline nguồn | Tác động | Cách khắc phục & Bằng chứng kiểm thử |
|---|---|---|
| A1: `mp.solutions.face_mesh` | Crash `ImportError` trên `mediapipe==1.3.0` | Chuyển sang `FaceLandmarker` Tasks API (`test_02`, `test_03`). |
| A1: `mouth_aspect_ratio()` đo `39`–`269` (ngang môi trên) | MAR không đo độ mở miệng dọc | Đổi sang vành môi trong `78-308` và `13-14`, `82-87`, `312-317` (`test_mar_measures_vertical_inner_lip_opening`). |
| A1: `int(elapsed) % 1 == 0` | Log và `flush()` đĩa mọi frame | Throttling theo `csv_log_interval_sec` + flush định kỳ + đóng sạch file (`test_15`). |
| A1: `draw_metric_bar` ngược màu EAR | Mắt mở hiện đỏ, mắt nhắm hiện xanh | Thêm tham số `higher_is_bad=False` cho EAR (`test_ear_hud_bar_color_not_inverted`). |
| A1: `float(euler_angles[0])` | Lỗi trên NumPy 2.x | Dùng `float(np.asarray(...).item())` + `cv2.RQDecomp3x3` (`test_head_pose_numpy2_scalar_compatibility`). |
| A1: Head distraction 1 frame | Liếc gương 1 frame đã cảnh báo | Yêu cầu duy trì thời lượng `head_distraction_sec` và tắt mặc định ở trạng thái experimental (`test_head_pose_single_frame_never_alerts_and_respects_r01_r05`). |
| A1: `pygame` + `time.sleep` / `time.wait` & cooldown chặn leo thang | Phụ thuộc thư viện chưa cài, chặn luồng, kẹt nâng mức cảnh báo | Chuyển sang `sounddevice` `blocking=False` + `winsound` fallback + priority escalation (`test_alert_system_non_blocking_and_priority_escalation`). |
| A1/A2: Đếm frame cố định & không bảo vệ chia 0 EAR | Lệch thời gian khi đổi FPS; crash khi mẫu số 0 | Đo theo giây thực (`test_10`, `test_11` ở cả 10 FPS & 30 FPS) và bảo vệ `EPSILON` (`test_09`). |
| Phát hiện khi kiểm thử: Windows lock file `runtime.log` & `time.monotonic()` 15.6ms gây spike FPS | `PermissionError` khi dọn thư mục tạm; FPS ảo trên frame nhanh | Thêm `close_runtime_logger()` trong `finally:` và đo FPS bằng `time.perf_counter()` trên cửa sổ thời gian thực (`20/20 tests OK`, webcam đo `32.60 FPS`). |

---

## 10. Cấu trúc project hiện tại

```text
Giam_Sat_Tai_Xe/
├── .gitignore
├── .venv/                           (gitignored)
├── _references/                     (gitignored — 4 bản clone MIT nguyên trạng)
├── configs/
│   └── baseline_config.json
├── docs/
│   ├── research/
│   │   └── REPOSITORY_REVIEW.md     (nguyên vẹn, không chỉnh sửa)
│   └── implementation/
│       └── BASELINE_INTEGRATION.md
├── models/
│   ├── face_landmarker.task         (gitignored, 3.76 MB)
│   └── face_landmarker.metadata.json
├── src/
│   ├── __init__.py
│   ├── alert_system.py
│   ├── analyze_session.py
│   ├── calibration.py
│   ├── config.py
│   ├── face_landmarker.py
│   ├── face_metrics.py
│   ├── hud.py
│   ├── model_downloader.py
│   ├── pipeline.py
│   ├── session_logger.py
│   ├── temporal_detector.py
│   └── video_source.py
├── tests/
│   ├── __init__.py
│   ├── test_landmarker_and_io.py
│   ├── test_metrics_and_calibration.py
│   └── test_temporal_detector.py
├── main.py
├── requirements.txt                 (nguyên vẹn)
├── README.md
├── AGENTS.md
├── PROGRESS.md
└── THIRD_PARTY_NOTICES.md
```

---

## 11. Hướng dẫn chạy Webcam và Video

```powershell
# 1. Chạy webcam mặc định (kèm hiệu chuẩn EAR cá nhân hóa 3 giây)
.\.venv\Scripts\python.exe main.py --source 0 --calibrate

# 2. Chạy webcam không âm thanh / không ghi log
.\.venv\Scripts\python.exe main.py --source 0 --no-audio --no-log

# 3. Chạy trên tệp video có sẵn
.\.venv\Scripts\python.exe main.py --source path\to\video.mp4

# 4. Chạy smoke test không mở cửa sổ GUI
.\.venv\Scripts\python.exe main.py --source 0 --headless --no-log --no-audio --max-frames 15

# 5. Phân tích log phiên gần nhất
.\.venv\Scripts\python.exe -m src.analyze_session
```

---

## 12. Kết quả kiểm thử thực tế

### 12.1. Unit & Integration Tests (`unittest`)

Lệnh thực thi: `.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v`

- **Kết quả:** **20/20 PASS** trong `9.778s` (`Exit code: 0`).
- Phủ toàn bộ 16 hạng mục kiểm thử bắt buộc:

| # | Hạng mục kiểm thử bắt buộc | Loại test | Trạng thái |
|---|---|---|---|
| 1 | Import các module ứng dụng (`13` module) | Unit | **PASS** |
| 2 | Face Landmarker initialization & lỗi thiếu model | Integration | **PASS** |
| 3 | Inference với frame hợp lệ (Tasks API `detect_for_video`) | Integration | **PASS** |
| 4 | Webcam initialization (cấu hình, monotonic clock, lỗi mở camera) | Unit + Smoke | **PASS** |
| 5 | Video input (tạo file `.avi` thực, đọc tuần tự, timestamp tăng dần, EOF) | Integration | **PASS** |
| 6 | Camera read failure (`read() -> (False, None)`) | Unit/Integration | **PASS** |
| 7 | Không có khuôn mặt (`TRACKING_LOST`, `eye_state=UNKNOWN`, `alert_level=0`) | Integration | **PASS** |
| 8 | EAR với dữ liệu hình học hợp lệ (cùng MAR dọc & Head Pose NumPy 2.x) | Unit | **PASS** |
| 9 | EAR với mẫu số bằng 0 / `NaN` / `Inf` / dữ liệu không hợp lệ | Unit | **PASS** |
| 10 | Chớp mắt ngắn (0.25s) không tạo cảnh báo (kiểm ở 10 FPS & 30 FPS) | Unit | **PASS** |
| 11 | Nhắm mắt kéo dài kích hoạt `PROLONGED_EYE_CLOSURE` & `DROWSINESS_WARNING` | Unit | **PASS** |
| 12 | Tracking gap (2.0s) không bị cộng vào thời gian nhắm mắt (R03) | Unit | **PASS** |
| 13 | Timestamp không hợp lệ (âm, `NaN`, giảm dần, nhảy cóc `dt` lớn) | Unit | **PASS** |
| 14 | Giải phóng camera và `FaceLandmarker` (kể cả khi phát sinh exception) | Integration | **PASS** |
| 15 | Logging CSV theo chu kỳ, metadata JSON, đóng file và vẽ biểu đồ `analyze_session` | Integration | **PASS** |
| 16 | Khởi động và thoát ứng dụng qua `main.main()` trên video thực | Integration | **PASS** |

### 12.2. Automated Runtime Smoke Tests

1. **Headless Live Webcam Smoke Test:**
   `.\.venv\Scripts\python.exe main.py --source 0 --headless --no-log --no-audio --max-frames 15`
   - Kết quả: `PASS` (`Exit code: 0`, `Frames processed: 15`, `Faces detected: 0` do không có người ngồi trước camera lúc chạy tự động, `Average FPS: 32.60`, giải phóng camera & `FaceLandmarker` sạch).
2. **Audio Backend Initialization Check:**
   `AlertSystem(enable_audio=True)` -> `backend_name == "sounddevice"` (phát hiện 37 thiết bị PortAudio), `close()` sạch.

### 12.3. Manual Seated Smoke Tests (Chưa thực hiện tự động)

- **Trạng thái:** **`NOT RUN`** (cần Owner ngồi trực tiếp trước webcam trong môi trường an toàn tại bàn để kiểm tra trực quan: cửa sổ OpenCV HUD, nhận diện khuôn mặt 478 điểm thực tế, hiệu chuẩn `--calibrate`, phân biệt chớp mắt tự nhiên vs nhắm mắt 2 giây trên mặt thật, và kiểm tra loa phát âm thanh cảnh báo thực tế).

---

## 13. Các giới hạn còn tồn tại

1. **Đây là phiên bản EAR baseline**, chưa có bộ phân loại **HOG + Linear SVM** tự huấn luyện; chưa giải quyết triệt để các tình huống khó như híp mắt, mắt nhỏ chưa calibrate, ngáp kèm híp mắt hay đeo kính lóa.
2. **Chưa có kiểm thử trực tiếp trên khuôn mặt người thật** (automated run ghi nhận `Faces detected: 0`); cần Owner chạy manual seated smoke test để xác nhận HUD, EAR thực tế và quy ước dấu góc `pitch`/`yaw`/`roll` từ `facial_transformation_matrixes`.
3. **Cảnh báo Head Pose (`enable_head_pose_warning`) đang tắt mặc định (experimental)** theo R05 cho đến khi kiểm chứng dấu trục và ngưỡng góc tương đối trên người thật.
4. Các ngưỡng trong `configs/baseline_config.json` (`0.23`, `0.75`, `1.2s`, `2.0s`) là **cấu hình thử nghiệm**, chưa phải ngưỡng tối ưu đã qua thực nghiệm đánh giá định lượng.

---

## 14. Hướng tích hợp HOG + Linear SVM tiếp theo

Kiến trúc hiện tại đã sẵn sàng để bổ sung nhánh học máy cốt lõi mà không cần viết lại nền tảng:

1. **Giai đoạn ML-01 (Dataset & Training):** Tải MRL Eye Dataset vào `datasets/` (đã gitignore), chia train/val/test **độc lập chủ thể theo `subject_id`** (R06), huấn luyện `skimage.feature.hog` + `sklearn.svm.LinearSVC` và hiệu chuẩn xác suất riêng trên validation nếu cần (không gọi `decision_function()` thô là xác suất). Lưu model vào `models/` (gitignored) kèm metadata JSON.
2. **Giai đoạn ML-02 (Eye ROI & Classifier Integration):** Bổ sung `src/eye_roi.py` (cắt hộp vuông có căn chỉnh roll từ `LEFT_EYE_CONTOUR_IDX` / `RIGHT_EYE_CONTOUR_IDX` trong `src/face_metrics.py`) và `src/eye_classifier.py` (nạp model `joblib`, trả về `svm_decision_score` và nhãn mắt) rồi truyền trực tiếp vào `FrameMetricsInput` của `src/temporal_detector.py`.
3. **Giai đoạn EVAL-01 (Ablation & Hybrid Fusion):** So sánh định lượng 4 phương án A (EAR cá nhân hóa + thời gian), B (HOG+Linear SVM + thời gian), C (Hybrid EAR + SVM + thời gian — thử nghiệm các luật kết hợp thay vì chốt cứng AND/OR), và D (C + Face Blendshapes nếu thực nghiệm chứng minh giá trị) bằng log CSV hiện có.
