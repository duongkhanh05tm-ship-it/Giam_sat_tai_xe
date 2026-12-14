# BÁO CÁO TÍCH HỢP HOG + LINEAR SVM THỜI GIAN THỰC & SẴN SÀNG RGB — DMS-ML-03

- **Dự án:** `Giam_Sat_Tai_Xe` (Nhóm 13 — Báo cáo kết thúc học phần Học máy)
- **Nhiệm vụ:** `DMS-ML-03` — Real-Time SVM Integration & RGB Readiness
- **Nhánh cục bộ:** `dms-ml-03` (tách từ `0cdcc50`; baseline tham chiếu `b0835ea`; dataset `8c13663`)
- **Ngày hoàn thành:** 2026-12-14
- **Phạm vi:** Cắt Eye ROI giải phẫu từ MediaPipe, nạp mô hình SVM đóng băng theo thời gian thực, chế độ `--mode ear` / `--mode svm` / `--compare` / `--debug-roi`, bảo toàn logic temporal `DMS-BASE-03`, logging phiên bản `dms_ml_03_v1`, benchmark pipeline và protocol kiểm thử RGB tại bàn. **Không huấn luyện lại SVM, chưa triển khai Hybrid Fusion hoàn chỉnh (`DMS-ML-04`), chưa chuyển PySide6.**

---

## 1. Xác minh Mô hình Đóng băng (Frozen Model Verification)

Bảo toàn nguyên vẹn mô hình đã đóng băng ở `DMS-ML-02` (không retrain, không đổi ngưỡng `0.0`, không ghi đè binary hay `model_freeze.json`):

- **Model ID:** `hog_linearsvc_C1s_B4_size48_ppc8_o8_raw01_scaler_C0p01`
- **Cấu hình:** `48×48`, `raw_0_1`, HOG `orientations=8`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`, `L2-Hys`, `feature_dim=800`, `StandardScaler + LinearSVC(C=0.01)`, `threshold=0.0`, `classes_=[0, 1]` (`OPEN=0`, `CLOSED=1`, margin dương hướng về `CLOSED`, **không phải xác suất**).
- **SHA-256 xác minh khớp 3 phía (`joblib` == `metadata.json` == `model_freeze.json`):**
  `db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5`

---

## 2. Thiết kế Cắt Vùng Mắt Giải phẫu (`src/eye_roi.py`)

### 2.1. Ánh xạ giải phẫu & Căn chỉnh hình học
- **Frame đầu vào:** Cắt trực tiếp trên **frame BGR gốc chưa lật và chưa vẽ HUD/landmark/letterbox** (`pipeline.py` sao chép `display = frame.copy()` cho hiển thị sau khi đã cắt ROI).
- **Ánh xạ trái/phải theo giải phẫu chủ thể (khớp `src/face_metrics.py`, không nhầm với ảnh gương):**
  - Mắt **TRÁI** giải phẫu: góc `(362, 263)`, viền 16 điểm `LEFT_EYE_CONTOUR_IDX`.
  - Mắt **PHẢI** giải phẫu: góc `(33, 133)`, viền 16 điểm `RIGHT_EYE_CONTOUR_IDX`.
- **Khung vuông & Căn chỉnh Roll cục bộ:**
  - Cạnh hình vuông $S = \text{round}(\text{eye\_width} \times \text{padding\_scale})$, với `padding_scale = 1.6` (cấu hình khởi điểm thử nghiệm).
  - Căn chỉnh góc nghiêng đầu (roll) trực tiếp vào khung vuông $S \times S$ bằng `cv2.warpAffine` cục bộ quanh tâm mắt (không xoay toàn khung hình, không kéo giãn tỷ lệ khung mắt).
- **Khác biệt hình học giữa MRL Eye Dataset và MediaPipe webcam crops:**
  - Ảnh MRL được cắt offline bằng bộ dò HOG+SVM trên ảnh gần hồng ngoại (`52×52..299×299`, median `87×87`), độ rộng biên tương đối biến thiên theo detector gốc.
  - Ảnh MediaPipe được cắt động từ 16 landmark 2D trên ảnh webcam RGB theo `1.6 × eye_width` quanh tâm contour. Khác biệt về tỷ lệ đệm (padding), độ nghiêng và quang phổ (IR vs RGB) là rủi ro domain shift trọng tâm cần đánh giá trên RGB.

### 2.2. Cổng kiểm định chất lượng ROI (Experimental, bảo thủ)
- **Điều kiện loại cứng (`roi_valid=False` → trả `UNKNOWN` kèm `reason_code`):**
  - `LANDMARK_INVALID` (landmark thiếu/NaN/góc roll vượt `±45°`).
  - `ROI_TOO_SMALL` (`eye_width < 10 px` hoặc `side < 16 px`).
  - `ROI_OUT_OF_BOUNDS` (tâm nằm ngoài ảnh hoặc `> 12%` diện tích vuông vượt biên ảnh — không tạo viền đệm giả quá mức).
  - `ROI_EMPTY_OR_FLAT` (`std < 1.5`), `ROI_EXTREME_DARK` (`mean < 4.0`), `ROI_EXTREME_BRIGHT` (`mean > 251.0`), `ROI_EXTREME_BLUR` (`laplacian_var < 0.5`).
- **Chính sách chống loại nhầm mí mắt nhắm:** Các ngưỡng cứng rất bảo thủ để mí mắt nhắm mịn tự nhiên vẫn đạt `roi_valid=True`. Các ngưỡng chẩn đoán mềm (`LOW_CONTRAST`, `LOW_BRIGHT`, `HIGH_BRIGHT`, `LOW_SHARP`) chỉ ghi nhận vào `quality_status` (không vô hiệu hóa ROI và **không** suy luận lóa kính từ một chỉ số độ sáng đơn lẻ).

---

## 3. Suy luận Thời gian thực & Chính sách Tổng hợp 2 Mắt (`src/svm_eye_classifier.py`)

- **Nạp mô hình đúng 1 lần:** Chỉ khởi tạo `RealTimeSVMEyeClassifier` khi chạy `--mode svm` hoặc `--compare`/`--shadow-svm`; chế độ `--mode ear` thuần **không nạp `.joblib`**.
- **Tái sử dụng tiền xử lý dùng chung:** Gọi trực tiếp `src.eye_preprocessing.preprocess_eye_image(..., color_space="BGR")` và `EyeStateModelBundle` — không nhân bản mã tiền xử lý.
- **Tối ưu batch 2 mắt:** Gom 2 vector HOG `(2, 800)` vào một lần gọi `decision_function`: xác minh **khớp số học tuyệt đối** (`max_margin_abs_diff = 8.88e-16`) so với chạy tuần tự từng mắt và giảm độ trễ bước SVM từ `1.613 ms` xuống `0.905 ms` (~1.78×).
- **Chính sách tổng hợp 2 mắt (`mean_margin_conflict_guard`, experimental):**
  1. Cả 2 mắt lỗi → `UNKNOWN` (`BOTH_EYES_INVALID`).
  2. Thiếu 1 mắt → mặc định `single_eye_policy="unknown"` trả `UNKNOWN` (`SINGLE_EYE_MISSING_*`); có tùy chọn thử nghiệm `allow_single_eye` ghi rõ `SINGLE_EYE_ONLY_*`.
  3. Cả 2 mắt đồng thuận → trả nhãn chung + `mean_margin` (`BOTH_EYES_AGREE`).
  4. Hai mắt bất đồng (1 `OPEN`, 1 `CLOSED`):
     - Nếu cả 2 đều mạnh ngược dấu (`|margin| >= 0.25`) → `UNKNOWN` (`EYES_DISAGREE_CONFLICT`).
     - Nếu chênh lệch cực đoan (`|left - right| >= 2.0`, tránh 1 ngoại lai chi phối trung bình) → `UNKNOWN` (`EYES_DISAGREE_ASYMMETRY`).
     - Nếu bất đồng nhẹ quanh biên `0.0` → giải quyết bằng `mean_margin` (`MEAN_MARGIN_RESOLVED`).
- **Không fallback âm thầm:** Trong `--mode svm` thuần, mọi `UNKNOWN` đều đi thẳng vào `DriverTemporalAnalyzer` (R03: không cộng `observed_closed_sec`, không coi là phục hồi `OPEN`), tuyệt đối không tự rơi về EAR.
- **Bảo vệ chế độ so sánh (`--compare` / `--shadow-svm`):** Tính và ghi log đồng thời EAR và SVM trên cùng frame, nhưng **chỉ active `--mode`** điều khiển temporal detector và duy nhất **1 `AlertSystem`**.

---

## 4. Schema Logging (`dms_ml_03_v1`) & HUD Chẩn đoán

- **HUD tối giản (`src/hud.py`):** Hiển thị chế độ hoạt động (`MODE:EAR`, `MODE:SVM`, `MODE:EAR[+SVM]`), trạng thái tracking, trạng thái EAR, trạng thái SVM từng mắt (`SVM-L`, `SVM-R`) kèm **raw signed margin** (`m=+0.45`, tuyệt đối không hiển thị `%`), `SVM-AGG`, `ROI-Q`, mức cảnh báo `L0–L3`, `Closed(obs)`, `Evidence`, FPS. Giữ nguyên resize/maximize/fullscreen giữ tỷ lệ. Thêm `--debug-roi` (mặc định tắt, không lưu ảnh ra đĩa).
- **Session CSV & Metadata JSON (`src/session_logger.py`):** Bổ sung `schema_version="dms_ml_03_v1"`, `session_id`, `source_type`, `frame_index`, `active_mode`, `ear_eye_state`, đầy đủ cột `svm_left/right/agg` (nhãn, margin, lý do), `roi_quality/reason`, `svm_infer_ms`; metadata JSON lưu `model_sha256`, `config_fingerprint`, `model_id`, `active_mode`, `compare_mode`, `roi_config`, `svm_config`. Giữ nguyên cơ chế throttling và đóng tệp an toàn.

---

## 5. Benchmark Hiệu năng Pipeline (`artifacts/ml/runtime_benchmark.json`)

### 5.1. Video có khuôn mặt thực (`60` frames, `512×512` từ `skimage.data.astronaut()`, `60/60` faces detected)

| Công đoạn (median / p95, ms) | EAR Baseline (`--mode ear`) | SVM Mode (`--mode svm`) | Compare (`--mode ear --compare`) |
|---|---:|---:|---:|
| Video capture | `1.77 / 2.12` | `1.97 / 2.29` | `2.04 / 2.36` |
| MediaPipe `FaceLandmarker` | `13.93 / 17.30` | `15.26 / 17.70` | `14.94 / 19.43` |
| Eye ROI extraction (2 mắt) | — | `0.72 / 0.96` | `0.60 / 0.89` |
| Eye preprocessing (2 mắt) | — | `0.16 / 0.22` | `0.16 / 0.22` |
| HOG extraction (2 mắt) | — | `2.45 / 3.40` | `2.18 / 3.27` |
| SVM prediction (batch 2 mắt) | — | `1.06 / 1.24` | `0.99 / 1.22` |
| Temporal update | `0.06 / 0.08` | `0.06 / 0.08` | `0.07 / 0.10` |
| HUD offscreen *(đo tách riêng)* | `2.20 / 2.79` | `2.48 / 2.80` | `3.40 / 4.21` *(kèm debug ROI)* |
| **End-to-End (headless)** | **`17.16 / 21.45`** | **`23.79 / 26.38`** | **`23.35 / 27.11`** |
| **Effective FPS (headless)** | **`48.82 FPS`** | **`37.60 FPS`** | **`38.96 FPS`** |
| **RSS cuối phiên (MB)** | `189.02 MB` | `189.40 MB` | `190.14 MB` |

### 5.2. Phân tách minh bạch trạng thái Webcam
- **Headless Live Webcam (`15` frames, camera `0`):** Mở camera và thoát sạch ở cả 3 chế độ, nhưng **`faces_detected = 0/15`** (`status = WEBCAM_NO_FACE_DETECTED`, capture `~25–26 ms/frame`, MediaPipe no-face `~3.8–4.1 ms`, rolling FPS `~30.0–35.6 FPS`, RSS `259–270 MB`). **Không được coi là benchmark webcam có mặt.**
- **Manual Seated Webcam với người thật (có GUI):** **`NOT RUN`** — cần Owner thực hiện trực tiếp tại bàn theo hướng dẫn ở Mục 6.

---

## 6. Lệnh Kiểm thử Thủ công cho Owner (Tại bàn an toàn)

> **An toàn:** Chỉ thử nghiệm khi ngồi cố định tại bàn. Nhấn `q` hoặc `ESC` để thoát sạch; phím `f` bật/tắt fullscreen; phím `c` hiệu chuẩn lại EAR; phím `v` ẩn/hiện viền mắt; phím `r` đặt lại bộ đếm phiên.

```powershell
# 1. Chế độ EAR baseline (không nạp model SVM)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate

# 2. Chế độ SVM thời gian thực (mô hình đóng băng HOG + LinearSVC điều khiển cảnh báo)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm

# 3. Chế độ so sánh EAR vs SVM (ghi log cả hai; EAR điều khiển cảnh báo)
.\.venv\Scripts\python.exe main.py --source 0 --mode ear --calibrate --compare

# 4. Chế độ SVM trên tệp video có sẵn
.\.venv\Scripts\python.exe main.py --source path\to\video.mp4 --mode svm --compare

# 5. Chế độ Debug Eye ROI (hiển thị 2 ô cắt mắt giải phẫu ở góc phải, không lưu ảnh)
.\.venv\Scripts\python.exe main.py --source 0 --mode svm --compare --debug-roi
```

**HUD kỳ vọng:** Thanh trên cùng hiển thị `MODE:EAR` / `MODE:SVM` / `MODE:EAR[+SVM]`, `TRK:TRACKING_OK`, `FPS`, `L0–L3`, `EYE(MODE)`; thanh trái hiển thị `EAR`, `MAR`, `Closed(obs)`, `Evidence`, và (ở chế độ SVM/Compare) `SVM-AGG`, `SVM-L`, `SVM-R` kèm raw margin `m=±x.xx` (không hiện `%`) và `ROI-Q`.

---

## 7. Protocol Kiểm thử RGB Tại bàn & Rủi ro Domain Shift

- **Nhắc lại giới hạn MRL Locked Test (IR, không phải hiệu năng webcam RGB):** Accuracy `85.03%`, Macro F1 `0.8500`, CLOSED Recall `79.28%`, CLOSED FNR `20.72%`, nhóm có kính `63.06%`, phản xạ mạnh `49.02%`.
- **13 kịch bản kiểm thử RGB tại bàn an toàn (chưa thu thập dữ liệu cá nhân khi Owner chưa đồng ý):**
  1. Mắt mở tự nhiên nhìn thẳng (15–30s).
  2. Chớp mắt tự nhiên (xác nhận không kích hoạt cảnh báo).
  3. Nhắm mắt kéo dài mô phỏng 2–5s (xác nhận leo thang L1 → L2 → L3).
  4. Híp mắt / nheo mắt (đối chiếu độ nhạy nhầm của EAR vs SVM).
  5. Ngáp khi mắt vẫn mở (không giả định mọi lần ngáp là buồn ngủ).
  6. Ngáp kèm nhắm mắt ngắn (<1.2s).
  7. Nhắm một mắt (kiểm tra chính sách `EYES_DISAGREE_CONFLICT` → `UNKNOWN`).
  8. Quay đầu trái/phải và cúi/ngẩng đầu.
  9. Thay đổi ánh sáng (đủ sáng vs thiếu sáng / ngược sáng màn hình).
  10. Đeo kính vs không kính (nếu người tham gia sử dụng kính — đặc biệt kiểm tra phản xạ màn hình).
  11. Mất khuôn mặt (che mặt / rời khỏi khung hình → `TRACKING_LOST`, không cộng thời gian nhắm mắt).
  12. Frame đen (che camera ≥ 1s → `CAMERA_BLACK_FRAME`).
  13. Phục hồi sau cảnh báo (mở mắt ổn định ≥ `0.5s` → tắt âm thanh ngay, reset `observed_closed_sec` & `closure_evidence_sec`).
