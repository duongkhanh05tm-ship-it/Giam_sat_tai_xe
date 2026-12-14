# PROGRESS — Theo dõi tiến độ dự án Giam_Sat_Tai_Xe (Nhóm 13)

| Giai đoạn | Mã nhiệm vụ | Trạng thái | Checkpoint | Sản phẩm chính |
|---|---|---|---|---|
| 1. Nghiên cứu mã nguồn mở & kiểm toán môi trường | `DMS-RESEARCH-01` | Hoàn thành (đã duyệt có điều chỉnh R01–R08) | `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS` | `docs/research/REPOSITORY_REVIEW.md` |
| 2. Clone nền tảng MIT, chuyển MediaPipe Tasks API & tích hợp EAR baseline | `DMS-BASE-01` | Hoàn thành (chờ manual seated verification) | `DMS_BASE_01_PENDING_MANUAL_VERIFICATION` | `main.py`, `src/*`, `configs/baseline_config.json`, `tests/*`, `THIRD_PARTY_NOTICES.md`, `docs/implementation/BASELINE_INTEGRATION.md` |
| 2b. Sửa lỗi runtime thực tế + cải thiện cửa sổ OpenCV & phát hiện frame đen | `DMS-BASE-02` | Đã sửa & tích hợp (gộp xác minh thủ công với `DMS-BASE-03`) | `DMS_BASE_02_READY_FOR_REVIEW` | Hotfix `src/alert_system.py`, letterbox resize/fullscreen, `CAMERA_BLACK_FRAME` |
| 2c. Adaptive calibration, tăng cấp cảnh báo 3 mức & cơ chế recovery | `DMS-BASE-03` | Chấp nhận có điều kiện (`b0835ea`) | `DMS_BASE_03_CONDITIONAL_ACCEPTED` | Adaptive calibration (`max 10s`, phím `c`), 3-level single-worker audio (`1.2s/2.0s/4.0s`), recovery `0.5s`, bounded evidence, episode tracking |
| 3a. Acquisition, kiểm định, EDA & chia tập độc lập chủ thể MRL Eye Dataset | `DMS-ML-01` | Chấp nhận có điều kiện (`8c13663`) | `DMS_ML_01_CONDITIONAL_ACCEPTED` | `src/ml_data/*`, `docs/research/MRL_DATASET_REVIEW.md`, `artifacts/dataset/*`, `tests/test_mrl_dataset.py` (39/39 tests PASS) |
| 3b. Huấn luyện & đánh giá HOG + Linear SVM (trên Train/Val, khóa Test) | `DMS-ML-02` | Sẵn sàng review (nhánh `dms-ml-02`) | `DMS_ML_02_READY_FOR_REVIEW` | `src/eye_preprocessing.py`, `src/ml/*`, `configs/ml_training_config.json`, `models/eye_state_svm.metadata.json`, `artifacts/ml/*` (+7 biểu đồ), `docs/implementation/ML_TRAINING_REPORT.md`, `tests/test_ml_svm.py` (46/46 tests PASS) |
| 4. Tích hợp Eye ROI + Hybrid Fusion (A/B/C/D) & Thực nghiệm đánh giá | *(Chưa giao)* | Chưa bắt đầu | — | So sánh định lượng frame-level, event-level, FPS |
| 5. Hoàn thiện UI/UX (định hướng **PySide6 Desktop Monitoring Dashboard**) & Báo cáo học phần | *(Chưa giao)* | Chưa bắt đầu | — | Giao diện desktop PySide6 & báo cáo bảo vệ Nhóm 13 |

## Ghi chú gần nhất (`2026-12-14`)

- **`DMS-ML-02` (HOG + Linear SVM Training & Reproducible Evaluation — nhánh `dms-ml-02`):**
  - **Data Integrity Gate (`PASSED`):** Kiểm định đủ `84,827` ảnh hợp lệ (`Train=59,506`, `Val=12,654`, `Test=12,667`): `0` lỗi nhãn/đường dẫn/byte-hash, `0` subject overlap, `0` byte-level overlap và `0` decoded-pixel overlap xuyên tập hay mâu thuẫn nhãn.
  - **Thực nghiệm phân giai đoạn (17 cấu hình trên full Train/Val, 100% hội tụ, peak RSS `655.42 MB`):** Chọn `C1s_B4_size48_ppc8_o8_raw01_scaler_C0p01` (`48×48`, `raw_0_1`, HOG `o=8, ppc=8×8, cpb=2×2, L2-Hys`, `dim=800`, `StandardScaler` fit chỉ trên Train + `LinearSVC(C=0.01)`, `threshold=0.0`) đạt **`Val Macro F1 = 0.9106`** (`CLOSED Recall = 0.8922`, `CLOSED Precision = 0.9296`).
  - **Model Freeze Gate & Locked Test (đánh giá duy nhất 1 lần):** `models/eye_state_svm.joblib` (`25.7 KB`, SHA-256 `db0c26d84066fb59...`, gitignored) đạt trên `12,667` ảnh / `5` chủ thể Test: **`Accuracy = 0.8503`**, **`Balanced Acc = 0.8513`**, **`Macro F1 = 0.8500`**, **`CLOSED Recall = 0.7928`**, **`CLOSED Precision = 0.9010`**, **`ROC-AUC = 0.9334`**, **`PR-AUC = 0.9331`**. Trên nhóm không kính (`n=9,229`) đạt `91.86%` Accuracy / `93.36%` CLOSED Recall; trên nhóm kính + phản xạ lớn (`reflection=2`) CLOSED Recall giảm còn `49.02%`.
  - **Offline Benchmark:** `1-eye median = 1.054 ms` (`p95 = 1.711 ms`); `2-eye sequential median = 2.315 ms` (`p95 = 3.270 ms`) — chưa gồm MediaPipe/camera/HUD.
  - **Hạn chế bảo lưu:** Dữ liệu MRL chủ yếu là IR (chưa kiểm chứng webcam RGB), Validation thiếu `gender_code=1` & Sensor `03`, Test chỉ gồm `5` chủ thể, tải từ public mirror; baseline `DMS-BASE-03` vẫn giữ trạng thái pending manual verification và chưa tích hợp SVM vào webcam runtime.
  - **Kiểm thử:** `46/46` tests PASS (`34` baseline + `5` MRL dataset + `7` DMS-ML-02 pipeline).

- **`DMS-ML-01` (MRL Eye Dataset Acquisition, Validation & Reproducible Split — `DMS_ML_01_CONDITIONAL_ACCEPTED`):**
  - Đã xác minh trang chính thức `https://mrl.cs.vsb.cz/eyedataset.html` (84,898 ảnh, 37 chủ thể, `eye_state`: `1=open -> OPEN(0)`, `0=closed -> CLOSED(1)`, không có SPDX open license nên không commit ảnh vào Git).
  - Đã tải và giải nén an toàn (có kiểm tra Zip Slip) toàn bộ `84,898` ảnh vào `data/raw/mrl_eye/` (gitignored) từ mirror công khai bảo toàn tên file gốc (`imadeddinedjerarda/mrl-eye-dataset`, vì `mrl.cs.vsb.cz` đo được ~124 KB/s).
  - Kiểm định streaming toàn bộ `84,898` ảnh: **`84,827` hợp lệ** (`OPEN=42,916`, `CLOSED=41,911`, 100% grayscale vuông `52..299 px`, median `87×87`), **`71` bị loại có reason code** (`66` `CONFLICTING_DUPLICATE_LABEL` từ 33 nhóm hash mâu thuẫn nhãn + `5` `INTRA_SUBJECT_DUPLICATE`), `0` ảnh hỏng, `0` lỗi schema, `0` trùng xuyên chủ thể.
  - Chia tập độc lập chủ thể tái lập (`seed=42`): **Train** 24 subjects / `59,506` ảnh (`70.15%`, CLOSED `48.76%`), **Val** 8 subjects / `12,654` ảnh (`14.92%`, CLOSED `50.97%`), **Test (LOCKED)** 5 subjects / `12,667` ảnh (`14.93%`, CLOSED `50.86%`). Kiểm tra rò rỉ chủ thể & content-hash: **0 overlap (`PASSED`)**.
  - Đã sinh 6 biểu đồ EDA trong `artifacts/dataset/charts/`, hoàn thiện `docs/research/MRL_DATASET_REVIEW.md` và chạy **`39/39` tests PASS** (34 baseline + 5 MRL pipeline tests).
