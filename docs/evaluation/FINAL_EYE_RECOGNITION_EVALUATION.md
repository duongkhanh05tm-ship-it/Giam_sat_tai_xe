# Báo cáo Đánh giá Độc lập Cuối cùng — Nhận diện Trạng thái Mắt (`DMS-EVAL-01`)

> **Dự án:** `Giam_Sat_Tai_Xe` — Bài báo cáo kết thúc học phần Học máy (Nhóm 13)  
> **Checkpoint phê duyệt mở Locked Test:** `DMS_HYBRID_03_ACCEPTED_FOR_LOCKED_EVALUATION` (baseline `dd81d0f`)  
> **Nguyên tắc thực nghiệm:** Đánh giá **duy nhất 1 lần (one-shot)** trên toàn bộ cấu hình đã đóng băng tại `configs/eye_recognition_freeze.json` (`dms_eye_recognition_freeze_v1`). Tuyệt đối **không** tinh chỉnh tham số, **không** huấn luyện lại SVM, **không** loại bỏ video khó hay sự kiện giao thoa hiệu chuẩn, và **không** gộp chung ba modality (`IR`, `RGB ban ngày`, `RGB ban đêm`).

---

## 1. Kiểm định Đóng băng Tiền & Hậu Đánh giá (`MEASURED`)

Trước khi chạy suy luận trên Locked Test, cổng kiểm định `verify_freeze_integrity()` trong `src/evaluation/run_locked_rgb_evaluation.py` đã xác minh khớp 100% giữa `configs/eye_recognition_freeze.json`, `configs/baseline_config.json` và mã nguồn runtime chuẩn (single canonical owner):

- **Eye ROI (`R0_baseline_pad160`):** `padding_scale=1.6`, `enable_roll_alignment=True`, `min_roi_size_px=16`, `max_oob_ratio=0.12`.
- **Shared Eye Preprocessing:** `48×48`, `raw_0_1`, HOG `orientations=8`, `ppc=8×8`, `cpb=2×2`, `L2-Hys`, `feature_dim=800`.
- **Frozen HOG + Linear SVM:** `models/eye_state_svm.joblib` (`StandardScaler + LinearSVC(C=0.01)`, `threshold=0.0`, `OPEN=0`, `CLOSED=1`, aggregation `mean_margin_conflict_guard`), SHA-256 `db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5`.
- **Robust EAR Calibration (`C1_geom_closure_reset_rel`):** `ear_min_sample=0.10`, lọc bất đối xứng 2 mắt (`|L-R| <= 0.10`, `min/max >= 0.60`), lọc góc đầu cực đoan (`25°/25°/22°`), reset cửa sổ khi nhắm mắt `>= 0.45s` (`EAR < 0.12`), cổng độ tin cậy (`base >= 0.14`, `IQR <= 0.12`, `valid_ratio >= 0.60`), `mult=0.70`, `hyst=0.015`, `default_thr=0.230`.
- **Hybrid Fusion (`H3a_borderline_d75_m25`):** `deep_ear_ratio=0.75`, `svm_open_veto_margin=0.25`, `hybrid_use_ear_blink=True` (tách đếm chớp mắt bằng EAR).
- **Temporal Detector:** `blink_min=0.025s`, `blink_max=0.60s`, `L1=1.2s`, `L2=2.0s`, `L3=4.0s`, `recovery=0.5s`, `evidence_cap=6.0s`, `tracking_lost_grace=0.3s`.
- **Chia tập độc lập chủ thể:** `0` subject overlap trên cả `Eyeblink8` (`DEV={EB8_S1, EB8_S2, TF_S1}`, `TEST={EB8_S3, EB8_S4}`) và `NITYMED+FL3D` (`11` Dev subjects vs `8` Held-out Test subjects).
- **Toàn vẹn checksum trước & sau đánh giá:** **12/12 tệp đóng băng khớp 100%** (bao gồm `models/eye_state_svm.joblib`, `models/face_landmarker.task` SHA-256 `64184e229b263107...`, `configs/eye_recognition_freeze.json` SHA-256 `d44898391c27b5e5...`, và toàn bộ module `src/`).

---

## 2. Kết quả Locked RGB Evaluation (Độc lập theo Modality, `MEASURED`)

Ba phương pháp được chạy trên cùng frame và timestamp của từng video Locked Test:
1. **`EAR + C1`:** Chỉ sử dụng EAR + hiệu chuẩn bền vững `C1` + `DriverTemporalAnalyzer` (không dùng SVM).
2. **`Frozen SVM R0`:** Chỉ sử dụng Eye ROI `R0` + HOG/SVM đóng băng + `DriverTemporalAnalyzer` (không phụ thuộc hiệu chuẩn EAR).
3. **`Hybrid H3a + C1`:** Kết hợp EAR + `C1` + Frozen SVM `R0` theo chính sách biên `H3a` + đếm chớp mắt bằng EAR.

### 2.1. Dataset A — Eyeblink8 Locked Test (`RGB_DAYTIME_INDOOR`)

- **Phạm vi:** `2` chủ thể chưa từng xuất hiện khi tuning (`EB8_S3`, `EB8_S4`), `4` video (`vid8`, `vid9`, `vid10`, `vid11_glasses`), `29,627` dòng nhãn `.tag`, **`186` blink events** (`183` complete + `3` incomplete), `0` sự kiện nhắm mắt kéo dài `>= 1.2s` (mọi cảnh báo `L1+` đều là cảnh báo nhầm).

| Phương pháp | Cal OK | Avail | Valid Cov | Acc (cov / pen) | CLOSED P | CLOSED Rec (+UNK) | Macro F1 (cov / **pen**) | OPEN FPR | Blink P / R / **F1** (Comp Rec) | FA L1 (FA/phút) | Sticky CLOSED |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EAR + C1` | 100.0% (4/4) | 98.39% | 100.00% | 96.37% / 96.37% | 40.30% | **99.57%** | 0.7774 / 0.7774 | 3.71% | 0.949 / 0.903 / **0.9256** (90.71%) | 6 (0.37/m) | 272 |
| `Frozen SVM R0` | — | 100.00% | 89.11% | 95.47% / 85.07% | 36.90% | 95.48% | 0.7572 / 0.7250 | 4.63% | 0.460 / 0.306 / 0.3677 (31.15%) | 4 (0.24/m) | 124 |
| **`Hybrid H3a + C1`** | **100.0% (4/4)** | **98.39%** | **99.23%** | **97.96% / 97.20%** | **54.63%** | **99.00%** | **0.8475 / 0.8448** | **2.08%** | **0.944 / 0.903 / 0.9231** (90.71%) | **3 (0.18/m)** | **165** |

**Kết quả theo chủ thể (`Eyeblink8 Locked Test`):**

| Chủ thể | Phương pháp | Acc (cov) | Macro F1 (pen) | CLOSED Rec (+UNK) | OPEN FPR | Blink F1 | FA L1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `EB8_S3` (`vid8`, `vid9`, không kính) | `EAR + C1` | 97.43% | 0.8129 | 99.14% | 2.61% | 0.9130 | 3 |
| `EB8_S3` (`vid8`, `vid9`, không kính) | `Frozen SVM R0` | 98.48% | 0.8505 | 94.38% | 1.53% | 0.6290 | 1 |
| `EB8_S3` (`vid8`, `vid9`, không kính) | **`Hybrid H3a + C1`** | **98.45%** | **0.8650** | **98.00%** | **1.57%** | **0.9130** | **2** |
| `EB8_S4` (`vid10`, `vid11_glasses`) | `EAR + C1` | 95.14% | 0.7475 | 100.00% | 4.99% | 0.9333 | 3 |
| `EB8_S4` (`vid10`, `vid11_glasses`) | `Frozen SVM R0` | 91.55% | 0.6394 | 96.59% | 8.72% | 0.1935 | 3 |
| `EB8_S4` (`vid10`, `vid11_glasses`) | **`Hybrid H3a + C1`** | **97.39%** | **0.8263** | **100.00%** | **2.68%** | **0.9292** | **1** |

- **Phân tích video đeo kính (`eb8_s4_vid11_glasses`):** `Frozen SVM R0` chịu ảnh hưởng mạnh từ phản xạ kính (`Macro F1 pen = 0.4141`, `OPEN FPR = 31.49%`, `3` FA), trong khi **`Hybrid H3a + C1`** vẫn bảo toàn và vượt cả `EAR + C1` (`Macro F1 pen = 0.7218` vs `0.7056`, `CLOSED Rec+U = 100.0%`, `OPEN FPR = 6.86%` vs `7.74%`, `Blink F1 = 0.9025`, `1` FA).
- **Đối chiếu Dev vs Locked Test (`Hybrid H3a + C1`):** `Macro F1 pen` thay đổi `0.9354 (Dev) -> 0.8448 (Test)` chủ yếu do tỷ lệ khung mắt mở bị híp/đeo kính ở `vid11_glasses`; **`Blink F1` thậm chí tăng `0.8964 -> 0.9231`** và **`Hybrid H3a + C1` giảm `50%` cảnh báo nhầm (`6 -> 3`) và `43.9%` `OPEN FPR` (`3.71% -> 2.08%`) so với `EAR + C1`** trên chủ thể hoàn toàn mới.

---

### 2.2. Dataset B — NITYMED + FL3D Held-out Test (`RGB_NIGHT_REAL_CAR`)

- **Phạm vi:** `8` chủ thể hoàn toàn mới (`NIT_S04`, `NIT_S06` đeo kính, `NIT_S10`, `NIT_S12`, `NIT_S15`, `NIT_S16`, `NIT_S18`, `NIT_S19`), `19` video 720p xe thật ban đêm, **`70` sự kiện nhắm mắt kéo dài `>= 1.2s`** (gồm `32` sự kiện `>= 2.0s` cho L2 và `2` sự kiện `>= 4.0s` cho L3), `41` đợt ngáp (`yawning` tách riêng khỏi nhãn nhị phân `OPEN/CLOSED`). Mẫu số sự kiện cố định `= 70` (không loại bỏ sự kiện giao thoa hiệu chuẩn).

| Phương pháp | Cal OK | Dur (med/max) | Avail | Valid Cov | Acc (cov / pen) | CLOSED P | CLOSED Rec (+UNK) | Macro F1 (cov / **pen**) | OPEN FPR | Prolonged Rec (L1 / L2 / L3) | Confirmed OPEN FA (/phút) | Yawn Alerts | Unlabeled Alerts | Det / Rec Delay (med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EAR + C1` | 94.7% (18/19) | 3.20s / 10.0s | 92.15% | 99.50% | 92.67% / 92.21% | 79.31% | **97.40%** | 0.9116 / 0.9097 | 9.07% | **66/70 (94.3%)** / 28/32 / 1/2 | 13 (0.72/m) | 14 | 8 | 1.16s / 0.00s |
| `Frozen SVM R0` | — | 0.00s | 100.00% | 74.38% | 91.49% / 68.05% | 78.79% | 78.54% | 0.8994 / 0.7823 | 9.73% | 38/70 (54.3%) / 13/32 / 1/2 | **2 (0.10/m)** | 7 | 3 | 1.28s / 0.12s |
| **`Hybrid H3a + C1`** | **94.7% (18/19)** | **3.20s / 10.0s** | **92.15%** | **97.37%** | **96.36% / 93.83%** | **90.10%** | **95.28%** | **0.9543 / 0.9431** | **3.82%** | **64/70 (91.4%)** / **27/32** / **1/2** | **5 (0.28/m)** | **12** | **7** | **1.20s / 0.00s** |

**Phân tầng theo kết quả hiệu chuẩn (`Hybrid H3a + C1` trên `NITYMED+FL3D Test`):**
- **Nhóm hiệu chuẩn thành công (`CAL:OK`, `18/19` video, `70/70` sự kiện):** `Valid Cov = 97.35%`, `Acc = 96.47%`, **`Macro F1 pen = 0.9447`**, `CLOSED Rec (+UNK) = 95.28%`, `OPEN FPR = 3.67%`, `Prolonged Rec = 64/70 (91.43%)`.
- **Nhóm fallback không đáng tin cậy (`UNRELIABLE`, `1/19` video — `nit_s19_3131` clip ngáp `26.8s`, `0` sự kiện `microsleep`):** `C1` từ chối trung thực (`LOW_VALID_RATIO(0.59)`, `resets=1`, `dur=10.0s`, fallback ngưỡng mặc định `0.230`), `Valid Cov = 98.72%`, `Acc = 88.74%`, `OPEN FPR = 11.26%`, `0` confirmed OPEN FA (`2` cảnh báo rơi vào lúc ngáp).

**Kết quả theo chủ thể (`NITYMED+FL3D Held-out Test` — `Hybrid H3a + C1` vs `EAR + C1`):**

| Chủ thể (Kính) | `EAR + C1` F1 pen | `Hybrid H3a + C1` F1 pen | `EAR + C1` OPEN FPR | `Hybrid` OPEN FPR | `EAR + C1` P_Rec | `Hybrid` P_Rec | `EAR` OPEN FA | `Hybrid` OPEN FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NIT_S04` (Không) | 0.8619 | **0.9189** | 13.33% | **3.97%** | 12/13 | **12/13** | 0 | 0 |
| `NIT_S06` (**Có kính**) | **0.9516** | 0.9421 | 1.46% | **0.73%** | **13/13** | 12/13 | 0 | 0 |
| `NIT_S10` (Không) | 0.9521 | **0.9559** | 6.02% | **4.95%** | 16/17 | **16/17** | 1 | **0** |
| `NIT_S12` (Không) | **0.9576** | 0.9555 | 8.88% | **5.66%** | **10/11** | 9/11 | 0 | 0 |
| `NIT_S15` (Không) | 0.9546 | **0.9758** | 6.60% | **2.36%** | 13/14 | **13/14** | 3 | **1** |
| `NIT_S16` (Không) | 0.9029 | **0.9822** | 10.02% | **0.60%** | 0/0 | 0/0 | 1 | **0** |
| `NIT_S18` (Không) | 0.7704 | **0.8645** | 12.12% | **5.69%** | 2/2 | **2/2** | 6 | **3** |
| `NIT_S19` (Không, chỉ Yawning) | 0.4592* | **0.4789*** | 15.08% | **5.89%** | 0/0 | 0/0 | 2 | **1** |

*\*Ghi chú `NIT_S19`: chỉ có các clip `Yawning` (`0` frame `GT=CLOSED`), nên `CLOSED F1 = 0.0` làm trần lý thuyết của `Macro F1 = 0.50`; `Hybrid` đạt `94.11%` accuracy và cắt giảm `OPEN FPR` từ `15.08% -> 5.89%`.*

- **Đối chiếu Dev vs Held-out Test (`Hybrid H3a + C1`):** Tổng quát hóa rất tốt sang 8 chủ thể ban đêm mới: **`Macro F1 pen` tăng từ `0.9124 (Dev) -> 0.9431 (Test)`**, `OPEN FPR` giảm **`4.63% -> 3.82%`**, `Confirmed OPEN FA` giảm **`0.42/m -> 0.28/m`** (`-61.5%` so với `EAR + C1` `0.72/m`), trong khi vẫn duy trì **`Prolonged Recall = 64/70 (91.4%)`** (chênh `-2.9 pp` / `2` sự kiện ngắn sát biên so với `EAR + C1` `94.3%`, vượt xa `Frozen SVM R0` `54.3%`).

---

### 2.3. Tham chiếu Bảo lưu — MRL Eye Dataset Locked IR Test (`IR_EYE_PATCHES`, từ `DMS-ML-02`)

Giữ nguyên kết quả đã khóa từ `DMS-ML-02` (tách biệt hoàn toàn, không gộp với RGB):
- **Phạm vi:** `5` chủ thể độc lập (`12,667` ảnh patch mắt hồng ngoại grayscale).
- **Frozen HOG + Linear SVM (`db0c26d84066fb59...`):** `Accuracy = 85.03%`, `Balanced Acc = 85.13%`, `Macro F1 = 0.8500`, `CLOSED Recall = 79.28%`, `CLOSED Precision = 90.10%`, `ROC-AUC = 0.9334`, `PR-AUC = 0.9331` (không kính: `91.86%` Acc / `93.36%` CLOSED Recall; kính + phản xạ mạnh `reflection=2`: `49.02%` CLOSED Recall).

---

## 3. Kiểm chứng Runtime & Hiệu năng (`MEASURED` trên video công khai)

Chạy bằng `src/evaluation/run_runtime_verification.py` (lưu tại `artifacts/evaluation/runtime_benchmark.json`), tách biệt **Headless benchmark** với **Runtime có HUD tiếng Việt + 2 khung ROI + letterbox 1080p**:

| Chế độ / Kịch bản | Độ phân giải nguồn | Steady FPS | Latency Median | Latency p95 | Peak RSS (OS) |
|---|---|---:|---:|---:|---:|
| `EAR + C1` (Headless) | 640×480 (`Eyeblink8`) | **82.75 FPS** | 11.78 ms | 13.62 ms | 230.5 MB |
| `Frozen SVM R0` (Headless) | 640×480 (`Eyeblink8`) | **71.66 FPS** | 13.70 ms | 15.39 ms | 238.0 MB |
| `Hybrid H3a + C1` (Headless) | 640×480 (`Eyeblink8`) | **68.27 FPS** | 14.34 ms | 17.03 ms | 238.6 MB |
| `Unified EAR + Compare` (Headless) | 640×480 (`Eyeblink8`) | **67.87 FPS** | 14.14 ms | 16.99 ms | 238.6 MB |
| `Hybrid H3a + C1` + **HUD Unicode + ROI + 1080p LB** | 640×480 (`Eyeblink8`) | **50.06 FPS** | **19.67 ms** | **22.28 ms** | 274.2 MB |
| `EAR + C1` (Headless) | 1280×720 (`NITYMED`) | **59.78 FPS** | 16.35 ms | 18.94 ms | 273.0 MB |
| `Hybrid H3a + C1` (Headless) | 1280×720 (`NITYMED`) | **51.22 FPS** | 19.00 ms | 23.14 ms | 273.9 MB |
| `Hybrid H3a + C1` + **HUD Unicode + ROI + 1080p LB** | 1280×720 (`P1043089_720`, 3,120 fr) | **34.84 FPS** | **26.57 ms** | 41.77 ms | 274.2 MB |

- **Phân rã độ trễ từng chặng (`1280×720 -> 1080p HUD`, median / p95):** Capture `1.71 / 2.79 ms`, MediaPipe `10.73 / 16.28 ms`, Eye ROI + Frozen SVM `2.88 / 4.61 ms`, Temporal + Hybrid `0.049 / 0.075 ms`, HUD tiếng Việt + 2 ROI `7.17 / 12.23 ms`, Letterbox 1080p `1.01 / 1.65 ms`.
- **Xác minh chức năng end-to-end trên video thật (`P1043089_720.mp4` + `27122013_151644_cam.avi`):**
  - Timestamp tăng nghiêm ngặt (`True`), hiệu chuẩn `C1` hoàn tất (`CAL:OK`, `thr=0.1693` & `0.2159`).
  - Ghi nhận đủ 3 trạng thái `OPEN / CLOSED / UNKNOWN`, mất dấu `TRACKING_LOST` (`27` frames) và khôi phục `TRACKING_OK`.
  - Đếm chớp mắt (`2` & `21`), phát hiện nhắm mắt kéo dài tăng cấp đủ **`L1 -> L2 -> L3`** (`alert_levels_seen = [1, 2, 3]`), **phục hồi sau cảnh báo (`recovered_after_alert = True`)**.
  - Bảo toàn tỷ lệ khung hình khi letterbox sang `1280×720` và `1920×1080` (`aspect_ratio_preserved = True`), kết thúc EOF sạch (`eof_reached_cleanly = True`) và giải phóng tài nguyên không rò rỉ.
- **Tuyên bố trung thực:** Kiểm thử trực tiếp với **webcam sống** và **loa âm thanh vật lý** là **`NOT_VERIFIED`** trong nhiệm vụ này theo chỉ đạo hoãn kiểm thử thủ công của Owner.

---

## 4. Phân tích Failure Cases & Hạn chế

### 4.1. Phân tích 6/70 sự kiện nhắm mắt kéo dài bị bỏ sót của `Hybrid H3a + C1` trên `NITYMED+FL3D Test`
1. **Giao thoa cửa sổ hiệu chuẩn mở đầu (`1` sự kiện):** `nit_s15_3089` (`t=2.08..3.48s`, `1.40s`) diễn ra trong 3.5 giây đầu khi `C1` đang hiệu chuẩn và reset để tránh nhiễm mẫu nhắm mắt; toàn bộ **`13/13` (100%)** sự kiện sau đó (kể cả sự kiện L3 `5.36s`) đều được bắt chính xác.
2. **Sát biên ngưỡng 1.20 giây (`3` sự kiện):** `nit_s10_2797` (`80.80..82.00s`), `nit_s12_3068` (`52.08..53.28s` & `89.44..90.64s`) có thời lượng GT đúng `1.20s` (30 frame); chỉ cần 1–2 frame chuyển tiếp hoặc `SVM OPEN` vùng biên khiến `evidence` dừng ở `~1.05–1.16s < 1.20s`.
3. **Kính + sự kiện ngắn (`1` sự kiện):** `nit_s06_2772` (`5.76..7.12s`, `1.36s`, tài xế đeo kính; tổng `NIT_S06` vẫn đạt `12/13 = 92.3%`).
4. **Bất đồng vùng biên EAR–SVM (`1` sự kiện):** `nit_s04_2762` (`34.64..36.84s`, `2.20s`) — cả `EAR + C1` (`12/13`) và `Hybrid H3a + C1` (`12/13`) cùng bỏ sót sự kiện này do độ mở mí mắt ban đêm dao động quanh ngưỡng đóng/mở.

### 4.2. Phân tích `L3 Recall = 1/2 (50.0%)`
Tập Held-out Test chỉ có **`n = 2`** sự kiện GT `>= 4.0s`:
- `nit_s15_3089` (`55.88..61.24s`, `5.36s`): cả 3 phương pháp đều lên tới **L3**.
- `nit_s06_2772` (`117.44..121.56s`, `4.12s`, đeo kính): vừa vượt ngưỡng `4.0s` đúng `0.12s`; cả `EAR + C1`, `SVM R0` và `Hybrid H3a + C1` đều báo động tới **L2** nhưng thiếu vài chục ms do độ trễ khép mí/mở mí ở hai đầu sự kiện.

### 4.3. Phân tích 5 Confirmed OPEN False Alarms của `Hybrid H3a + C1` trên `NITYMED+FL3D Test`
- Chỉ còn **`5` cảnh báo nhầm** trên nền `OPEN` trong `18.02` phút giám sát (`0.28/phút`, giảm `61.5%` so với `13` của `EAR + C1`): tập trung tại `NIT_S18` (`3` lần khi cúi đầu/híp mắt lúc chuẩn bị ngáp), `NIT_S15` (`1` lần kéo dài `0.24s`), và `NIT_S19` (`1` lần `0.04s`).
- `12` cảnh báo rơi vào nhãn `yawning` được báo cáo tách biệt do FL3D không gán nhãn nhị phân mắt trong khi ngáp (thực tế nhiều tài xế nhắm mắt chặt khi ngáp).

### 4.4. Hạn chế còn tồn tại
1. Chưa có tập video RGB công khai gắn nhãn FACS Action Units cho híp mắt (`AU7/AU41–46`) vì `BP4D/BP4D+/DISFA` yêu cầu đăng ký truy cập học thuật.
2. Ở độ phân giải `1280×720` kèm HUD tiếng Việt + letterbox 1080p, `p95` chạm `41.77 ms` (dù trung vị `26.57 ms` / `34.84 FPS` vẫn vượt 30 FPS); nguồn webcam mặc định `640×480` đạt `50.06 FPS` (`p95 = 22.28 ms`).
3. Kiểm thử thực tế bằng webcam sống và loa vật lý được giữ nguyên ở trạng thái **`NOT_VERIFIED`** đến khi hoàn thiện toàn bộ chức năng và giao diện PySide6 theo kế hoạch của Owner.

---

## 5. Danh mục Biểu đồ & Artifact Đã Tạo

- Dữ liệu đầy đủ: `artifacts/evaluation/locked_rgb_evaluation.json`, `artifacts/evaluation/locked_rgb_summary.csv`, `artifacts/evaluation/locked_rgb_per_subject.csv`, `artifacts/evaluation/runtime_benchmark.json`.
- Biểu đồ phục vụ báo cáo học phần (`artifacts/evaluation/charts/`, không chứa ảnh khuôn mặt):
  - `01_ear_svm_hybrid_comparison.png` — So sánh EAR + C1 vs Frozen SVM R0 vs Hybrid H3a + C1 trên cả 2 Locked RGB Tests.
  - `02_precision_recall_f1.png` — CLOSED Precision / Recall (incl. UNK) / F1 (pen. UNK) & OPEN FPR.
  - `03_confusion_matrices.png` — 6 ma trận nhầm lẫn kèm cột `UNKNOWN`.
  - `04_prolonged_closure_and_fa.png` — Prolonged Closure Recall theo cấp `L1/L2/L3` & Confirmed OPEN False Alarms/phút.
  - `05_runtime_fps_latency.png` — Thông lượng FPS & độ trễ median/p95 (`Headless` vs `Runtime + HUD`).

---

## 6. Ghi chú Làm rõ Hậu kiểm (`DMS-POSE-01` Phase A — Không ghi đè số liệu One-Shot gốc)

Để đảm bảo minh bạch tuyệt đối về mẫu số và định nghĩa chỉ số trong bảng đánh giá một lần ở Mục 2:

1. **Giải thích chênh lệch mẫu số frame `GT-known` giữa `EAR/Hybrid` và `SVM R0`:**
   - `EAR + C1` và `Hybrid H3a + C1` chạy hiệu chuẩn mở đầu `C1` (`~3.2s/video`, tối đa `10.0s`), các frame trong lúc hiệu chuẩn không đưa vào ma trận nhầm lẫn giai đoạn giám sát (`monitoring_availability = post_cal_frames / total_video_frames`); riêng mẫu số đánh giá **sự kiện** (`186` blinks ở Eyeblink8, `70` prolonged events ở NITYMED+FL3D) luôn giữ cố định 100% toàn video (không loại bỏ sự kiện giao thoa hiệu chuẩn).
   - `Frozen SVM R0` không yêu cầu hiệu chuẩn EAR nên giám sát từ frame `0` (`monitoring_availability = 100.0%`).
   - Cụ thể:
     - **Eyeblink8 Locked Test:** `29,769` tổng frame (`28,752` frame `GT-known`). Giai đoạn hiệu chuẩn `C1` chiếm `480` frame (`332` frame `GT-known`), còn **`28,420`** frame `GT-known` sau hiệu chuẩn (`monitoring_availability = 98.39%`).
     - **NITYMED+FL3D Held-out Test:** `29,340` tổng frame (`17,530` frame `GT-known`). Giai đoạn hiệu chuẩn `C1` chiếm `2,302` frame (`1,359` frame `GT-known`, gồm `18` video `~3.2s` và `1` video `10.0s`), còn **`16,171`** frame `GT-known` sau hiệu chuẩn (`monitoring_availability = 92.15%`).
2. **Phân biệt rõ các định nghĩa chỉ số:**
   - `monitoring_availability`: tỷ lệ frame ở trạng thái giám sát (sau hiệu chuẩn) trên tổng số frame của video.
   - `valid_coverage`: tỷ lệ frame dự đoán nhị phân hợp lệ (`OPEN/CLOSED`, khác `UNKNOWN`) trên tập frame `GT-known` trong giai đoạn giám sát.
   - `Macro F1 penalizing UNKNOWN`: coi `UNKNOWN` trên `GT=CLOSED` là `FN_closed` và `UNKNOWN` trên `GT=OPEN` là `FN_open` (không thể làm đẹp điểm bằng cách trả `UNKNOWN`).
   - `OPEN FPR`: các bảng ở Mục 2 báo cáo **`OPEN FPR on covered` = `FP / (FP + TN)`** (nghiêm ngặt hơn `OPEN FPR on all OPEN GT = FP / (FP + TN + UNK_on_OPEN)`, cả hai giá trị đều lưu trong `locked_rgb_evaluation.json`).
   - **Phạm vi cảnh báo nhầm:** Trên Eyeblink8 (`0` sự kiện nhắm mắt kéo dài), mọi cảnh báo `L1+` đều là cảnh báo nhầm (`false_l1_total`). Trên NITYMED+FL3D, mọi cảnh báo không khớp sự kiện `microsleep` (`total_unmatched_alerts`) được tách rõ thành `confirmed_open_fa` (xác nhận trên frame `OPEN`), `yawning_context_alerts` (xảy ra khi ngáp — không có nhãn nhị phân mắt) và `unlabeled_unknown_alerts`.
3. **So sánh hậu kiểm trên đúng tập frame chung sau hiệu chuẩn (Post-hoc Common-Frame Comparison — tính từ cache Locked Test đã lưu, không chạy tuning):**
   - **Eyeblink8 (`28,420` frame chung):** `EAR + C1` (`F1_pen=0.7774`, `FPR_cov=3.71%`, `FPR_all=3.71%`), `SVM R0` (`Cov=89.16%`, `F1_pen=0.7235`, `C_Rec+U=95.41%`, `FPR_cov=4.67%`, `FPR_all=4.16%`), **`Hybrid H3a + C1`** (`Cov=99.23%`, **`F1_pen=0.8448`**, `C_Rec+U=99.00%`, `FPR_cov=2.08%`, `FPR_all=2.07%`).
   - **NITYMED+FL3D (`16,171` frame chung):** `EAR + C1` (`F1_pen=0.9097`, `FPR_cov=9.07%`, `FPR_all=9.01%`), `SVM R0` (`Cov=73.46%`, `F1_pen=0.7856`, `C_Rec+U=78.93%`, `FPR_cov=9.24%`, `FPR_all=6.48%`), **`Hybrid H3a + C1`** (`Cov=97.37%`, **`F1_pen=0.9431`**, `C_Rec+U=95.28%`, `FPR_cov=3.82%`, `FPR_all=3.71%`).
   - **Kết luận hậu kiểm:** Thứ tự xếp hạng và kết luận lựa chọn `Hybrid H3a + C1` hoàn toàn bất biến trên tập frame chung.

