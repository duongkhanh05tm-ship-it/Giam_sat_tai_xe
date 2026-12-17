# Dữ liệu bổ sung cho báo cáo — Nhóm 13

**Phạm vi.** Bổ sung cho [THONG_SO_VA_KET_QUA_THUC_NGHIEM.md](../docs/report/THONG_SO_VA_KET_QUA_THUC_NGHIEM.md) (mốc `dms-demo-01`, `3567f7e`). Tất cả script chạy tại HEAD `34eed0a`. Giữa `3567f7e` và `34eed0a` chỉ có `PROGRESS.md` và tài liệu báo cáo thay đổi (`git diff --stat`). Vì vậy mã, cấu hình và mô hình giống hệt mốc demo.

**Những việc không làm.** Không huấn luyện lại, không chọn lại mô hình hay ngưỡng, không chạy lại Locked Evaluation trên video, không sửa `models/`, `configs/`, `artifacts/`, `src/`. Mọi tệp mới nằm trong `report_extra/`.

**Nhãn** dùng như tài liệu gốc:
- **MEASURED**: đọc trực tiếp từ tệp kết quả đã lưu.
- **DERIVED**: tính từ số đã lưu bằng công thức ghi kèm, hoặc suy luận lại bằng mô hình đóng băng rồi đối chiếu với số đã lưu.
- **NOT_VERIFIED**: chưa có bằng chứng.

Cách tái lập, chạy từ thư mục gốc của kho:

```powershell
.\.venv\Scripts\python.exe report_extra\scripts\s1_capture_ui.py      # ~1 phút, Qt offscreen
.\.venv\Scripts\python.exe report_extra\scripts\s2_candidates.py
.\.venv\Scripts\python.exe report_extra\scripts\s3_roc_mrl_test.py    # ~40 s
.\.venv\Scripts\python.exe report_extra\scripts\s4_per_subject.py
.\.venv\Scripts\python.exe report_extra\scripts\s5_eye_samples.py     # ~40 s
```

---

## 1. Ảnh chụp giao diện PySide6

**Cách chụp.** Dùng `MainWindow` thật, màn **Phân tích video**, worker và `MonitoringEngine` như khi chạy `run.bat`. Qt chạy offscreen, chụp bằng `QWidget.grab()` ở 1366 × 768, hệ số 1,00. Chế độ Hybrid + C1 (mặc định giao diện), xử lý nhanh (không phát theo thời gian thực), tắt âm, tắt ghi nhật ký, R05 tắt, viền mắt bật. Chỉ tạm dừng worker trong lúc chụp và không thay đổi timestamp nào. Ô hiển thị chỉ giữ khung mới nhất, nên điều kiện chụp là "khung **hiển thị** đầu tiên thỏa trạng thái". Mốc thực tế được ghi lại theo từng ảnh.

| Ảnh | Video (Dev) | Giây nguồn (fid từ 0) | Trạng thái hiển thị |
|---|---|---|---|
| [ui_a_calibrating.png](ui_a_calibrating.png) | `02_…P1043115.mp4` | 2,00 (50) | C1 `COLLECTING` 61%, mắt mở, T tạm = 0,230 (mặc định) |
| [ui_b_monitoring_normal.png](ui_b_monitoring_normal.png) | `02_…P1043115.mp4` | 3,60 (90) | Đã chốt C1, T = 0,2264, mắt mở, cấp 0 |
| [ui_c_alert_L2.png](ui_c_alert_L2.png) | `02_…P1043115.mp4` | 6,24 (156) | `DROWSINESS_WARNING` cấp 2, E = O = 2,00 s, nguồn EYE |
| [ui_c_alert_L3.png](ui_c_alert_L3.png) | `03_…P1042793.mp4` | 30,36 (759) | Cấp 3, E = O = 4,00 s, T dự phòng 0,230 |
| [ui_d_video_summary_eof.png](ui_d_video_summary_eof.png) | `04_ngap_ban_dem_P1043120.mp4` | Hết video, 418/418 khung | Tổng kết: 13 chớp, 0 sự kiện mắt, C1 thành công |

**Nguồn · MEASURED · Dev · `34eed0a` (mã như `3567f7e`).** [ui_captures.json](ui_captures.json) lưu đủ `snapshot` lúc chụp và SHA-256 của ba video. Script: [s1_capture_ui.py](scripts/s1_capture_ui.py). fid = round(giây × 25), là DERIVED.

**Đối chiếu.** Mốc L2 6,24 s (156), L3 30,36 s (759), T = 0,2264 và 0,2300 trùng bảng mục 11.3 của tài liệu gốc. Đường chạy giao diện cho cùng kết quả với lượt đo không GUI.

**Cảnh báo**
- **WARNING · bản quyền và quyền riêng tư.** Video 02–04 thuộc NITYMED, giấy phép **CC BY-ND 4.0 (không phái sinh)**. Ảnh chụp chứa khung hình đã thu nhỏ và vẽ viền mắt lên. Việc này có thể bị coi là tác phẩm phái sinh. Ảnh L2 và L3 còn thấy rõ **một người thứ hai** ở ghế sau. Owner hoặc Project Lead cần quyết định có in các ảnh này hay không. Phương án thay thế: dùng ảnh trong `artifacts/ui_screenshots/ui_02/` dựng từ Simuletic (CC BY-NC-SA 4.0), hoặc che mặt người phía sau. Ghi nguồn NITYMED (Nikos Petrellis) và nhãn FL3D (Matjaz Muc) nếu sử dụng. Không commit các ảnh này.
- FPS hiển thị trên ảnh (≈ 44–53) đo khi xử lý nhanh, **không phải benchmark**.
- 13 chớp ở video 04 là đầu ra của hệ thống. Clip này không có GT chớp (FL3D không đủ nhãn chớp), nên đúng/sai là **NOT_VERIFIED**.
- Mục (d) chụp màn tổng kết video thay cho màn Tùy chọn. Màn Cài đặt đã có sẵn ở `artifacts/ui_screenshots/ui_02/settings_1366x768.png` (`762c758`).

---

## 2. Bảng 17 ứng viên mô hình (chọn trên Validation)

Dữ liệu đầy đủ: [candidates.csv](candidates.csv), gồm thêm Accuracy, Recall/Precision CLOSED, ROC-AUC Validation và thời gian huấn luyện. Bảng dưới xếp theo Macro F1 Validation.

| # | Ứng viên | Ảnh | Chuẩn hóa | o | ppc | cpb | sqrt | Scaler | C | Chiều | Hội tụ (vòng) | Macro F1 Val | ms/mắt (trung vị) |
|---:|---|---|---|---:|---|---|---|---|---:|---:|---|---:|
| 1 | **C1s_B4_size48_ppc8_o8_raw01_scaler_C0p01** ✔ | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | **Có** | 0,01 | 800 | Có (11) | **0,910621** | 1,4734 |
| 2 | B4_size48_ppc8_o8_raw01 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Không | 1,0 | 800 | Có (12) | 0,909120 | 1,1259 |
| 3 | C1_B4_size48_ppc8_o8_raw01_C0p1 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Không | 0,1 | 800 | Có (8) | 0,909038 | 1,0840 |
| 4 | A0_base_48_ppc8_o9_raw01 | 48 | raw 0–1 | 9 | 8×8 | 2×2 | Không | Không | 1,0 | 900 | Có (12) | 0,908803 | 1,8423 |
| 5 | B5_size48_ppc8_o9_minmax | 48 | min-max theo ảnh | 9 | 8×8 | 2×2 | Không | Không | 1,0 | 900 | Có (12) | 0,908803 | 1,1424 |
| 6 | C1s_B4_size48_ppc8_o8_raw01_scaler_C0p1 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Có | 0,1 | 800 | Có (12) | 0,908724 | 1,3493 |
| 7 | C2_B5_size48_ppc8_o9_minmax_C10p0 | 48 | min-max | 9 | 8×8 | 2×2 | Không | Không | 10,0 | 900 | Có (14) | 0,908724 | 1,2634 |
| 8 | C1_B4_size48_ppc8_o8_raw01_C10p0 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Không | 10,0 | 800 | Có (14) | 0,908171 | 1,1068 |
| 9 | C1s_B4_size48_ppc8_o8_raw01_scaler_C1p0 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Có | 1,0 | 800 | Có (12) | 0,908013 | 1,8183 |
| 10 | C2_B5_size48_ppc8_o9_minmax_C0p1 | 48 | min-max | 9 | 8×8 | 2×2 | Không | Không | 0,1 | 900 | Có (9) | 0,905168 | 1,1252 |
| 11 | B7_size48_ppc8_o9_sqrt | 48 | raw 0–1 | 9 | 8×8 | 2×2 | **Có** | Không | 1,0 | 900 | Có (12) | 0,903660 | 1,1435 |
| 12 | C2_B5_size48_ppc8_o9_minmax_C0p01 | 48 | min-max | 9 | 8×8 | 2×2 | Không | Không | 0,01 | 900 | Có (6) | 0,894418 | 1,1476 |
| 13 | B2_size64_ppc8_o9_raw01 | 64 | raw 0–1 | 9 | 8×8 | 2×2 | Không | Không | 1,0 | 1.764 | Có (14) | 0,893500 | 1,6875 |
| 14 | C1_B4_size48_ppc8_o8_raw01_C0p01 | 48 | raw 0–1 | 8 | 8×8 | 2×2 | Không | Không | 0,01 | 800 | Có (7) | 0,892263 | 1,0606 |
| 15 | B3_size48_ppc6_o9_raw01 | 48 | raw 0–1 | 9 | 6×6 | 2×2 | Không | Không | 1,0 | 1.764 | Có (14) | 0,886900 | 1,4336 |
| 16 | B6_size48_ppc8_o9_clahe | 48 | **CLAHE** → 0–1 | 9 | 8×8 | 2×2 | Không | Không | 1,0 | 900 | Có (12) | 0,883203 | 1,3938 |
| 17 | B1_size32_ppc8_o9_raw01 | 32 | raw 0–1 | 9 | 8×8 | 2×2 | Không | Không | 1,0 | 324 | Có (9) | 0,823933 | 0,7952 |

**Nguồn · MEASURED · MRL Validation (8 người, 12.654 ảnh) · `0cdcc50`.** [candidate_results.csv](../artifacts/ml/candidate_results.csv), các cột `candidate_id`, `image_size`, `normalization`, `orientations`, `pixels_per_cell`, `cells_per_block`, `transform_sqrt`, `use_scaler`, `C`, `feature_dim`, `converged`, `n_iter`, `val_macro_f1`, `single_eye_median_ms`. Cột CLAHE suy từ `normalization = clahe_0_1`, chỉ B6 dùng CLAHE. Tất cả ảnh vuông (48 = 48 × 48). `block_norm = L2-Hys` ở mọi ứng viên.

**Vì sao chọn C1s… (DERIVED, chạy lại đúng hàm `select_best_candidate` trên số đã lưu).** [src/ml/train_svm.py:283-322](../src/ml/train_svm.py#L283-L322):
1. Lọc ứng viên hội tụ: cả 17/17 đều hội tụ.
2. Lấy Macro F1 Validation cao nhất là 0,910621.
3. Nhóm "gần tốt nhất" gồm các ứng viên chênh ≤ 0,001. **Chỉ có 1 ứng viên** trong nhóm này. Hạng 2 (B4, không scaler, nhanh hơn) kém **0,001501**, vượt dung sai.
4. Vì nhóm chỉ có một phần tử, các tiêu chí phá hòa (ưu tiên không scaler → ít chiều → nhanh hơn → F1 cao hơn) **không được dùng**. Mô hình có scaler thắng thuần túy nhờ F1.

Lý do tính lại khớp nguyên văn `validation_metrics.json → selection_rationale` ([s2_summary.json](s2_summary.json)).

**Lưu ý khi viết.** Không nên viết rằng mô hình được chọn "vì nhanh" hay "vì đơn giản". Nó chậm hơn B4 (1,47 so với 1,13 ms/mắt) và có thêm StandardScaler. Mức chênh 0,0015 Macro F1 trên Validation rất nhỏ, chỉ đúng theo luật chọn đã định trước.

### Quét ngưỡng trên Validation

[threshold_scan.csv](threshold_scan.csv), lấy từ `validation_metrics.json → threshold_analysis.sweep_sample`.

| Ngưỡng m | −0,6 | −0,5 | −0,4 | −0,3 | −0,2 | **−0,1** | **0,0** ✔ | 0,1 | 0,2 | 0,3 | 0,4 | 0,5 | 0,6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Macro F1 | 0,8739 | 0,8878 | 0,8971 | 0,9041 | 0,9105 | **0,9112** | **0,9106** | 0,9055 | 0,8960 | 0,8843 | 0,8680 | 0,8478 | 0,8257 |
| Recall CLOSED | 0,9665 | 0,9589 | 0,9490 | 0,9385 | 0,9265 | 0,9088 | 0,8922 | 0,8710 | 0,8456 | 0,8146 | 0,7772 | 0,7332 | 0,6893 |
| Precision CLOSED | 0,8209 | 0,8440 | 0,8636 | 0,8816 | 0,9010 | 0,9164 | 0,9296 | 0,9393 | 0,9447 | 0,9522 | 0,9572 | 0,9624 | 0,9638 |

**Nguồn · MEASURED · MRL Validation · `0cdcc50`.** Số trong bảng làm tròn 4 chữ số, CSV giữ 6 chữ số. Ngưỡng tốt nhất trên lưới là −0,1 (0,911233), hơn 0,0 là **0,000612**, dưới mức yêu cầu `min_gain_required = 0,003`. Vì vậy giữ **0,0** (`adopted_tuned_threshold = false`). Lưới chỉ có 13 điểm, bước 0,1.

---

## 3. Đường cong ROC trên MRL Locked Test

**Tìm dữ liệu đã lưu trước.** Điểm `m` từng ảnh và các cặp (FPR, TPR, ngưỡng) **không được lưu** ở đâu. Những chỗ đã tìm:
- `artifacts/ml/test_metrics.json`: chỉ có tổng hợp như `roc_auc`, `pr_auc`.
- `artifacts/ml/confusion_matrix.json`.
- `artifacts/ml/charts/05_test_roc_pr_curves.png`: chỉ là ảnh.
- `src/ml/evaluate_svm.py:260`: `roc_curve` chỉ tính trong bộ nhớ để vẽ rồi bỏ.
- `src/ml/metrics_utils.py:68`: chỉ trả AUC.
- `artifacts/ml/cache/test_93ae8723cf3271e5bed4/`: lưu đặc trưng HOG, không lưu điểm.

**Phép tính mới, là suy luận lại chứ không chọn lại.** Script [s3_roc_mrl_test.py](scripts/s3_roc_mrl_test.py) làm các bước sau:
1. Kiểm SHA-256 mô hình `db0c26d8…b5136b5` ✔ và `test.csv` `f6c75621…bfc0c0` ✔.
2. Nạp `EyeStateModelBundle` (có `verify_sha256`).
3. Trích HOG **lại từ ảnh gốc** bằng `bundle.extractor`, đúng đường `extract_from_file` mà `evaluate_svm.py` dùng, không ghi cache.
4. So với cache đã lưu (đọc chỉ-đọc): fingerprint cấu hình khớp, nhãn khớp, **chênh tuyệt đối lớn nhất của đặc trưng = 0,0**.
5. Tính `m = decision_function`.

| Kiểm tra | Kỳ vọng (tài liệu gốc) | Tính lại | Kết quả |
|---|---|---|---|
| ROC-AUC, 12.667 ảnh | 0,933435 | 0,933435 | Khớp |
| Ma trận ở ngưỡng 0 | TN 5663, FP 561, FN 1335, TP 5108 | TN 5663, FP 561, FN 1335, TP 5108 | Khớp |
| AUC không kính | 0,974549 (`test_subgroups.glasses.0`) | 0,974549 | Khớp |
| AUC có kính | 0,867631 (`test_subgroups.glasses.1`) | 0,867631 | Khớp |

**Nguồn · DERIVED (suy luận lại bằng mô hình đóng băng), đối chiếu MEASURED `0cdcc50` · MRL Locked Test, 5 người · `34eed0a`.** [s3_summary.json](s3_summary.json).

| Tệp | Nội dung |
|---|---|
| [roc_mrl_test.csv](roc_mrl_test.csv) | Cột `group, fpr, tpr, threshold`. Nhóm `all` (12.667 ảnh, 2.572 điểm), `glasses_0` (9.229 ảnh: 5.780 OPEN / 3.449 CLOSED, 1.070 điểm), `glasses_1` (3.438 ảnh: 444 OPEN / 2.994 CLOSED, 589 điểm). Tính bằng `sklearn.metrics.roc_curve` với mặc định `drop_intermediate=True`, đúng như hàm vẽ biểu đồ gốc. Điểm đầu có `threshold = inf`. |
| [test_scores_mrl.csv](test_scores_mrl.csv) | `m` và dự đoán của từng ảnh Test (`image_id, subject_id, glasses, label, m, pred`), không có điểm ảnh. Dùng để vẽ lại hoặc kiểm tra. |

**Cảnh báo.**
- Nhóm có kính chỉ có **444 ảnh OPEN**, nhóm không kính chủ yếu từ một số ít người. Chênh AUC phản ánh cả khác biệt người và phân bố lớp, không chỉ do kính (xem mục 4).
- Đường ROC chỉ để mô tả. **Không** dùng nó để chọn lại ngưỡng trên Test.

---

## 4. Kết quả theo từng người

### 4.1. MRL Locked Test (5 người) · [per_subject_mrl.csv](per_subject_mrl.csv)

| Người | Ảnh | OPEN | CLOSED | Tỉ lệ CLOSED | Ảnh có kính | Accuracy | Macro F1 | Recall CLOSED | Precision CLOSED |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0012 | 8.726 | 4.229 | 4.497 | 51,54% | 2.942 (33,7%) | 0,831996 | 0,831065 | 0,735157 | 0,923206 |
| s0017 | 1.648 | 329 | 1.319 | 80,04% | 0 | 0,987257 | 0,980352 | 0,987111 | 0,996937 |
| s0022 | 382 | 256 | 126 | 32,98% | 167 (43,7%) | 0,691099 | 0,671189 | 0,674603 | 0,524691 |
| s0026 | 1.246 | 837 | 409 | 32,83% | 0 | 0,842697 | 0,831439 | 0,889976 | 0,706796 |
| s0027 | 665 | 573 | 92 | 13,83% | 329 (49,5%) | 0,857143 | 0,716959 | 0,554348 | 0,485714 |
| Trung bình theo người | — | — | — | — | — | 0,842038 | 0,806201 | 0,768239 | — |

**Nguồn · MEASURED · MRL Locked Test · `0cdcc50`.** [test_metrics.json](../artifacts/ml/test_metrics.json) → `test_per_subject.<sid>`: `support_*`, `accuracy`, `macro_f1`, `closed_recall`, `closed_precision`, `confusion_matrix`. Dòng cuối lấy từ `test_per_subject_summary` (`accuracy.mean`, `macro_f1_two_class_subjects.mean`, `closed_recall.mean`). **DERIVED**: tỉ lệ CLOSED = `support_closed / support_total`. Số ảnh có kính đếm từ cột `glasses` của `data/manifests/test.csv`. CSV có thêm Balanced Accuracy, FPR, ROC-AUC, TN/FP/FN/TP.

**Đọc kết quả.** s0012 chiếm **68,9%** ảnh Test (8.726/12.667), nên số tổng hợp theo ảnh bị người này chi phối. Hai người có Macro F1 thấp nhất (s0022, s0027) đều có tỉ lệ ảnh đeo kính cao. Nhưng chỉ có 5 người, không đủ để tách tác động của kính khỏi tác động của người. Khoảng bootstrap 95% theo người của Macro F1 là [0,712; 0,898].

### 4.2. NIT Locked Test (8 người, 19 video) · [per_subject_nit.csv](per_subject_nit.csv)

Ký hiệu: Đợt GT = đợt nhắm ≥ 1,2 s; Phát hiện = đợt khớp ≥ L1; Sai OPEN = cảnh báo sai xác nhận được trên đoạn mắt mở; Cov = B/G; Acc B = (TP+TN)/B; Acc G = (TP+TN)/G (định nghĩa ở mục 9.2 tài liệu gốc).

| Người | Kính | Video | Đợt GT | EAR C1: phát hiện / sai OPEN | SVM R0: phát hiện / sai OPEN | Hybrid: phát hiện / sai OPEN | Hybrid Cov | Hybrid Acc B | Hybrid Acc G |
|---|---|---:|---:|---|---|---|---:|---:|---:|
| NIT_S04 | Không | 1 | 13 | 12 / 0 | 5 / 0 | 12 / 0 | 0,9519 | 0,9547 | 0,9087 |
| NIT_S06 | **Có** | 1 | 13 | 13 / 0 | 7 / 0 | 12 / 0 | 0,9659 | 0,9658 | 0,9328 |
| NIT_S10 | Không | 1 | 17 | 16 / 1 | 13 / 0 | 16 / 0 | 0,9913 | 0,9647 | 0,9563 |
| NIT_S12 | Không | 1 | 11 | 10 / 0 | 3 / 0 | 9 / 0 | 0,9739 | 0,9744 | 0,9489 |
| NIT_S15 | Không | 1 | 14 | 13 / 3 | 9 / 0 | 13 / 1 | 0,9791 | 0,9851 | 0,9644 |
| NIT_S16 | Không | 1 | 0 | — / 1 | — / 0 | — / 0 | 0,9708 | 0,9940 | 0,9650 |
| NIT_S18 | Không | 7 | 2 | 2 / 6 | 1 / 2 | 2 / 3 | 0,9790 | 0,9481 | 0,9281 |
| NIT_S19 | Không | 6 | 0 | — / 2 | — / 0 | — / 1 | 0,9764 | 0,9411 | 0,9188 |
| **Tổng** | | **19** | **70** | **66 / 13** | **38 / 2** | **64 / 5** | | | |

Cov, Acc B, Acc G của EAR C1 và SVM R0 theo từng người có trong CSV (cột `coverage`, `acc_B`, `acc_G`).

| Người | EAR Cov / Acc B / Acc G | SVM Cov / Acc B / Acc G |
|---|---|---|
| NIT_S04 | 1,0000 / 0,8868 / 0,8868 | 0,7075 / 0,9521 / 0,6736 |
| NIT_S06 | 0,9763 / 0,9669 / 0,9440 | 0,6432 / 0,7579 / 0,4874 |
| NIT_S10 | 1,0000 / 0,9574 / 0,9574 | 0,7694 / 0,9206 / 0,7083 |
| NIT_S12 | 0,9905 / 0,9712 / 0,9620 | 0,8278 / 0,9326 / 0,7720 |
| NIT_S15 | 0,9988 / 0,9577 / 0,9565 | 0,6610 / 0,9561 / 0,6319 |
| NIT_S16 | 0,9942 / 0,9238 / 0,9184 | 0,9227 / 0,9905 / 0,9140 |
| NIT_S18 | 1,0000 / 0,8891 / 0,8891 | 0,7631 / 0,9035 / 0,6895 |
| NIT_S19 | 1,0000 / 0,8492 / 0,8492 | 0,8802 / 0,9665 / 0,8507 |

**Nguồn · MEASURED · NITYMED + FL3D held-out Test · `424d45a`.** [locked_rgb_evaluation.json](../artifacts/evaluation/locked_rgb_evaluation.json) → `nitymed_fl3d_heldout_test.methods[].per_subject[]`: `prolonged_gt`, `prolonged_tp`, `confirmed_open_fa`, `frame_metrics.valid_coverage`, `accuracy_on_covered`, `accuracy_penalizing_unknown`. **DERIVED**: số video đếm từ `per_video[].subject_id`; dòng tổng là phép cộng. Tổng khớp tài liệu gốc mục 9.4 (66/70 và 13; 38/70 và 2; 64/70 và 5). Đối chiếu với [locked_rgb_per_subject.csv](../artifacts/evaluation/locked_rgb_per_subject.csv) trên các cột trùng: **0 sai khác**. CSV có thêm TP/FP/TN/FN/Uc/Uo, số khung G và B, ngáp và báo động thiếu nhãn.

**Cảnh báo.** 6/8 người chỉ có 1 video. NIT_S16 và NIT_S19 có 0 đợt GT nên recall không xác định ("—"), không phải 0. NIT_S18 và NIT_S19 đóng góp 13/19 video nhưng chỉ 2/70 đợt. Chỉ có **1 người đeo kính** (NIT_S06), nên không kết luận được về kính trên RGB.

### 4.3. EB8 Locked Test (2 người, 4 video) · [per_subject_eb8.csv](per_subject_eb8.csv)

| Người | Video | Cách | Cov | Acc B | Acc G | Precision chớp | Recall chớp | F1 chớp | L1+ (báo sai theo giao thức) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| EB8_S3 | 2 | EAR C1 | 1,0000 | 0,9743 | 0,9743 | 0,9403 | 0,8873 | 0,9130 | 3 |
| EB8_S3 | 2 | SVM R0 | 0,9412 | 0,9848 | 0,9269 | 0,7358 | 0,5493 | 0,6290 | 1 |
| EB8_S3 | 2 | Hybrid | 0,9929 | 0,9845 | 0,9775 | 0,9403 | 0,8873 | 0,9130 | 2 |
| EB8_S4 | 2 | EAR C1 | 1,0000 | 0,9514 | 0,9514 | 0,9545 | 0,9130 | 0,9333 | 3 |
| EB8_S4 | 2 | SVM R0 | 0,8332 | 0,9155 | 0,7628 | 0,2535 | 0,1565 | 0,1935 | 3 |
| EB8_S4 | 2 | Hybrid | 0,9916 | 0,9739 | 0,9657 | 0,9459 | 0,9130 | 0,9292 | 1 |

**Nguồn · MEASURED · Eyeblink8 Locked Test · `424d45a`.** Cùng JSON → `eyeblink8_locked_test.methods[].per_subject[]`: `frame_metrics.*`, `blink_precision`, `blink_recall_all`, `blink_f1_all`, `false_l1_alerts`. Đối chiếu CSV: 0 sai khác. EB8 không có đợt nhắm ≥ 1,2 s, nên recall nhắm kéo dài là **NOT_COVERED**. `per_subject` không lưu cờ kính. `per_video` ghi `glasses=false` cho cả 4 video.

---

## 5. Ảnh mắt mẫu (chỉ chuẩn bị, chưa đưa vào báo cáo)

### 5.1. Điều khoản sử dụng MRL Eye Dataset

- **Trang chính thức** https://mrl.cs.vsb.cz/eyedataset.html (đọc ngày 17/12/2026): **không có** điều khoản license, điều khoản sử dụng, phân phối lại hay in ảnh mẫu. Câu liên quan duy nhất, nguyên văn: *"The dataset is publically available and can be downloaded from here"*. Trang trỏ tới bài báo bằng câu *"For more details of the dataset, please refer to the paper "Pupil localization using geodesic distance""*, kèm BibTeX. Đầu mối liên hệ, nguyên văn: *"Please contact Radovan Fusek for questions about the dataset."*
- **Trích dẫn** (BibTeX chính thức `fusek_isvc2018.bib`): Fusek, R. *Pupil localization using geodesic distance*. Lecture Notes in Computer Science, vol. 11241, 2018, pp. 433–444. doi:10.1007/978-3-030-03801-4_38.
- **Bản sao Kaggle** (nguồn tải của dự án): công cụ đọc web không hiển thị được trường license, nên **NOT_VERIFIED**.
- **Gói tải về** `data/raw/mrl_eye_kaggle_mirror.zip`: 84.898 tệp, **toàn bộ là PNG**, không có tệp LICENSE/README.
- [acquisition_metadata.json](../artifacts/dataset/acquisition_metadata.json) → `license_terms_note` cũng ghi không có license SPDX và không phân phối lại ảnh gốc.

**Kết luận.** Không có điều khoản nguyên văn nào cho phép hoặc cấm in ảnh mẫu trong báo cáo học thuật. Trước khi in, nên hỏi tác giả (Radovan Fusek) hoặc giảng viên. Đây là câu hỏi cần Owner hoặc Project Lead quyết định.

### 5.2. Ảnh đã chọn · [samples.csv](samples.csv) · [eye_samples_grid.png](eye_samples_grid.png)

**Cách chọn (DERIVED, tất định).** Seed NumPy 42, lấy ngẫu nhiên trong từng nhóm, mỗi người tối đa một ảnh mỗi nhóm khi có thể. **Không chọn tay theo độ đẹp.** Ảnh thường lấy từ **Train**. Ảnh lỗi lấy từ **Validation**, vì lỗi trên Train là dữ liệu mô hình đã học nên kém đại diện. **Không dùng ảnh Test.** `m` tính bằng mô hình đóng băng (phép tính mới).

| Loại | Tệp gốc | Người | Nhãn | Kính | Dự đoán | m |
|---|---|---|---|---|---|---:|
| Train OPEN, không kính | s0037_07414_1_0_1_0_0_01.png | s0037 | OPEN | 0 | OPEN | −2,1199 |
| Train OPEN, không kính | s0032_03506_0_0_1_0_0_02.png | s0032 | OPEN | 0 | OPEN | −2,3850 |
| Train OPEN, có kính | s0036_05001_1_1_1_2_0_01.png | s0036 | OPEN | 1 | OPEN | −0,8219 |
| Train OPEN, có kính | s0037_09393_1_1_1_0_0_01.png | s0037 | OPEN | 1 | OPEN | −2,0246 |
| Train CLOSED, không kính | s0016_01081_1_0_0_0_1_01.png | s0016 | CLOSED | 0 | CLOSED | +1,0931 |
| Train CLOSED, không kính | s0011_00310_0_0_0_0_0_01.png | s0011 | CLOSED | 0 | CLOSED | +1,2241 |
| Train CLOSED, có kính | s0037_03419_1_1_0_0_0_01.png | s0037 | CLOSED | 1 | CLOSED | +1,8485 |
| Train CLOSED, có kính | s0001_01427_0_1_0_2_0_01.png | s0001 | CLOSED | 1 | CLOSED | +2,3847 |
| Val FN, có kính | s0006_00308_0_1_0_1_0_01.png | s0006 | CLOSED | 1 | OPEN | −0,2345 |
| Val FN, có kính | s0008_00793_0_1_0_0_0_01.png | s0008 | CLOSED | 1 | OPEN | −0,0123 |
| Val FP | s0015_00999_0_0_1_0_1_01.png | s0015 | OPEN | 0 | CLOSED | +0,5395 |
| Val FP | s0028_00687_0_1_1_0_0_01.png | s0028 | OPEN | 1 | CLOSED | +0,0817 |

**Nguồn.** Nhãn, kính, phản xạ, ánh sáng và cảm biến lấy từ `data/manifests/{train,val}.csv`. m và dự đoán là DERIVED (mô hình `db0c26d8…`). Trên Validation có 695 FN (526 trong đó có kính) và 436 FP. Hai số này khớp Recall CLOSED 0,892248 và Precision 0,929575 đã lưu.

**Cảnh báo.**
- 8 ảnh Train được dự đoán đúng là do ngẫu nhiên, **không** đại diện cho độ chính xác. Trên Train mô hình đã thấy dữ liệu.
- Ảnh s0015_00999 (FP) trông như mắt híp hoặc đang khép. Có thể nhãn gốc mơ hồ. Đây chỉ là quan sát bằng mắt, **NOT_VERIFIED**.
- Ảnh lưới là phái sinh từ MRL. **Không commit, không in** cho đến khi làm rõ mục 5.1.

---

## 6. Trạng thái lỗi nhánh hướng đầu cũ

**Kết luận: lỗi VẪN CÒN ở HEAD `34eed0a`.** Mã giống `3567f7e`.

| Vị trí | Hành vi |
|---|---|
| [src/temporal_detector.py:419-443](../src/temporal_detector.py#L419-L443) | "Branch 3" cũ vẫn chạy khi `enable_head_pose_warning=True`. Nhánh dùng góc tương đối so với `neutral_*` của analyzer, không làm mượt EMA, không hysteresis. Lệch khi `abs(rel_yaw) > 30` hoặc `abs(rel_pitch) > 20`, tích lũy `dt`, giảm `2·dt`, đủ 2,0 s thì `head_state = DISTRACTION_WARNING`. |
| [src/temporal_detector.py:445-454](../src/temporal_detector.py#L445-L454) | `head_alert_level = 1`, rồi `alert_level = max(eye_alert_level, head_alert_level)`. Khi cấp mắt bằng 0, `event = "distraction_warning"`. |
| [src/monitoring_engine.py:525-529](../src/monitoring_engine.py#L525-L529) | Engine ghi đè `head_state`, góc và `head_deviation_sec` bằng P2, nhưng **không** ghi đè `alert_level` hay `event`. |
| [src/monitoring_engine.py:531-534](../src/monitoring_engine.py#L531-L534) | `AlertArbitrator.arbitrate(eye_alert_level=snapshot.alert_level, …)` truyền **cấp gộp** vào chỗ của cấp mắt. |
| [src/head_pose.py:785-795](../src/head_pose.py#L785-L795) | Mọi `eye_alert_level ≥ 1` đều thành `active_source="EYE"`, `audio_level=1`. |

**Hệ quả khi bật R05.**
- Nhánh cũ có thể kích hoạt trước P2. Nhánh cũ không có EMA hay hysteresis, và ngưỡng vào yaw 30° của nó trùng với ngưỡng của P2. Lúc đó trọng tài trả `EYE 1`.
- Giao diện hiện **"CẤP 1 · Nhắm mắt kéo dài"** ([views_monitoring.py:54-61](../src/ui/views_monitoring.py#L54-L61), [217-218](../src/ui/views_monitoring.py#L217-L218), [482-484](../src/ui/views_monitoring.py#L482-L484)) và phát **mẫu âm L1 của mắt** thay vì mã âm 10 của đầu.
- `SessionLogger` ghi `alert_level=1` ([session_logger.py:232](../src/session_logger.py#L232), [261](../src/session_logger.py#L261)). Thống kê lịch sử đếm khung theo cột này ([worker.py:640](../src/ui/worker.py#L640)).
- Đây là cơ chế khớp với chín khung 1641–1649 của video 06 trong mục 11.4 tài liệu gốc. Lần này **không** chạy lại video 06 để quan sát lại.

**Phạm vi ảnh hưởng (DERIVED từ đọc mã, không chạy lại đánh giá).**

| Kết quả | Có R05? | Bị ảnh hưởng? |
|---|---|---|
| MRL Train/Val/Test (mục 4, 8 gốc) | Không liên quan (phân loại ảnh) | **Không** |
| Locked RGB EB8/NIT (mục 9 gốc) | `run_locked_rgb_evaluation.py` tạo `DriverTemporalAnalyzer` từ `configs/baseline_config.json`, với `enable_head_pose_warning: false`, không bật ở đâu | **Không**: với cờ tắt, `head_alert_level ≡ 0`, nên `alert_level ≡ eye_alert_level` |
| Dev Hybrid, C1, supplementary | Không bật R05 (grep `enable_head_pose_warning = True` chỉ thấy ở `run_handover_parity.py`, `run_ui_benchmark.py`, `main.py --enable-head-pose-exp`, UI) | **Không** |
| Đối chiếu CLI/desktop (`run_handover_parity`) | Bật R05 | Hai đường cùng lỗi nên vẫn "khớp". Kết quả khớp **không** chứng minh nhãn nguồn cảnh báo đúng. |
| Benchmark UI-02 (`run_ui_benchmark`) | Bật R05 | Chỉ đo thời gian. Có thể khác rất nhỏ do khác mẫu âm (âm tắt) và banner. Không ảnh hưởng số liệu báo cáo. |
| Tần suất P2 trên Dev (mục 10 gốc) | Đếm từ `HeadDistractionAnalyzer` P2 | Không dùng `alert_level` gộp, nên **không** bị ảnh hưởng *(đọc tên trường; chưa rà từng dòng, NOT_VERIFIED chi tiết)* |

**Đề xuất cách sửa (chưa áp dụng).** Theo nguyên tắc "một chủ thể cho mỗi quy tắc nghiệp vụ", P2 trong `HeadDistractionAnalyzer` là chủ thể duy nhất của cảnh báo đầu.
1. Thêm trường `eye_alert_level: int` vào `DriverStateSnapshot` và gán bằng giá trị cục bộ `eye_alert_level` trong `update`.
2. Trong `MonitoringEngine.process_frame`, gọi `AlertArbitrator.arbitrate(eye_alert_level=snapshot.eye_alert_level, head_alert_active=head_snap.distraction_active)`. Đặt `snapshot.alert_level` thành cấp mắt, hoặc thêm trường riêng cho cấp sau trọng tài, để CSV không trộn hai nguồn. Xóa `event="distraction_warning"` cũ hoặc thay bằng sự kiện từ P2.
3. Tắt nhánh cũ khi chạy trong engine, ví dụ thêm cờ `legacy_head_branch=False` cho analyzer dùng trong engine. Có thể xóa hẳn nếu không còn evaluator nào dùng nó.
4. Viết kiểm thử RED → GREEN: bật R05, mắt OPEN, góc lệch > 2 s ⇒ `active_source == "HEAD"`, `audio_level == 10`, `eye_alert_level == 0`. Thêm hồi quy video 06, khung 1641–1649.
5. Sau khi sửa: chạy lại unit test, đối chiếu CLI/desktop và kiểm tra Locked với R05 tắt để chứng minh đầu ra không đổi.

**Lưu ý quan trọng.** `temporal_detector.py` và `monitoring_engine.py` nằm trong danh sách tệp đóng băng: 13 SHA-256 trong `tests/test_dms_ui_01.py`, và `preflight_verification.checksums` của Locked RGB có `src/temporal_detector.py`. Sửa mã sẽ đổi định danh phiên bản dù số Locked không đổi. Vì vậy cần Project Lead duyệt trước, và nên làm **sau** khi nộp báo cáo.

---

## Những gì không làm được

| Hạng mục | Lý do / chỗ đã tìm |
|---|---|
| Điều khoản MRL nguyên văn về in ảnh mẫu | Không tồn tại trên trang chính thức. Gói zip không có tệp license. Không đọc được trường license trên trang Kaggle. Chi tiết ở mục 5.1. |
| Ảnh màn hình Tùy chọn mới | Thay bằng ảnh tổng kết video. Ảnh Cài đặt có sẵn từ UI-02 (`762c758`). |
| Ảnh UI có quyền in chắc chắn | Video NITYMED là CC BY-ND 4.0 và có người thứ hai trong khung. Cần Owner quyết định (mục 1). |
| Cờ kính theo người ở EB8 | `per_subject` không lưu. Chỉ có `per_video.glasses=false`. |
| Recall nhắm kéo dài EB8, F1 chớp NIT theo người | NOT_COVERED do bộ dữ liệu không có loại nhãn này (như tài liệu gốc). |
| Trễ phát hiện theo người, p90 Locked | JSON chỉ lưu median và p95 tổng. Không có dãy trễ gốc (`locked_rgb_evaluation.json → prolonged_metrics`). Không chạy lại Locked theo yêu cầu. |
| Quan sát lại khung 1641–1649 video 06 | Không chạy lại vì nhiệm vụ chỉ yêu cầu xác nhận trên mã. Mốc đã có trong mục 11.4 tài liệu gốc (`3567f7e`). |
| Sửa lỗi nhánh hướng đầu | Không làm theo yêu cầu, chỉ đề xuất (mục 6). |
