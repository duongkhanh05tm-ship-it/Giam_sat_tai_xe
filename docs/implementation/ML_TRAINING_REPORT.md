# BÁO CÁO HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH HOG + LINEAR SVM — DMS-ML-02

- **Dự án:** `Giam_Sat_Tai_Xe` (Nhóm 13 — Báo cáo kết thúc học phần Học máy)
- **Nhiệm vụ:** `DMS-ML-02` — HOG + Linear SVM Training & Reproducible Evaluation
- **Nhánh làm việc cục bộ:** `dms-ml-02` (tách từ commit chuẩn bị dữ liệu `8c13663`; baseline runtime tham chiếu `b0835ea`)
- **Ngày hoàn thành:** 2026-12-14
- **Phạm vi:** Tiền xử lý ảnh mắt dùng chung, Data Integrity Gate (kèm kiểm tra decoded-pixel), thực nghiệm phân giai đoạn (Stage A–D) hoàn toàn trên Train/Validation, Model Freeze Gate, đánh giá duy nhất một lần trên Locked Test, benchmark suy luận offline và kiểm thử tự động. **Chưa tích hợp SVM vào webcam runtime (`DMS-ML-03`).**

---

## 1. Xác minh Pre-flight & Data Integrity Gate

### 1.1. Môi trường phần cứng & phần mềm thực tế
- **OS / Python:** Windows 11 (`10.0.26300`), Python `3.12.8` (`.venv`), `pip check` → `No broken requirements found.`
- **CPU / RAM / Ổ đĩa:** AMD64 Family 25 Model 68 (`6` nhân vật lý / `12` luồng logic), `16.33 GB` RAM tổng (`~4.67 GB` khả dụng trước thực nghiệm), `97.93 GB` trống trên ổ `D:\`.
- **Thư viện chính:** `scikit-learn 1.10.0`, `scikit-image 0.26.0`, `opencv 5.1.0`, `numpy 2.5.5`, `joblib 1.6.0`, `psutil 7.2.2`. Không cài thêm hay hạ cấp thư viện.

### 1.2. Data Integrity Gate (`artifacts/ml/data_integrity_report.json`)
Chạy trực tiếp trên toàn bộ **`84,827`** ảnh hợp lệ của 3 tập (`Train=59,506`, `Val=12,654`, `Test=12,667`):

| Hạng mục kiểm định | Kết quả thực tế | Trạng thái |
|---|---|---|
| `mrl_manifest.csv` SHA-256 khớp `split_report.json` | `37dcdebdc05ec0d3bb2cc871c1a518a1362237572295c9020bad9c7f14cfe433` | **PASS** |
| Đường dẫn tương đối portable & tồn tại trên đĩa | `0` lỗi đường dẫn, `0` file thiếu, `0` ảnh hỏng | **PASS** |
| Xác minh byte SHA-256 trên đĩa vs manifest | `0` sai lệch trên `84,827` ảnh | **PASS** |
| Quy ước nhãn (`raw 1 → OPEN=0`, `raw 0 → CLOSED=1`) | `0` lỗi ánh xạ (`OPEN=42,916`, `CLOSED=41,911`) | **PASS** |
| Subject overlap (`Train∩Val / Train∩Test / Val∩Test`) | `0 / 0 / 0` (`24 / 8 / 5` subjects) | **PASS** |
| Byte-level SHA-256 overlap xuyên tập | `0 / 0 / 0` (`0` nhóm trùng byte còn sót) | **PASS** |
| **Decoded-pixel SHA-256** (`shape + dtype + pixel bytes`) | `0` nhóm trùng xuyên tập, `0` mâu thuẫn nhãn, `0` nhóm trùng khác byte | **PASS** |

> **Lưu ý khoa học về trùng lặp:** Kiểm tra SHA-256 cả ở mức byte PNG lẫn mức pixel sau giải mã (`shape|dtype|buffer`) bảo đảm không còn bản sao giống hệt pixel xuyên tập, nhưng **không chứng minh loại bỏ hết near-duplicates** (ví dụ các frame kế tiếp nhau trong cùng video chỉ lệch nhiễu cảm biến). Do tập đã tách nghiêm ngặt theo `subject_id`, mọi near-duplicate theo chuỗi video đều bị cô lập trong cùng một chủ thể.

### 1.3. Manifest & Split SHA-256 Fingerprints
- `data/manifests/mrl_manifest.csv`: `37dcdebdc05ec0d3bb2cc871c1a518a1362237572295c9020bad9c7f14cfe433` (`14,528,901` bytes)
- `data/manifests/mrl_splits.csv`: `62da8f25529a273b666751c7becc687d4e09db1fb19c706e6e1dedfa811558e3` (`15,000,533` bytes)
- `data/manifests/train.csv`: `e1cc2af46020b85661bf4c7f53280485f7d5d8ed43720426ba12b394dd8f1b89` (`10,542,863` bytes)
- `data/manifests/val.csv`: `f10a43fdc16f5e3dce33f567d73712c2bc879033d20f644e83e29a02394f2462` (`2,213,483` bytes)
- `data/manifests/test.csv`: `f6c7562119b7b853ea3ab9c622dc77b5dad0d08afa77023f7a146c23babfc0c0` (`2,229,802` bytes)

---

## 2. Thiết kế Tiền xử lý Dùng chung & Quản lý Tài nguyên

- **Shared Eye Preprocessing (`src/eye_preprocessing.py`):**
  - Pipeline duy nhất dùng chung giữa huấn luyện offline và suy luận webcam tương lai: `decode → validate shape/dtype/finiteness → explicit color_space ('GRAY'/'BGR'/'RGB', không suy đoán thứ tự kênh) → grayscale uint8 → resize (INTER_AREA khi thu nhỏ, INTER_LINEAR khi phóng to) → intensity normalization (float32)`.
  - Ảnh rỗng, hỏng, sai kênh màu hoặc chứa `NaN`/`Inf` sẽ ném `InvalidEyeImageError` — **tuyệt đối không trả về nhãn OPEN/CLOSED giả**.
  - Ảnh có cường độ đồng nhất (độ lệch chuẩn = 0 / dải = 0) được xử lý an toàn thành mảng `0.0` hữu hạn, không sinh `NaN`/`Inf`.
- **Feature Extraction & Bounded-Memory Cache (`src/ml/feature_extractor.py`):**
  - Trích xuất HOG theo từng batch `1,024` ảnh bằng `ThreadPoolExecutor(max_workers=4)`, ghi thẳng vào **NumPy `float32` `memmap`** (`artifacts/ml/cache/<key>/features.dat`, đã gitignore) với khóa cache phụ thuộc `(split_name, manifest_sha256, config_fingerprint, row_count)`.
  - Hỗ trợ **resume an toàn theo batch** nếu bị gián đoạn và tự động vô hiệu hóa cache khi đổi cấu hình hoặc manifest.
  - **Minh bạch về dtype & bộ nhớ sklearn:** Mặc dù cache đĩa là `float32` để tiết kiệm dung lượng và giảm áp lực RAM khi trích xuất, `sklearn.svm.LinearSVC` (`liblinear`) vẫn chuyển đổi ma trận thiết kế sang `float64` liên tục trong quá trình `fit()`. Quá trình chạy toàn bộ 17 cấu hình trên full Train (`59,506` ảnh) ghi nhận **Peak RSS thực tế = `655.42 MB`** (nằm gọn trong `4.67 GB` RAM trống), tổng thời gian cả pipeline huấn luyện `859.67 giây` (`~14 phút 20 giây`).

---

## 3. Thực nghiệm Phân giai đoạn trên Train & Validation (`artifacts/ml/candidate_results.csv`)

Toàn bộ **17 cấu hình** được huấn luyện trên **đầy đủ `59,506` ảnh Train (24 subjects)** và đánh giá trên **đầy đủ `12,654` ảnh Validation (8 subjects)**, dùng `LinearSVC(loss='squared_hinge', penalty='l2', dual='auto', tol=1e-4, max_iter=5000, class_weight=None, random_state=42)`. *(Lưu ý tách biệt dữ liệu: tập Test chỉ được đọc ở bước Data Integrity Gate trước huấn luyện để xác minh toàn vẹn manifest/decoded-pixel, và **tuyệt đối không được dùng** để trích xuất chọn lọc, fit mô hình, chọn siêu tham số hay chọn ngưỡng quyết định.)*

| Stage | Candidate ID | Size / Norm / HOG | Dim | Scaler | `C` | Conv (iter) | Val Macro F1 | Val BalAcc | CLOSED Rec | CLOSED Prec | Fit (s) | 1-eye (ms) |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | `A0_base_48_ppc8_o9_raw01` | 48×48 / `raw_0_1` / o=9 ppc=8 | 900 | No | 1.0 | Yes (12) | 0.9088 | 0.9091 | 0.8936 | 0.9249 | 14.93 | 1.842 |
| B | `B1_size32_ppc8_o9_raw01` | 32×32 / `raw_0_1` / o=9 ppc=8 | 324 | No | 1.0 | Yes (9) | 0.8239 | 0.8239 | 0.8285 | 0.8266 | 6.11 | 0.795 |
| B | `B2_size64_ppc8_o9_raw01` | 64×64 / `raw_0_1` / o=9 ppc=8 | 1764 | No | 1.0 | Yes (14) | 0.8935 | 0.8943 | 0.8550 | 0.9305 | 28.55 | 1.688 |
| B | `B3_size48_ppc6_o9_raw01` | 48×48 / `raw_0_1` / o=9 ppc=6 | 1764 | No | 1.0 | Yes (14) | 0.8869 | 0.8879 | 0.8420 | 0.9296 | 22.39 | 1.434 |
| B | `B4_size48_ppc8_o8_raw01` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | No | 1.0 | Yes (12) | 0.9091 | 0.9095 | 0.8915 | 0.9274 | 12.52 | 1.126 |
| B | `B5_size48_ppc8_o9_minmax` | 48×48 / `minmax` / o=9 ppc=8 | 900 | No | 1.0 | Yes (12) | 0.9088 | 0.9091 | 0.8936 | 0.9249 | 14.27 | 1.142 |
| B | `B6_size48_ppc8_o9_clahe` | 48×48 / `clahe` / o=9 ppc=8 | 900 | No | 1.0 | Yes (12) | 0.8832 | 0.8841 | 0.8416 | 0.9227 | 13.90 | 1.394 |
| B | `B7_size48_ppc8_o9_sqrt` | 48×48 / `raw_0_1` + `sqrt` / o=9 | 900 | No | 1.0 | Yes (12) | 0.9037 | 0.9042 | 0.8780 | 0.9291 | 14.43 | 1.143 |
| C | `C1_B4_..._C0p01` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | No | 0.01 | Yes (7) | 0.8923 | 0.8929 | 0.8606 | 0.9229 | 6.42 | 1.061 |
| C | `C1_B4_..._C0p1` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | No | 0.1 | Yes (8) | 0.9090 | 0.9095 | 0.8862 | 0.9320 | 7.42 | 1.084 |
| C | `C1_B4_..._C10p0` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | No | 10.0 | Yes (14) | 0.9082 | 0.9085 | 0.8919 | 0.9252 | 18.15 | 1.107 |
| **C** | **`C1s_B4_size48_ppc8_o8_raw01_scaler_C0p01`** | **48×48 / `raw_0_1` / o=8 ppc=8** | **800** | **Yes** | **0.01** | **Yes (11)** | **0.9106** | **0.9110** | **0.8922** | **0.9296** | **12.68** | **1.473** |
| C | `C1s_B4_..._scaler_C0p1` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | Yes | 0.1 | Yes (12) | 0.9087 | 0.9090 | 0.8926 | 0.9257 | 13.37 | 1.349 |
| C | `C1s_B4_..._scaler_C1p0` | 48×48 / `raw_0_1` / o=8 ppc=8 | 800 | Yes | 1.0 | Yes (12) | 0.9080 | 0.9083 | 0.8918 | 0.9251 | 14.73 | 1.818 |
| C | `C2_B5_..._C0p01` | 48×48 / `minmax` / o=9 ppc=8 | 900 | No | 0.01 | Yes (6) | 0.8944 | 0.8949 | 0.8727 | 0.9162 | 6.26 | 1.148 |
| C | `C2_B5_..._C0p1` | 48×48 / `minmax` / o=9 ppc=8 | 900 | No | 0.1 | Yes (9) | 0.9052 | 0.9055 | 0.8891 | 0.9220 | 9.52 | 1.125 |
| C | `C2_B5_..._C10p0` | 48×48 / `minmax` / o=9 ppc=8 | 900 | No | 10.0 | Yes (14) | 0.9087 | 0.9090 | 0.8936 | 0.9248 | 20.81 | 1.263 |

### Nhận xét chọn mô hình & Model Freeze Gate (`artifacts/ml/model_freeze.json`)
- **Phân tích các yếu tố (và các giả thuyết kỹ thuật cần kiểm chứng thêm):**
  - Kích thước `32×32` (`0.8239`) giảm mạnh hiệu năng so với `48×48` (`0.9088`), gợi ý mất chi tiết biên vùng mí mắt/đồng tử. Ngược lại, `64×64` (`0.8935`) và `ppc=6×6` (`0.8869`, `1,764` chiều) đều thấp hơn `48×48, ppc=8×8` trên Validation — **giả thuyết** là không gian đặc trưng chiều cao hơn (`1,764` vs `800–900`) làm mô hình tuyến tính dễ khớp quá mức với đặc trưng riêng của từng chủ thể trong tập Train hơn khi tổng quát hóa sang chủ thể mới.
  - `CLAHE` làm giảm Val Macro F1 còn `0.8832` so với `raw_0_1` (`0.9088`) — **giả thuyết** là cân bằng biểu đồ cục bộ đã khuếch đại nhiễu nền/texture phụ trên ảnh hồng ngoại vốn đã có độ tương phản đồng tử rõ.
  - `per_image_minmax` cho kết quả gần như đồng nhất với `raw_0_1` (`0.9088`), phù hợp với tính chất chuẩn hóa khối `L2-Hys` của HOG (bất biến theo hệ số tỷ lệ cường độ dương).
  - Cấu hình `48×48, ppc=8×8, orientations=8` (`800` chiều) kết hợp `StandardScaler` (chỉ fit trên Train trong `Pipeline`) và `LinearSVC(C=0.01)` đạt **Validation Macro F1 cao nhất = `0.910621`**, hội tụ sạch sau `11` vòng lặp (`0` cảnh báo).
- **Xác minh chiều dấu `decision_function` & Ngưỡng quyết định:**
  - `classes_ = [0, 1]` (`0=OPEN`, `1=CLOSED`), giá trị trung bình margin trên Validation là âm cho `OPEN` và dương cho `CLOSED` (chiều dương → `CLOSED`, không phải xác suất hiệu chuẩn).
  - Quét ngưỡng trên Validation cho thấy ngưỡng tốt nhất (`-0.1`) chỉ tăng Macro F1 thêm `+0.000612` (< ngưỡng tối thiểu `0.003`), nên giữ nguyên ngưỡng biên quyết định mặc định **`0.0`**.
- **Model Freeze Gate:** Đóng băng duy nhất mô hình fit trên Train (`59,506` ảnh, **không** refit lên Train+Val), lưu tại `models/eye_state_svm.joblib` (`25,704` bytes, SHA-256 `db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5`) và `models/eye_state_svm.metadata.json`.

---

## 4. Kết quả Đánh giá Độc lập trên Locked Test (`artifacts/ml/test_metrics.json`)

Đánh giá **duy nhất một lần** trên mô hình đã khóa với tập Test (`12,667` ảnh, `5` chủ thể chưa từng thấy: `s0012, s0017, s0022, s0026, s0027`), không quay lại tinh chỉnh sau khi xem Test.

### 4.1. Chỉ số tổng hợp & Confusion Matrix (`artifacts/ml/confusion_matrix.json`)

| Chỉ số (Locked Test, `n = 12,667`, `5` subjects) | Giá trị |
|---|---:|
| Accuracy | `0.850320` (`85.03%`) |
| Balanced Accuracy | `0.851332` (`85.13%`) |
| **Macro F1** | **`0.850032`** |
| Weighted F1 | `0.849918` |
| OPEN (0) — Precision / Recall / F1 (`n = 6,224`) | `0.8092` / `0.9099` / `0.8566` |
| **CLOSED (1) — Precision / Recall / F1 (`n = 6,443`)** | **`0.9010` / `0.7928` / `0.8435`** |
| CLOSED False-Positive Rate (`OPEN → CLOSED`) | `0.090135` (`9.01%`) |
| CLOSED False-Negative Rate (`CLOSED → OPEN`) | `0.207202` (`20.72%`) |
| ROC-AUC (dùng `decision_function`) | `0.933435` |
| PR-AUC / Average Precision (`CLOSED=1`) | `0.933061` |

**Confusion Matrix (`rows = Actual`, `cols = Predicted`, thứ tự `[OPEN, CLOSED]`):**

| Actual \ Predicted | Predicted OPEN (`0`) | Predicted CLOSED (`1`) | Support |
|---|---:|---:|---:|
| **Actual OPEN (`0`)** | `5,663` (TN) | `561` (FP) | `6,224` |
| **Actual CLOSED (`1`)** | `1,335` (FN) | `5,108` (TP) | `6,443` |

### 4.2. Hiệu năng theo từng Chủ thể (Per-Subject — 5 chủ thể độc lập)

| Subject ID | Support (`OPEN / CLOSED`) | Accuracy | Balanced Acc | Macro F1 | CLOSED Recall | CLOSED Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s0012` | `8,726` (`4,229 / 4,497`) | `0.8320` | `0.8351` | `0.8311` | `0.7352` | `0.9232` | `0.9366` |
| `s0017` | `1,648` (`329 / 1,319`) | `0.9873` | `0.9875` | `0.9804` | `0.9871` | `0.9969` | `0.9995` |
| `s0022` | `382` (`256 / 126`) | `0.6911` | `0.6869` | `0.6712` | `0.6746` | `0.5247` | `0.7538` |
| `s0026` | `1,246` (`837 / 409`) | `0.8427` | `0.8548` | `0.8314` | `0.8900` | `0.7068` | `0.9277` |
| `s0027` | `665` (`573 / 92`) | `0.8571` | `0.7301` | `0.7170` | `0.5543` | `0.4857` | `0.8239` |

- **Tổng hợp mức chủ thể (`N = 5`):** Subject-mean Macro F1 = `0.8062` (`std = 0.1202`, `min = 0.6712`, `median = 0.8311`, `max = 0.9804`).
- **Khoảng tin cậy Cluster Bootstrap theo chủ thể (95%, `2,000` mẫu):** `[0.7124, 0.8978]` — khoảng tin cậy rộng do chỉ có `5` chủ thể độc lập trong tập Test; `12,667` ảnh không tương đương `12,667` tài xế độc lập.

### 4.3. Phân tích Subgroup & Nguyên nhân sụt giảm giữa Val (`0.9106`) và Test (`0.8500`)

| Nhóm con (`Subgroup`) | Giá trị | Support (`OPEN / CLOSED`) | Accuracy | Macro F1 | CLOSED Recall | CLOSED Precision | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **Kính (`glasses`)** | `0` (Không kính) | `9,229` (`5,780 / 3,449`) | **`0.9186`** | **`0.9145`** | **`0.9336`** | `0.8605` | `0.9745` |
| **Kính (`glasses`)** | `1` (Có kính) | `3,438` (`444 / 2,994`) | `0.6670` | `0.5908` | **`0.6306`** | `0.9798` | `0.8676` |
| **Phản xạ (`reflection`)** | `0` (Không) | `8,848` (`4,115 / 4,733`) | **`0.9070`** | **`0.9067`** | **`0.8969`** | `0.9269` | `0.9662` |
| **Phản xạ (`reflection`)** | `1` (Nhỏ) | `1,330` (`1,156 / 174`) | `0.8098` | `0.6747` | `0.6322` | `0.3679` | `0.8343` |
| **Phản xạ (`reflection`)** | `2` (Lớn) | `2,489` (`953 / 1,536`) | `0.6706` | `0.6691` | **`0.4902`** | `0.9532` | `0.8808` |
| **Ánh sáng (`illumination`)** | `0` (Kém) | `6,882` (`3,060 / 3,822`) | `0.8268` | `0.8265` | `0.7800` | `0.8947` | `0.9193` |
| **Ánh sáng (`illumination`)** | `1` (Tốt) | `5,785` (`3,164 / 2,621`) | `0.8783` | `0.8758` | `0.8115` | `0.9101` | `0.9484` |
| **Cảm biến (`sensor_id`)** | `01` (RealSense) | `9,927` (`3,574 / 6,353`) | `0.8313` | `0.8254` | `0.7929` | `0.9335` | `0.9209` |
| **Cảm biến (`sensor_id`)** | `02` (IDS) | `1,097` (`1,080 / 17`) | `0.8195` | `0.4998` | `0.6471` | `0.0542` | `0.8644` |
| **Cảm biến (`sensor_id`)** | `03` (Aptina) | `1,643` (`1,570 / 73`) | **`0.9860`** | **`0.9159`** | `0.8219` | `0.8571` | `0.9937` |

- **Phát hiện khoa học cốt lõi (tương quan theo nhóm con, chưa khẳng định quan hệ nhân quả tuyệt đối):** Trên tập ảnh không đeo kính (`n = 9,229`), mô hình đạt **`91.86%` Accuracy** và **`93.36%` CLOSED Recall** (`ROC-AUC = 0.9745`), rất sát kết quả Validation. Ngược lại, sự xuất hiện của **kính (`glasses=1`) và phản xạ mạnh (`reflection=2`)** (tập trung nhiều ở chủ thể `s0012` vốn chiếm `68.9%` tập Test) **có liên hệ rõ rệt với sự suy giảm hiệu năng**: `CLOSED Recall` giảm còn `63.06%` ở nhóm có kính (`1,106 / 1,335` tổng số FN của tập Test nằm trong nhóm này) và `49.02%` ở nhóm phản xạ lớn. Một **giả thuyết kỹ thuật** là đốm lóa trên mắt kính tạo gradient biên mạnh làm HOG+LinearSVC dễ dự đoán nhầm sang `OPEN`, tuy nhiên yếu tố kính/phản xạ có thể đồng biến với đặc điểm riêng của từng chủ thể (`s0012`) nên cần thử nghiệm đối chứng trên cùng chủ thể (có kính vs bỏ kính) ở giai đoạn RGB mới có thể kết luận nhân quả.
- **Hệ quả thiết kế cho `DMS-ML-03`:** Quan sát thực nghiệm này là bằng chứng quan trọng cảnh báo chống lại việc dùng luật **AND cứng** (`EAR < thr AND SVM == CLOSED`), vì nếu SVM có tỷ lệ FN cao ở các trường hợp khó (như đeo kính/phản xạ), luật AND có nguy cơ bỏ sót các sự kiện nhắm mắt kéo dài.

---

## 5. Benchmark Độ trễ Suy luận Offline (`artifacts/ml/benchmark.json`)

Đo trên `500` ảnh cắt mắt thật từ Locked Test đã nạp sẵn vào RAM (sau `50` lần warm-up), trên CPU AMD 6 nhân vật lý / 12 luồng, Python `3.12.8`:

| Công đoạn suy luận (Offline eye-patch ONLY) | Mean (ms) | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| Preprocessing (`48×48` grayscale + `raw_0_1`) | `0.0617` | `0.0538` | `0.0984` |
| HOG extraction (`o=8, ppc=8×8, cpb=2×2`) | `0.6463` | `0.5629` | `1.0206` |
| LinearSVC (`StandardScaler + decision_function`) | `0.4487` | `0.4035` | `0.6689` |
| **End-to-End 1 mắt (single-eye, `n = 500`)** | **`1.1567`** | **`1.0539`** | **`1.7106`** |
| **End-to-End 2 mắt tuần tự (two-eye, `n = 250` cặp)** | **`2.4471`** | **`2.3153`** | **`3.2698`** |

> **Giới hạn diễn giải benchmark:** Đây là độ trễ phân loại ảnh mắt offline thuần túy, **chưa bao gồm** thời gian đọc webcam, suy luận MediaPipe `FaceLandmarker`, cắt Eye ROI, vẽ HUD và lập lịch âm thanh; **không** được quy đổi trực tiếp thành FPS của toàn bộ ứng dụng webcam.

---

## 6. Biểu đồ Đánh giá (`artifacts/ml/charts/`)

1. `01_validation_candidate_comparison.png` — So sánh Validation Macro F1 và CLOSED Recall của 17 cấu hình.
2. `02_validation_prf_comparison.png` — So sánh CLOSED Precision / Recall / Macro F1 của Top-6 cấu hình trên Validation.
3. `03_training_and_latency_comparison.png` — So sánh thời gian huấn luyện và độ trễ suy luận 1 mắt giữa các ứng viên.
4. `04_test_confusion_matrix.png` — Ma trận nhầm lẫn trên Locked Test (`rows=Actual, cols=Predicted`).
5. `05_test_roc_pr_curves.png` — Đường cong ROC (`AUC=0.9334`) và Precision-Recall (`AP=0.9331`) trên Locked Test.
6. `06_test_per_subject_performance.png` — Hiệu năng theo từng chủ thể trong 5 chủ thể Test kèm support.
7. `07_test_subgroup_performance.png` — Hiệu năng theo Cảm biến, Kính và Ánh sáng trên Locked Test.

---

## 7. Hướng dẫn Tái tạo Mô hình sau khi Clone Repository

Vì tệp binary `models/eye_state_svm.joblib`, raw dataset và feature cache được `.gitignore` để giữ kho Git sạch, người dùng có thể tái tạo toàn bộ quy trình bằng các lệnh sau (không cần sửa đường dẫn cứng):

```powershell
# 1. Chuẩn bị & kiểm định dữ liệu MRL (nếu chưa có trong data/raw/mrl_eye/)
.\.venv\Scripts\python.exe -m src.ml_data.acquisition
.\.venv\Scripts\python.exe -m src.ml_data.validate_mrl
.\.venv\Scripts\python.exe -m src.ml_data.split_mrl --seed 42

# 2. Chạy Data Integrity Gate (bao gồm kiểm tra decoded-pixel)
.\.venv\Scripts\python.exe -m src.ml.data_integrity

# 3. Huấn luyện phân giai đoạn (Train/Val) & Model Freeze Gate
.\.venv\Scripts\python.exe -m src.ml.train_svm --config configs/ml_training_config.json

# 4. Đánh giá duy nhất trên Locked Test, benchmark offline và vẽ biểu đồ
.\.venv\Scripts\python.exe -m src.ml.evaluate_svm --config configs/ml_training_config.json
```

---

## 8. Giới hạn Khoa học & Rủi ro còn tồn tại

1. **Domain shift IR → RGB:** MRL Eye Dataset chủ yếu là ảnh hồng ngoại đơn sắc, còn webcam thực tế của Owner là RGB. Độ chính xác `85.03%` trên MRL Test **không chứng minh** độ chính xác tương đương trên webcam RGB.
2. **Kính & phản xạ mạnh:** `CLOSED Recall` giảm xuống `63.06%` khi có kính và `49.02%` khi phản xạ lớn — rủi ro bỏ sót nhắm mắt ở tài xế đeo kính cần được kiểm định kỹ trên RGB.
3. **Phạm vi thuật ngữ (R02):** Mô hình chỉ phân loại trạng thái ảnh mắt (`OPEN` / `CLOSED`) ở mức frame, **không** trực tiếp kết luận tài xế đang ngủ hay buồn ngủ nhận thức. Các tình huống híp mắt, nheo mắt và ngáp cần dữ liệu RGB đánh giá riêng.
4. **Giới hạn phân bố dữ liệu:** Validation thiếu `gender_code=1` và Sensor `03`; Test chỉ có `5` chủ thể độc lập (`s0012` chiếm `68.9%`, Sensor `02` chỉ có `17` mẫu CLOSED); dữ liệu được tải từ public Kaggle mirror có provenance nhưng chưa kiểm chứng byte-for-byte với archive chính thức `mrl.cs.vsb.cz`.
5. **Chưa chứng minh Hybrid tốt hơn EAR:** Mô hình SVM chưa được tích hợp vào webcam runtime và chưa có thực nghiệm so sánh định lượng giữa phương án A (EAR), B (SVM) và C (Hybrid). Hệ thống chỉ phục vụ bài báo cáo học phần, **không** đủ điều kiện triển khai an toàn trên phương tiện giao thông thực tế.
