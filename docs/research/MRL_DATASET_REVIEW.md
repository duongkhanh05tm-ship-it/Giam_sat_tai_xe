# NGHIÊN CỨU, KIỂM ĐỊNH & CHIA TẬP MRL EYE DATASET — DMS-ML-01

- **Dự án:** `Giam_Sat_Tai_Xe` (Nhóm 13 — Báo cáo kết thúc học phần Học máy)
- **Nhiệm vụ:** `DMS-ML-01` — Dataset Acquisition, Validation & Reproducible Split
- **Baseline tiền nhiệm:** `b0835ea` (`DMS_BASE_03_CONDITIONAL_ACCEPTED`)
- **Ngày hoàn thành:** 2026-12-14
- **Phạm vi:** Chỉ chuẩn bị, kiểm định, EDA, chia tập độc lập chủ thể và thiết kế tiền xử lý cho giai đoạn `DMS-ML-02`. **Chưa huấn luyện Linear SVM.**

---

## 1. Nguồn chính thức, Điều khoản sử dụng & Trích dẫn học thuật

### 1.1. Thông tin xác minh từ trang chính thức VSB-TUO

- **Tên dataset:** MRL Eye Dataset (`mrlEyes_2018_01`)
- **Tổ chức phát hành:** Media Research Lab (MRL), Department of Computer Science, Faculty of Electrical Engineering and Computer Science, VSB – Technical University of Ostrava (liên hệ: Radovan Fusek).
- **Trang thông tin chính thức:** `https://mrl.cs.vsb.cz/eyedataset.html` *(lưu ý: đường dẫn `http://mrl.cs.vsb.cz/eyedataset` không có `.html` hiện chuyển hướng về trang chủ MRL; trang mô tả đầy đủ nằm tại `eyedataset.html`)*.
- **Liên kết tải chính thức:** `https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip` (`341,866,898` bytes ≈ `326.03 MB`, `Last-Modified: Mon, 05 Feb 2018 09:42:35 GMT`).
- **Quy mô công bố chính thức:** `84,898` ảnh mắt hồng ngoại đơn sắc (infrared), `37` chủ thể (`33 nam, 4 nữ` theo mô tả trang web), thu từ 3 cảm biến:
  - `01`: Intel RealSense RS 300 (`640 × 480`)
  - `02`: IDS Imaging (`1280 × 1024`)
  - `03`: Aptina (`752 × 480`)
- **Cách MRL cắt ảnh mắt gốc:** Trang chính thức nêu rõ các ảnh vùng mắt được trích xuất bằng bộ phát hiện mắt dựa trên **HOG + SVM** (khung vuông quanh vùng mắt).

### 1.2. Điều khoản sử dụng & Giới hạn phân phối lại

- Trang chính thức tuyên bố: *"The dataset is publically available and can be downloaded from here... For more details of the dataset, please refer to the paper 'Pupil localization using geodesic distance'"*.
- **Không có giấy phép mã nguồn mở SPDX (không phải MIT, không phải Apache-2.0, không phải CC-BY)** được tuyên bố tường minh trên trang chính thức `mrl.cs.vsb.cz`.
- **Chính sách tuân thủ của dự án:**
  1. Chỉ sử dụng cho mục đích nghiên cứu học thuật (bài báo cáo kết thúc học phần Nhóm 13).
  2. **Tuyệt đối không commit** ảnh gốc, archive nén hay ảnh mẫu cắt mắt vào kho Git (`.gitignore` đã chặn `data/raw/`, `data/processed/`, `data/local_rgb/`, `*.zip`).
  3. Trích dẫn học thuật đầy đủ bài báo gốc của Radovan Fusek:

```bibtex
@inproceedings{fusek2018pupil,
  title     = {Pupil localization using geodesic distance},
  author    = {Fusek, Radovan},
  booktitle = {International Symposium on Visual Computing (ISVC)},
  pages     = {433--444},
  year      = {2018},
  publisher = {Springer}
}
```

### 1.3. Provenance tải xuống thực tế (`artifacts/dataset/acquisition_metadata.json`)

- Máy chủ gốc `https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip` hoạt động (`HTTP 200`, `341,866,898` bytes) nhưng tốc độ đường truyền từ Việt Nam sang Séc đo được chỉ đạt `~23–124 KB/s` (ước tính ~45 phút với 12 luồng song song).
- Để đảm bảo tốc độ và vẫn bảo toàn 100% tệp ảnh gốc, hệ thống đã tải bản mirror công khai không yêu cầu đăng nhập trên Kaggle (`imadeddinedjerarda/mrl-eye-dataset`, API: `https://www.kaggle.com/api/v1/datasets/download/imadeddinedjerarda/mrl-eye-dataset`) qua Google Cloud Storage CDN bằng `src.ml_data.acquisition` (có kiểm tra chống path traversal Zip Slip trước khi giải nén):
  - **Thời điểm tải (UTC):** `2026-12-14T15:32:32Z`
  - **Kích thước archive (`data/raw/mrl_eye_kaggle_mirror.zip`):** `346,112,303` bytes (`330.08 MB`)
  - **SHA-256 tự tính cục bộ:** `e8f2b623fa3c9c392dde635503cd772772980b11df5fc6e516b27080a6e24ac6` *(checksum tự tính sau khi tải, không phải checksum nhà phát hành ký)*
  - **Giải nén (`data/raw/mrl_eye/`):** đúng **`84,898` tệp PNG** (`328,196,521` bytes ≈ `312.99 MB`), khớp 100% tổng số ảnh và đủ 37 chủ thể `s0001..s0037` theo mô tả chính thức VSB-TUO.

---

## 2. Hướng dẫn Acquisition & Chạy lại toàn bộ pipeline dữ liệu

```powershell
# 1. Tải từ nguồn chính thức VSB-TUO (hoặc truyền --url cho mirror công khai)
.\.venv\Scripts\python.exe -m src.ml_data.acquisition

# 2. Kiểm định toàn bộ ảnh (streaming SHA-256 + decode) và sinh manifest + báo cáo loại trừ
.\.venv\Scripts\python.exe -m src.ml_data.validate_mrl

# 3. Chia tập độc lập chủ thể (seed=42, ~70/15/15) + kiểm tra rò rỉ
.\.venv\Scripts\python.exe -m src.ml_data.split_mrl --seed 42

# 4. Sinh toàn bộ biểu đồ EDA
.\.venv\Scripts\python.exe -m src.ml_data.eda_mrl
```

---

## 3. Schema tên file & Xác minh ánh xạ nhãn (Label Mapping)

Quy tắc đặt tên file chính thức của MRL Eye Dataset:
`<subject_id>_<image_id>_<gender>_<glasses>_<eye_state>_<reflections>_<lighting>_<sensor_id>.png`

| Trường metadata | Giá trị gốc trong MRL | Quy ước chuẩn hóa của dự án (`mrl_manifest.csv`) |
|---|---|---|
| `subject_id` | `s0001` .. `s0037` | Chuỗi chữ thường `s0001` .. `s0037` |
| `gender_code` | `0` (man), `1` (woman) | Giữ nguyên mã gốc (`0`/`1`), **không** suy luận từ ảnh |
| `glasses` | `0` (no), `1` (yes) | Giữ nguyên mã gốc (`0`/`1`) |
| **`eye_state` -> `label`** | **`1` = open, `0` = closed** | **`OPEN` -> `label = 0`; `CLOSED` -> `label = 1`** |
| `reflection` | `0` (none), `1` (small), `2` (big) | Giữ nguyên mã gốc (`0`/`1`/`2`) |
| `illumination` | `0` (bad), `1` (good) | Giữ nguyên mã gốc (`0`/`1`) |
| `sensor_id` | `01` (RealSense), `02` (IDS), `03` (Aptina) | Giữ nguyên chuỗi 2 chữ số (`01`/`02`/`03`) |

### Đối chiếu xác minh nhãn (`folder` vs `filename`)

Kiểm tra chéo toàn bộ `84,898` ảnh trong `mrl_splits.csv` xác nhận **khớp 100% không sai lệch**:
- Thư mục `Close-Eyes`: `41,946` ảnh `CLOSED (label=1)`, `0` ảnh `OPEN`.
- Thư mục `Open-Eyes`: `42,952` ảnh `OPEN (label=0)`, `0` ảnh `CLOSED`.

---

## 4. Kết quả Kiểm định & Báo cáo Loại trừ (`artifacts/dataset/dataset_summary.json`, `exclusion_report.json`)

| Chỉ số kiểm định | Giá trị thực tế | Ghi chú |
|---|---|---|
| Tổng tệp đã quét (`total_files_scanned`) | `84,898` | `0` tệp non-image |
| Tổng ảnh đọc thành công | `84,898` (`100%`) | `0` ảnh hỏng (`UNREADABLE_IMAGE = 0`) |
| Ảnh sai tên file / metadata không hợp lệ | `0` | `INVALID_FILENAME = 0`, `INVALID_METADATA = 0` |
| Số kênh màu (`channels`) | `1` (100% grayscale) | Toàn bộ `84,827` ảnh hợp lệ là 1 kênh |
| Kích thước ảnh (`width × height`) | Vuông (`W == H`): min `52×52`, median `87×87`, mean `93.37×93.37`, max `299×299` | Phổ biến nhất: `84×84` (`2,068` ảnh), `86×86` (`1,957`) |
| Số chủ thể (`subject_id`) | **`37`** (`s0001..s0037`) | Khớp chính xác 37 chủ thể |
| **Ảnh hợp lệ giữ lại (`valid = true`)** | **`84,827`** (`99.92%`) | `OPEN (0): 42,916` (`50.59%`), `CLOSED (1): 41,911` (`49.41%`) |
| **Ảnh bị loại trừ (`valid = false`)** | **`71`** (`0.08%`) | Có mã lý do tường minh (xem bảng dưới) |

### Thống kê loại trừ & trùng lặp nội dung (SHA-256 Content Hash)

| Mã lý do (`exclusion_reason`) | Số nhóm hash | Số ảnh bị loại | Chính sách xử lý |
|---|---:|---:|---|
| `CONFLICTING_DUPLICATE_LABEL` | `33` | **`66`** | Cùng byte PNG hệt nhau nhưng vừa gán nhãn `OPEN` vừa gán nhãn `CLOSED` (tập trung chủ yếu ở `s0013` và `s0012`) -> **loại toàn bộ cả 2 bản** để tránh nhiễu nhãn mâu thuẫn. |
| `INTRA_SUBJECT_DUPLICATE` | `5` | **`5`** | Trùng byte hệt nhau trong cùng 1 subject và cùng nhãn (`s0029`, `s0021`) -> **giữ 1 bản đầu tiên theo thứ tự POSIX**, loại bản lặp thừa. |
| `CROSS_SUBJECT_DUPLICATE` | `0` | **`0`** | Không có ảnh trùng byte xuyên chủ thể. |

### Sai khác phát hiện giữa mô tả trang web và metadata thực tế

- Trang web chính thức ghi `33 men and 4 women`, nhưng kiểm tra trực tiếp trường `gender_code` trong tên file thực tế của 37 chủ thể cho thấy: **`32` chủ thể có `gender_code = 0`** (`63,110` ảnh) và **`5` chủ thể có `gender_code = 1`** (`s0016`, `s0017`, `s0031`, `s0036`, `s0037` — `21,717` ảnh). Nguyên nhân sai khác thuộc phía metadata gốc của nhà phát hành (chưa xác định); dự án giữ nguyên metadata gốc và **không** suy luận giới tính từ ảnh.

### Phân bố Metadata chính trên `84,827` ảnh hợp lệ

- **Kính (`glasses`):** Không kính `0`: `60,875` (`71.76%`) | Có kính `1`: `23,952` (`28.24%`).
- **Ánh sáng (`illumination`):** Kém `0`: `53,563` (`63.14%`) | Tốt `1`: `31,264` (`36.86%`).
- **Phản xạ (`reflection`):** Không `0`: `66,170` (`78.01%`) | Nhỏ `1`: `5,948` (`7.01%`) | Lớn `2`: `12,709` (`14.98%`).
- **Cảm biến (`sensor_id`):** `01` RealSense: `70,071` (`82.60%`) | `02` IDS: `11,992` (`14.14%`) | `03` Aptina: `2,764` (`3.26%`, chỉ xuất hiện ở đúng 2 chủ thể `s0012` và `s0014`).
- **Mất cân bằng giữa các chủ thể:** Rất lớn (`s0037`: `10,257` ảnh vs `s0022`: `382` ảnh); một số chủ thể gần như toàn bộ là `CLOSED` (`s0004`: `0 OPEN / 1,069 CLOSED`; `s0008`: `0 OPEN / 832 CLOSED`) hoặc gần như toàn bộ là `OPEN` (`s0032`: `6,019 OPEN / 143 CLOSED`). Đây là bằng chứng mạnh cho thấy việc **chia theo chủ thể và dùng Group-aware CV** là tối quan trọng.

---

## 5. Chia tập độc lập chủ thể (`artifacts/dataset/split_report.json`)

- **Thuật toán:** `deterministic_seeded_subject_balanced_search` (`random_seed = 42`, `num_trials = 4000`)
- **Manifest SHA-256 đầu vào:** `37dcdebdc05ec0d3bb2cc871c1a518a1362237572295c9020bad9c7f14cfe433`
- **Trạng thái tập Test:** **`LOCKED`** (`test_set_locked: true`) — nghiêm cấm dùng tập Test để chọn kích thước resize, tham số HOG, siêu tham số `C` hay ngưỡng quyết định.

| Tập dữ liệu | Số chủ thể | Danh sách `subject_id` | Số ảnh hợp lệ | Tỷ lệ ảnh | OPEN (`0`) | CLOSED (`1`) | Tỷ lệ CLOSED | Có kính (`1`) | Cảm biến có mặt |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Train** | `24` | `s0001, s0002, s0003, s0004, s0007, s0009, s0010, s0011, s0013, s0014, s0016, s0018, s0020, s0021, s0023, s0024, s0025, s0030, s0031, s0032, s0033, s0034, s0036, s0037` | `59,506` | **`70.15%`** | `30,488` | `29,018` | `48.76%` | `17,539` (`29.5%`) | `01, 02, 03` |
| **Validation** | `8` | `s0005, s0006, s0008, s0015, s0019, s0028, s0029, s0035` | `12,654` | **`14.92%`** | `6,204` | `6,450` | `50.97%` | `2,975` (`23.5%`) | `01, 02` *(xem ghi chú)* |
| **Test (LOCKED)** | `5` | `s0012, s0017, s0022, s0026, s0027` | `12,667` | **`14.93%`** | `6,224` | `6,443` | `50.86%` | `3,438` (`27.1%`) | `01, 02, 03` |
| **Tổng cộng** | **`37`** | Không trùng lặp | **`84,827`** | **`100.00%`** | **`42,916`** | **`41,911`** | **`49.41%`** | **`23,952`** | `01, 02, 03` |

- **Kiểm tra rò rỉ dữ liệu (Leakage Checks):**
  - `subject_overlap` (Train∩Val, Train∩Test, Val∩Test): **`0 / 0 / 0`** (`PASSED`).
  - `content_hash_overlap` (Train∩Val, Train∩Test, Val∩Test): **`0 / 0 / 0`** (`PASSED`).
- **Ghi chú kỹ thuật về Sensor `03` (Aptina):** Cảm biến `03` chỉ có mặt ở đúng **2 chủ thể** (`s0014` và `s0012`), do đó theo toán học không thể chia đồng thời cho cả 3 tập mà vẫn giữ độc lập chủ thể; phương án chọn `s0014` trong Train và `s0012` trong Test để mô hình vừa được học Sensor `03` vừa được kiểm định trên chủ thể chưa thấy.

---

## 6. Biểu đồ EDA (`artifacts/dataset/charts/`)

Toàn bộ 6 biểu đồ được sinh trực tiếp từ dữ liệu thật (`mrl_splits.csv` và các file JSON báo cáo) bằng `src.ml_data.eda_mrl`:
1. `artifacts/dataset/charts/01_open_closed_distribution.png` — Phân bố OPEN (0) / CLOSED (1).
2. `artifacts/dataset/charts/02_images_per_subject.png` — Số lượng ảnh theo 37 chủ thể phân màu Train/Val/Test.
3. `artifacts/dataset/charts/03_image_dimensions_distribution.png` — Phân bố chiều rộng và chiều cao ảnh mắt.
4. `artifacts/dataset/charts/04_metadata_distributions.png` — Phân bố Kính, Ánh sáng, Phản xạ, Cảm biến.
5. `artifacts/dataset/charts/05_split_distribution.png` — Cân bằng tỷ lệ ảnh và tỷ lệ OPEN/CLOSED giữa Train/Val/Test.
6. `artifacts/dataset/charts/06_validation_and_exclusions.png` — Thống kê ảnh hợp lệ và lý do loại trừ.

> **Ghi chú tuân thủ điều khoản:** Không xuất ảnh mắt mẫu vào kho Git vì trang chính thức `mrl.cs.vsb.cz` không tuyên bố giấy phép phân phối lại ảnh mở.

---

## 7. Đề xuất Pipeline Tiền xử lý cho HOG + Linear SVM (`DMS-ML-02`)

Chưa chốt cứng tham số tối ưu; các cấu hình dưới đây là **ứng viên thực nghiệm** sẽ được so sánh trên tập **Train/Validation** (hoặc `StratifiedGroupKFold` theo `subject_id` trên Train) ở `DMS-ML-02`:

1. **Decode & Grayscale:** Đọc ảnh 1 kênh xám (`uint8`); ở inference webcam RGB, chuyển `BGR -> Grayscale` (luminance `cv2.COLOR_BGR2GRAY`) ngay trên vùng cắt mắt.
2. **Resize về kích thước vuông đồng nhất:** Vì 100% ảnh MRL là hình vuông (min `52×52`, median `87×87`), đề xuất thử nghiệm 3 kích thước ứng viên: **`32×32`**, **`48×48`** và **`64×64`** (`cv2.INTER_AREA` khi thu nhỏ, `cv2.INTER_LINEAR` khi phóng to).
3. **Chuẩn hóa cường độ sáng (Intensity Normalization — per-image, không rò rỉ dữ liệu):**
   - Ứng viên N0: Không chuẩn hóa thêm (dựa vào `L2-Hys` block normalization của HOG).
   - Ứng viên N1: Chuẩn hóa cục bộ per-image `CLAHE(clipLimit=2.0, tileGridSize=(4, 4))` để giảm lệch tương phản IR->RGB và bóng tối hốc mắt.
   - Ứng viên N2: `transform_sqrt=True` (nén gamma) trong `skimage.feature.hog`.
4. **Đặc trưng HOG ứng viên (`skimage.feature.hog`):**
   - `orientations`: `9` (so sánh `8` hoặc `9`).
   - `pixels_per_cell`: `(8, 8)` (hoặc `(6, 6)` cho `48×48`).
   - `cells_per_block`: `(2, 2)`.
   - `block_norm`: `'L2-Hys'`, `channel_axis=None`.
5. **Quy tắc chống Data Leakage & Parity Train–Inference:**
   - Bất kỳ bước nào có tham số học từ dữ liệu (ví dụ `StandardScaler` trước `LinearSVC`) **bắt buộc fit chỉ trên Train** (bên trong `sklearn.pipeline.Pipeline`).
   - **Không áp dụng data augmentation lên Validation/Test** (nếu thử nghiệm augmentation như lật ngang, jitter độ sáng/blur nhẹ thì chỉ áp dụng trên Train).
   - Hàm tiền xử lý ảnh mắt (`preprocess_eye_roi(gray_or_bgr_patch, config)`) sẽ được đóng gói thành một hàm thuần dùng chung duy nhất cho cả offline training (`DMS-ML-02`) và MediaPipe Eye ROI inference sau này, đảm bảo khung cắt MediaPipe là **hình vuông quanh tâm mắt với tỷ lệ cạnh $\alpha \cdot w_{\text{eye}}$** ($\alpha \approx 1.5\text{–}1.8$, có căn chỉnh roll) khớp nhất có thể với khuôn cắt mắt vuông của MRL.

---

## 8. Đánh giá IR-to-RGB Domain Shift & Protocol thu thập RGB tại bàn

### 8.1. Phân tích rủi ro Domain Shift (MRL IR -> Webcam RGB)

| Khía cạnh | MRL Eye Dataset (Near-IR) | Webcam RGB thực tế | Rủi ro & Hệ quả |
|---|---|---|---|
| **Cường độ & Tương phản (Intensity/Contrast)** | Đèn hồng ngoại làm rõ ranh giới mống mắt/đồng tử ngay cả khi ánh sáng phòng yếu; ít nhiễu sắc tố da. | Phụ thuộc mạnh ánh sáng phòng/màn hình; ngược sáng hoặc phòng tối gây bóng hốc mắt, nhiễu ISO làm giảm tương phản đồng tử. | Mô hình học quá khớp độ tương phản sắc nét của IR có thể giảm Recall hoặc tăng False Closed trong phòng tối. |
| **Phản xạ trên kính (Reflections)** | Phản xạ IR thường là chấm sáng nhỏ/rõ. | Kính cận phản chiếu toàn bộ màn hình laptop/đèn trắng tạo mảng lóa lớn che đồng tử. | Dễ gây nhầm lẫn nhãn khi tài xế đeo kính ngồi trước màn hình sáng. |
| **Cách cắt ROI mắt (Crop Mismatch)** | Cắt bởi bộ dò HOG+SVM cố định của MRL (tỷ lệ lề xung quanh mắt khác nhau, từ `52` đến `299 px`). | Cắt động từ 16 landmark mắt của MediaPipe FaceLandmarker. | Nếu tỷ lệ lề (margin) cắt ở webcam quá chặt hoặc không vuông, gradient mí mắt/lông mày rơi sai vị trí cell HOG -> tụt accuracy mạnh. |

### 8.2. Kế hoạch đánh giá độc lập trên RGB & Protocol thu thập an toàn tại bàn

- **Chưa thu thập dữ liệu RGB trong `DMS-ML-01`** (chờ sự đồng ý của Owner/Project Lead).
- **Quy tắc an toàn & đạo đức bắt buộc:**
  - Chỉ thực hiện **ngồi cố định tại bàn** (tuyệt đối không ghi hình khi lái xe).
  - Không tự ý ghi hình Owner; không tải bất kỳ ảnh khuôn mặt nào lên dịch vụ bên ngoài; lưu cục bộ trong `data/local_rgb/` (đã gitignore).
  - Dữ liệu RGB test được **giữ độc lập hoàn toàn** — không dùng để tinh chỉnh siêu tham số rồi báo cáo lại như tập test độc lập.
- **Kịch bản đề xuất (mỗi kịch bản ghi rõ 2 lớp nhãn độc lập):**
  - **Phân tách bắt buộc giữa Ground Truth trạng thái mắt (`eye_gt`: `OPEN` / `CLOSED` / `PARTIAL_AMBIGUOUS`) và Nhãn hành vi (`behavior_tag`):**
    1. `natural_open` — mắt mở tự nhiên nhìn thẳng (`eye_gt = OPEN`).
    2. `natural_blink` — chớp mắt tự nhiên (`eye_gt` chuyển `OPEN -> CLOSED -> OPEN` ngắn).
    3. `simulated_prolonged_closure` — nhắm mắt kéo dài mô phỏng 2–5s (`eye_gt = CLOSED`).
    4. `squint` — híp mắt / nheo mắt (**không gán nhãn tùy tiện** thành `OPEN` hay `CLOSED`; đánh dấu hành vi `squint` và chỉ đánh giá xem hệ thống có báo động giả kéo dài hay không, hoặc gán `PARTIAL_AMBIGUOUS` khi không rõ).
    5. `yawn` — ngáp (tách rõ ngáp mắt mở vs ngáp híp mắt vs ngáp nhắm mắt).
    6. `head_pose_change` — quay trái/phải, cúi nhẹ/ngẩng đầu.
    7. `glasses_condition` — có đeo kính (nếu tình nguyện viên dùng kính) vs không kính.
    8. `lighting_variation` — đủ sáng ban ngày/đèn bàn vs ánh sáng yếu.
