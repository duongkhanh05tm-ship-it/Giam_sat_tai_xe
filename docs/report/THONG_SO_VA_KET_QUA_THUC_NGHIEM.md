# Thông số và kết quả thực nghiệm

**Nhóm 13 · Học phần Học máy · 15/12/2026**

**Đề tài** — Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế

**DMS-REPORT-EVIDENCE-01** · Mốc phần mềm được duyệt `dms-demo-01` tại `3567f7e` · `DMS_DEMO_01_ACCEPTED_WITH_WARNINGS`

> **Kết luận cho báo cáo.** Trên 19 video đêm NITYMED + FL3D của 8 người thuộc tập kiểm tra giữ riêng, Hybrid phát hiện 64/70 đợt nhắm mắt kéo dài và có 5 cảnh báo sai xác nhận được trên đoạn mắt mở. EAR phát hiện 66/70 và có 13 cảnh báo sai trên đoạn mắt mở. Cần đọc đồng thời số lần bỏ sót, báo sai và tỷ lệ hệ thống đưa ra quyết định. Kết quả này chỉ mô tả dấu hiệu quan sát qua camera. Xem [mục 9](#rgb) để biết cách ghép sự kiện và mẫu số.

## Mục lục

1. [Phạm vi và cách đọc số liệu](#pham-vi)
2. [Luồng xử lý thực tế](#kien-truc)
3. [Độ mở mắt EAR và hiệu chuẩn cá nhân C1](#ear)
4. [Tập MRL, đặc trưng HOG và Linear SVM](#svm)
5. [Vùng mắt, hai mắt bất đồng và Hybrid H3a](#hybrid)
6. [Nhắm mắt kéo dài, phục hồi và âm thanh](#canh-bao)
7. [Góc đầu và điều phối cảnh báo](#huong-dau)
8. [Kết quả phân loại ảnh MRL Locked Test](#mrl-test)
9. [Đánh giá video RGB theo khung và sự kiện](#rgb)
10. [Sai số góc đầu trên AFLW2000-3D](#aflw)
11. [Sáu video demo và nhật ký các mốc thực đo](#demo)
12. [Khởi động, hiệu năng và kiểm thử phần mềm](#kiem-thu)
13. [Hạn chế và hướng kiểm chứng tiếp](#gioi-han)
14. [Tóm tắt để bảo vệ](#bao-ve)
15. [Đối chiếu nguồn và phiên bản](#nguon)

<a id="pham-vi"></a>

## 1. Phạm vi và cách đọc số liệu

Bài toán gồm ba câu hỏi riêng. **Ảnh mắt** cho biết một mắt có đang nhắm. **Video** cho biết một chuỗi quan sát đã đủ để phát cảnh báo hay chưa. **Kiểm thử phần mềm** cho biết hai giao diện có xử lý nhất quán và mất bao lâu. Không có một Accuracy chung cho cả ba.

- **CONFIGURED** — giá trị hoặc quy tắc đang có trong cấu hình và mã thực thi.
- **MEASURED** — kết quả thực nghiệm có tệp lưu, hoặc mốc đọc trực tiếp từ nhật ký chạy ngắn ở mục 11.
- **DERIVED** — tính từ số đếm, dấu thời gian hoặc cấu hình theo công thức ghi kèm. Số làm tròn có thể lệch một đơn vị ở chữ số cuối.
- **NOT_VERIFIED** — chưa có phép đo hoặc bằng chứng đủ để xác nhận.
- **NOT_COVERED** — tập dữ liệu hoặc giao thức không có loại nhãn, đối tượng hay sự kiện cần đánh giá. Dấu “—” trong bảng biểu thị không áp dụng hoặc không có quan sát, không mặc định bằng 0.

**GT** là nhãn tham chiếu. **Dev** dùng khảo sát, chọn phương pháp. **Locked Test / held-out** là tập giữ riêng để đánh giá sau khi chốt cấu hình. Các kết quả lịch sử giữ nguyên phiên bản, không chạy lại Test. Dấu phẩy trong phần diễn giải là dấu thập phân, dấu chấm phân nhóm hàng nghìn. Mã, biểu thức, tên tệp và trích xuất máy có thể dùng dấu chấm thập phân. Thời gian tính bằng giây (s) trừ khi ghi mili giây (ms).

<a id="kien-truc"></a>

## 2. Luồng xử lý thực tế

`run.bat` mở PySide6. Cả màn hình webcam và video gọi `_MonitorView._begin` với `mode="hybrid"`, `compare_mode=True`, `run_calibration=True`. Trên CLI, `main.py` mặc định `ear` và cần cờ `--calibrate` để hiệu chuẩn. Chế độ so sánh tận dụng kết quả đã có trên cùng khung. Cấu hình `detection_mode="ear"` trong JSON riêng lẻ không xác định chế độ của màn hình demo.

```mermaid
flowchart TD
    A["Webcam hoặc video · OpenCV VideoSource"] --> B["Khung BGR gốc và timestamp"]
    B --> C["Kiểm tra khung đen · chuyển RGB"]
    C --> D["MediaPipe Face Landmarker · VIDEO"]
    D --> E["Landmark mắt · EAR trái, phải"]
    D --> F["Vị trí mắt trên ảnh gốc · ROI R0"]
    B --> F
    F --> G["Ảnh xám 48 × 48 · HOG · StandardScaler"]
    G --> H["Linear SVM · gộp hai margin"]
    E --> I["C1 · ngưỡng EAR có hysteresis"]
    D --> I
    I --> J["Hybrid H3a"]
    H --> J
    I --> K["Đếm chớp theo EAR"]
    J --> L["Bằng chứng theo thời gian · L1 đến L3"]
    D --> M["Ma trận khuôn mặt · góc đầu A · trung tính · P2"]
    L --> N["Điều phối cảnh báo"]
    M --> N
    N --> O["Một bộ phát âm thanh khi được bật"]
    N --> P["PySide6 · trạng thái và thống kê"]
    K --> P
    N --> Q["CSV theo thời gian, sự kiện và metadata JSON"]
    K --> Q
```

1. **Thu nhận.** Webcam yêu cầu 640 × 480 theo cấu hình gốc, dùng đồng hồ đơn điệu. Video ưu tiên `CAP_PROP_POS_MSEC`, dự phòng bằng số thứ tự khung chia FPS danh định. Nếu FPS ngoài 1–240 thì dùng 30. Mốc ms cho MediaPipe phải tăng nghiêm ngặt. Hình xem trước webcam được tách khỏi đồng hồ suy luận (mục 12).
2. **Thị giác máy tính và mô hình có sẵn.** Trên khung suy luận, kiểm tra đen khi trung bình ≤ 5 và độ lệch chuẩn ≤ 2. Một lần gọi `detect_for_video` trên RGB liên tục trong bộ nhớ, tối đa một mặt, ba ngưỡng phát hiện, hiện diện và theo dõi cùng bằng 0,5. Lấy landmark và ma trận biến đổi, tắt blendshape. Khung đen không cấp số đo mắt hợp lệ. Phép lật webcam và đường viền thuộc phần hiển thị.
3. **Đặc trưng và học máy.** Từ cùng một mặt, đo tỉ lệ hình học EAR, cắt hai vùng mắt (ROI) và dùng HOG + SVM do nhóm huấn luyện. Độ mở miệng MAR cũng được tính. `mar_threshold_experimental=0.65` không kích hoạt một cảnh báo ngáp độc lập trong `MonitoringEngine`.
4. **Luật quyết định.** C1 cá nhân hóa ngưỡng, H3a xử lý bất đồng theo khung, bộ thời gian tích lũy bằng chứng. Nhánh góc đầu chạy riêng. Hệ thống phân biệt `tracking_status`, `eye_state`, `drowsiness_state` và `head_state`. Mất dấu không chứng minh mắt nhắm.
5. **Đầu ra.** Worker chuyển hình mới nhất qua `LatestFrameSlot`, hiển thị trạng thái, số lần chớp và sự kiện. Khi bật ghi, `SessionLogger` lưu cấu hình, mã mô hình, hồ sơ hiệu chuẩn và CSV theo khoảng 0,25 s, thay đổi trạng thái hoặc sự kiện rời rạc, flush theo cấu hình 2 s. CSV thông thường có thể bỏ qua thời điểm đổi nhãn mắt giữa hai lần ghi. Mục 11 dùng trực tiếp kết quả từng khung.

**Nguồn · CONFIGURED · `3567f7e`.** [VideoSource.read](../../src/video_source.py), [MediaPipeFaceLandmarker.detect_video_frame](../../src/face_landmarker.py), [MonitoringEngine.process_frame](../../src/monitoring_engine.py), [cấu hình gốc](../../configs/baseline_config.json), [CLI](../../main.py), [khởi tạo màn hình](../../src/ui/views_monitoring.py), [MonitoringWorker.run](../../src/ui/worker.py) và [SessionLogger.log_snapshot](../../src/session_logger.py).

<a id="ear"></a>

## 3. Độ mở mắt EAR và hiệu chuẩn cá nhân C1

### 3.1. Sáu điểm cho mỗi mắt

Gọi `p0…p5` là sáu điểm theo đúng thứ tự bên dưới, bên trái/phải tính theo người trong ảnh. Đổi tọa độ chuẩn hóa thành pixel `(x·W, y·H)` trước khi tính khoảng cách Euclid `d`. Độ mở tương đối giảm khi hai mí tiến gần nhau.

| Mắt | p0 | p1 | p2 | p3 | p4 | p5 | Hai cặp dọc | Cặp ngang |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Trái | 362 | 385 | 387 | 263 | 373 | 380 | 385–380, 387–373 | 362–263 |
| Phải | 33 | 160 | 158 | 133 | 153 | 144 | 160–144, 158–153 | 33–133 |

**Nguồn · CONFIGURED · `3567f7e`.** [src/face_metrics.py](../../src/face_metrics.py), `LEFT_EYE_IDX`, `RIGHT_EYE_IDX`, `_extract_xy_points`, `compute_ear_from_points`.

$$
EAR = \frac{d(p_1,p_5)+d(p_2,p_4)}{2\,d(p_0,p_3)}, \qquad
EAR_{avg}=\frac{EAR_L+EAR_R}{2}\quad\text{khi có đủ hai mắt.}
$$

Không tính EAR nếu điểm thiếu, không hữu hạn hoặc chiều ngang ≤ `1e-6` px. Sau hiệu chuẩn, `DriverTemporalAnalyzer.update` lấy trung bình các EAR hữu hạn còn có khi mặt hợp lệ, có thể chỉ còn một bên. C1 lại yêu cầu cả hai mắt. Nếu không có EAR hợp lệ trong EAR/Hybrid, mất mặt hoặc gặp khung đen thì trả `UNKNOWN`, `TRACKING_LOST`. Khung đen đủ 1 s chuyển `CAMERA_BLACK_FRAME` trong bộ thời gian. Chế độ SVM thuần có thể giữ `TRACKING_OK` với mắt `UNKNOWN` khi ROI hỏng.

**Ví dụ minh họa, không phải số đo.** Hai khoảng dọc 6 và 8 px, ngang 25 px cho EAR trái `(6+8)/(2×25)=0.28`. Nếu phải là 0,30 thì trung bình là 0,29. Với ngưỡng đóng 0,23, khung này thuộc trạng thái mở.

### 3.2. C1 chọn và kiểm tra mẫu

| Bước | Điều kiện thực thi |
|---|---|
| Bắt đầu | Đợi 5 khung hợp lệ liên tiếp. Khung thứ 5 mở cửa sổ và là mẫu đầu. Đồng hồ giới hạn toàn bộ tính từ khung đầu đưa vào C1. |
| Điều kiện hai mắt | Cả hai EAR hữu hạn trong [0,10–0,65], chênh tuyệt đối ≤ 0,10, tỉ số nhỏ/lớn ≥ 0,60. |
| Tư thế | Khi có đủ ba góc hữu hạn, loại nếu trị tuyệt đối pitch hoặc yaw > 25°, roll > 22°. Thiếu bộ góc không tự động loại cặp EAR hợp lệ. |
| Nhắm khi lấy mẫu | EAR trung bình < 0,12 hiện nhắc mở mắt. Nếu kéo dài ≥ 0,45 s, xóa cửa sổ đã mở và các mẫu, đợi ổn định lại. Giữ mốc giới hạn toàn phiên. |
| Kết thúc thông thường | Thu ≥ 3,0 s kể từ khi ổn định, có ≥ 25 mẫu hợp lệ, tỉ lệ mẫu hợp lệ trên số khung trong cửa sổ ≥ 0,60. Thiếu mẫu hoặc tỉ lệ thấp thì kéo dài. |
| Giới hạn | Đến 10,0 s kể từ lúc bắt đầu C1 thì chốt với dữ liệu đang có. Cuối nguồn có thể chốt sớm. Hàm chốt vẫn xét số mẫu và chất lượng. |
| Từ chối | Dưới 25 mẫu là thiếu mẫu. Đủ mẫu nhưng baseline < 0,14, IQR > 0,12 hoặc tỉ lệ hợp lệ < 0,60 là không đáng tin cậy. Cả hai dùng ngưỡng mặc định 0,230, `calibrated=False`. |

**Nguồn · CONFIGURED · `dd81d0f`, đối chiếu `3567f7e`.** [configs/eye_recognition_freeze.json](../../configs/eye_recognition_freeze.json) → `ear_calibration`, [src/calibration.py](../../src/calibration.py) → `_is_valid_sample`, `add_sample`, `_clear_window`, `finalize` và [make_eye_calibrator](../../src/monitoring_engine.py). C1 dùng bộ góc cũ từ `head_pose_from_transform_matrix`, rơi về `head_pose_angles` khi cần. Không thay bằng góc tương đối P2.

Với dãy EAR trung bình hợp lệ `x`, tính `m = median(x)`, giữ `x ≥ 0.75m` để bớt ảnh hưởng chớp mắt. Baseline `B` là median phần còn lại, dùng lại `m` nếu còn ít hơn `max(5, floor(0.30n))` mẫu. Tính riêng median mỗi mắt cho hồ sơ. IQR = Q75 − Q25 trên dãy trung bình **trước** lọc chớp. Khi hồ sơ đáng tin cậy,

$$
T=\operatorname{round}\bigl(\operatorname{clip}(0.70B,\ 0.10,\ 0.40),4\bigr),\qquad T_{\rm mo}=T+0.015.
$$

`0.70` do engine truyền từ cấu hình, khác giá trị mặc định `0.75` của hàm khởi tạo độc lập và khác hệ số lọc chớp 0,75. Khi thất bại, giá trị baseline do hàm trả về được dựng từ `0.23/0.70` để đi kèm ngưỡng dự phòng, không dùng làm số đo sinh lý.

### 3.3. Hysteresis và giao diện

- Nếu EAR trước đó là `CLOSED`, chỉ mở lại khi `EAR ≥ T + 0.015`. Ở các trạng thái trước khác, đóng khi `EAR < T`, còn lại mở nếu hợp lệ. Quy tắc này xét trạng thái EAR trước H3a.
- **Ví dụ minh họa** với `B=0.30` cho `T=0.210` và ngưỡng mở 0,225. Giá trị 0,218 giữ đóng sau một khung đóng và giữ mở sau một khung mở. Khi dùng dự phòng, hai ngưỡng là 0,230 và 0,245.
- Giao diện cho biết đang mở camera, nạp mô hình rồi hiệu chuẩn. Các pha `WAITING_FACE`, `OPEN_EYES_PROMPT`, `COLLECTING` và `EXTENDING` đi cùng tiến độ. Khi chốt, giao diện báo đang giám sát và nêu rõ trường hợp thiếu mẫu hoặc không đáng tin cậy dùng ngưỡng mặc định. Có nút **Hiệu chuẩn lại**. Trong lúc C1 đang thu, engine có thể hiển thị nhãn tức thời nhưng đặt thời gian tích lũy và cấp cảnh báo bằng 0. Khung chốt C1 bắt đầu lại bộ thời gian.

**Nguồn · CONFIGURED · `3567f7e`.** [BaselineCalibrator._robust_open_eye_median và progress_info](../../src/calibration.py), [DriverTemporalAnalyzer._classify_eye_ear](../../src/temporal_detector.py), [MonitoringEngine.request_recalibration](../../src/monitoring_engine.py), [giao diện _format_alert_banners](../../src/ui/views_monitoring.py).

<a id="svm"></a>

## 4. Tập MRL, đặc trưng HOG và Linear SVM

### 4.1. Nguồn và chia tập theo người

[MRL Eye Dataset](https://mrl.cs.vsb.cz/eyedataset.html) do Media Research Lab, VŠB – Đại học Kỹ thuật Ostrava công bố (Radovan Fusek, ISVC 2018). Dự án dùng [bản sao Kaggle](https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset) ghi trong [acquisition_metadata.json](../../artifacts/dataset/acquisition_metadata.json). SHA-256 của gói là giá trị tự tính, chưa có mã chính thức để so độc lập. Ảnh một kênh, chủ yếu cận hồng ngoại (IR). Không phân phối lại ảnh gốc.

Đã quét **84.898 ảnh**, loại **71** gồm cả 66 bản trong 33 nhóm trùng byte nhưng mâu thuẫn nhãn và 5 bản thừa trong cùng người. Còn **84.827** ảnh của **37** người. Quy ước MRL đảo chiều so với dự án. Mã gốc 1 → `OPEN=0`, mã gốc 0 → `CLOSED=1`. Lớp dương là CLOSED.

| Tập MRL | Người | Ảnh | OPEN | CLOSED | Mục đích |
|---|---:|---:|---:|---:|---|
| Train | 24 | 59.506 | 30.488 | 29.018 | Học bộ chuẩn hóa và mô hình |
| Validation | 8 | 12.654 | 6.204 | 6.450 | Chọn đặc trưng, mô hình, ngưỡng |
| Locked Test | 5 | 12.667 | 6.224 | 6.443 | Đánh giá sau đóng băng |
| Tổng hợp lệ | 37 | 84.827 | 42.916 | 41.911 | Ảnh từng mắt |

**Nguồn · MEASURED · MRL · `8c13663` và `0cdcc50`.** [dataset_summary.json](../../artifacts/dataset/dataset_summary.json) → `label_convention`, `eye_state_counts`, [exclusion_report.json](../../artifacts/dataset/exclusion_report.json) → `exclusion_reason_counts`, [split_report.json](../../artifacts/dataset/split_report.json) → `splits`, [data_integrity_report.json](../../artifacts/ml/data_integrity_report.json) → `leakage_checks`.

Chia theo `subject_id`, tìm kiếm cân bằng với seed 42, 4.000 phương án, mục tiêu 70/15/15% ảnh. Test gồm `s0012, s0017, s0022, s0026, s0027`. Mỗi cặp tập có giao bằng 0 theo người, SHA-256 byte và SHA-256 pixel đã giải mã. Kiểm tra này chưa loại trừ mọi ảnh gần giống nhau. Mô hình đóng băng chỉ học trên Train.

### 4.2. Từ ảnh mắt đến điểm quyết định

HOG biểu diễn hướng thay đổi độ sáng tại các vùng nhỏ. Đường mi, khe mắt và viền mắt tạo cấu trúc gradient khác nhau khi mở và nhắm. Mô hình tuyến tính trên vector HOG đủ gọn để thử nhiều cấu hình trên CPU, kiểm tra dấu điểm và giải thích quyết định. Điểm yếu là nhạy với cách cắt vùng mắt, tương phản và thay đổi miền ảnh.

| Thành phần | Cấu hình đã chọn |
|---|---|
| Tiền xử lý chung | Kiểm tra ảnh, đổi xám uint8, resize 48 × 48 px. Thu nhỏ bằng `INTER_AREA`, phóng bằng `INTER_LINEAR`. `raw_0_1` chia 255 thành float32. Không dùng CLAHE trong mô hình được chọn. |
| HOG | 8 hướng, ô 8 × 8 px, khối 2 × 2 ô, `L2-Hys`, `transform_sqrt=False`, vector một chiều. |
| Số chiều | **DERIVED** · 6 × 6 ô → 5 × 5 vị trí khối trượt một ô → `5×5×2×2×8 = 800`, trùng `feature_dim` lưu trong model. |
| Chuẩn hóa | `StandardScaler(with_mean=True, with_std=True)` áp dụng theo từng chiều, dùng trung bình và thang đo học từ Train. |
| Bộ phân loại | `LinearSVC`, `C=0.01`, `loss=squared_hinge`, `penalty=l2`, `dual=auto`, `tol=0.0001`, `max_iter=5000`, `class_weight=None`, `random_state=42`. Hội tụ sau 11 vòng (MEASURED). |
| Quyết định | `m = wᵀz + b` trên vector đã chuẩn hóa. `m ≥ 0` → CLOSED, `m < 0` → OPEN. Độ lớn margin là điểm có dấu theo mô hình, không có hiệu chuẩn xác suất. |
| Bản đóng băng | `models/eye_state_svm.joblib`, 25.704 byte (MEASURED), mã `hog_linearsvc_C1s_B4_size48_ppc8_o8_raw01_scaler_C0p01` |

**Nguồn · CONFIGURED trừ dòng ghi riêng · MRL Train · `0cdcc50`.** [Metadata](../../models/eye_state_svm.metadata.json) → `preprocessing_config`, `hog_config`, `svm_params`, `decision_score_semantics`, [model_freeze.json](../../artifacts/ml/model_freeze.json), [preprocess_eye_image](../../src/eye_preprocessing.py), [EyeFeatureExtractor.extract_from_preprocessed](../../src/ml/feature_extractor.py), [_fit_and_evaluate_candidate](../../src/ml/train_svm.py).

**SHA-256 của mô hình** · `db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5`. Runtime bật `svm_verify_sha256` và xử lý hai mắt theo lô khi có thể.

### 4.3. Cách chọn, trước khi mở Test

Đã thử **17 ứng viên** trên Validation. Lọc mô hình hội tụ, xét Macro F1 cao nhất. Trong khoảng chênh ≤ 0,001, ưu tiên không cần scaler, ít chiều, thời gian trung vị thấp hơn rồi F1 cao hơn. Mô hình thắng đạt **Macro F1 Validation 0,910621**. Quét ngưỡng cho thấy −0,1 đạt 0,911233, mức tăng 0,000612 dưới yêu cầu 0,003 nên giữ **0,0**. Không dùng 0,910621 làm kết quả Test.

**Nguồn · MEASURED / CONFIGURED · MRL Validation · `0cdcc50`.** [candidate_results.csv](../../artifacts/ml/candidate_results.csv), [validation_metrics.json](../../artifacts/ml/validation_metrics.json) → `total_candidates_evaluated`, `threshold_analysis`, [metadata](../../models/eye_state_svm.metadata.json) → `threshold_selection`, [cấu hình huấn luyện](../../configs/ml_training_config.json), [select_best_candidate](../../src/ml/train_svm.py).

<a id="hybrid"></a>

## 5. Vùng mắt, hai mắt bất đồng và Hybrid H3a

### 5.1. ROI R0 và gộp hai dự đoán

- **R0** lấy tâm hộp bao 16 điểm viền của từng mắt trên ảnh BGR gốc. Cạnh vuông làm tròn từ `1.6 × khoảng cách hai khóe`, căn chỉnh cục bộ khi độ nghiêng tuyệt đối ≥ 1°. Loại khi hình học không hợp lệ, tâm ra ngoài, độ nghiêng > 45°, bề rộng mắt < 10 px, cạnh ROI < 16 px hoặc tỉ lệ ngoài ảnh ước lượng > 0,12.
- Các ngưỡng loại cứng khác gồm độ lệch chuẩn mức xám < 1,5, sáng trung bình < 4 hoặc > 251, phương sai Laplacian < 0,5. Cảnh báo chất lượng mềm vẫn có thể đi tiếp. ROI không đạt làm thiếu điểm SVM, còn nhánh EAR vẫn xét hình học riêng.
- `mean_margin_conflict_guard` cần **hai** kết quả hợp lệ, hữu hạn. Chỉ còn một hoặc không còn mắt nào thì SVM gộp là UNKNOWN. Khi cùng nhãn, giữ nhãn và tính `m=(mL+mR)/2`.
- Khi trái và phải khác nhãn, trả UNKNOWN nếu **cả hai** độ lớn margin ≥ 0,25 **hoặc** độ chênh tuyệt đối ≥ 2,0. Nếu không, dấu trung bình quyết định, m ≥ 0 là CLOSED. Đây là cơ chế giảm quyết định thiếu căn cứ khi mắt bất đối xứng.

**Nguồn · CONFIGURED · `3567f7e`.** [src/eye_roi.py](../../src/eye_roi.py) → `EyeROIConfig`, `_extract_single_eye_roi`, [src/svm_eye_classifier.py](../../src/svm_eye_classifier.py) → `aggregate_two_eye_svm`, `predict_from_rois`, [cấu hình đóng băng](../../configs/eye_recognition_freeze.json) → `eye_roi` và `frozen_svm`.

### 5.2. Quyết định trên một khung

`H3a_borderline_d75_m25` dùng **trạng thái EAR sau hysteresis**. Vùng biên gồm các khung EAR đang đóng nhưng chưa xuống dưới 75% ngưỡng đóng. Do hysteresis, một số giá trị trong vùng này có thể cao hơn T.

| Trạng thái EAR | Kết quả SVM gộp | H3a | Diễn giải |
|---|---|---|---|
| Không xác định | Bất kỳ | UNKNOWN | Thiếu căn cứ hình học |
| OPEN | OPEN, CLOSED hoặc UNKNOWN | OPEN | Dự đoán nhắm đơn độc của SVM không đủ để đóng |
| CLOSED và `EAR < 0.75T` | Bất kỳ | CLOSED | Giữ bằng chứng nhắm sâu, kể cả ROI hỏng |
| CLOSED vùng biên | CLOSED | CLOSED | Hai nhánh đồng ý |
| CLOSED vùng biên | OPEN với `m ≤ −0.25` | OPEN | Điểm mở đủ mạnh để sửa nhầm ở vùng biên |
| CLOSED vùng biên | OPEN yếu hoặc thiếu margin | UNKNOWN | Chưa phân giải được bất đồng |
| CLOSED vùng biên | UNKNOWN | UNKNOWN | ROI hoặc hai mắt chưa đủ tin cậy |

**Nguồn · CONFIGURED · `7d8afb1`, đóng băng `dd81d0f`, đối chiếu `3567f7e`.** [HybridEyeStateFusion._classify_ear_zone và fuse_signals](../../src/eye_fusion.py), [hybrid_fusion](../../configs/eye_recognition_freeze.json). Chính sách `borderline_margin_aware` không chờ ba khung liên tiếp như ứng viên H4.

```text
nếu thiếu EAR hợp lệ                     → UNKNOWN
nếu trạng thái EAR là OPEN               → OPEN
nếu EAR < 0.75 × T                       → CLOSED
nếu SVM là CLOSED                        → CLOSED
nếu SVM là OPEN và m hữu hạn ≤ −0.25     → OPEN
còn lại                                  → UNKNOWN
```

**Ví dụ minh họa.** Với T = 0,230, ranh giới nhắm sâu là 0,1725. EAR = 0,20 vừa chuyển sang đóng và SVM mở với m = −0,40 sẽ cho OPEN. Nếu m = −0,10 thì kết quả là UNKNOWN. EAR = 0,15 vẫn cho CLOSED dù SVM mở. Mục tiêu là giảm nhầm mắt híp với mắt nhắm ở vùng biên. Chưa có GT riêng cho mắt híp, mắt nhỏ bẩm sinh hoặc nháy một mắt để lượng hóa mức cải thiện.

<a id="canh-bao"></a>

## 6. Nhắm mắt kéo dài, phục hồi và âm thanh

### 6.1. Ba đồng hồ khác nhau

Gọi `Δt = min(tᵢ − tᵢ₋₁, 0.25)` giây, bằng 0 ở khung đầu hoặc sau reset, từ chối thời gian đi lùi. Cập nhật theo nhãn **khung hiện tại**. Vì thế khung CLOSED đầu tiên có thể đã cộng một khoảng Δt. Gọi `O` là `observed_closed_sec`, `E` là `closure_evidence_sec`, `S` là `stable_open_sec`. Giao diện có thể hiện O, còn **E quyết định cấp**.

| Quan sát | O và S | Cập nhật E | Cấp mắt, sự kiện |
|---|---|---|---|
| CLOSED | `O += Δt`, S = 0 | `min(6, E + Δt)` | So ngưỡng từ L3 xuống L1. Lần đầu đạt ≥ L1 trong đợt thì tăng `episode_count` và phát `episode_started`. |
| OPEN khi chưa có đợt | O = 0, `S += Δt` | `max(0, E − 2Δt)`, xóa hết nếu S ≥ 0,5 | Cấp 0. Có thể còn bằng chứng sau một lần mở rất ngắn. |
| OPEN trong đợt, S < 0,5 | Giữ O, `S += Δt` | `max(0, E − 2Δt)` | Cấp 0 ngay khung OPEN, trạng thái `RECOVERING`. Nhắm lại thì dùng E còn lại, chưa tăng số đợt. |
| OPEN đủ 0,5 s trong đợt | O = 0 | E = 0 | `eye_recovery_confirmed`, kết thúc đợt, về `NORMAL`. |
| UNKNOWN hoặc mất dấu | O = S = 0 | Giữ trong khoảng đệm. Khi bộ đếm tương ứng **> 0,3 s**, mỗi bước `max(0, E − Δt)` | Không cộng nhắm, không xác nhận mở. Cấp mắt 0. Sau thời gian đệm, khi E về 0 thì bỏ cờ đợt. |

**Nguồn · CONFIGURED · `3567f7e`.** [DriverTemporalAnalyzer.update, _compute_dt và _eye_alert_level_from_evidence](../../src/temporal_detector.py), [baseline_config.json](../../configs/baseline_config.json) → `max_dt_sec`, `evidence_*`, `tracking_lost_grace_sec`, `recovery_open_sec`. Bảng mô tả riêng nhánh mắt trước phân xử ở mục 7.

**Chớp mắt.** Trong Hybrid, `hybrid_use_ear_blink=True`. Bộ đếm riêng cộng Δt của EAR CLOSED và chỉ ghi một chớp khi EAR chuyển CLOSED → OPEN với thời gian **0,025–0,600 s, kể cả hai đầu**, ngoài đợt cảnh báo. Mất dấu ngắt chuỗi. H3a có thể cho OPEN sớm hơn EAR. Vì vậy số chớp không suy ra từ số lần H3a đổi nhãn. Một lần nhắm 0,8 s từ E = 0 có thể không được tính là chớp và cũng chưa đủ L1.

**Đếm sự kiện.** Tăng L1 → L2 → L3 trong cùng đợt chỉ tính một lần. Số khung cảnh báo, số lần đổi trạng thái `prolonged_events` / `warning_events` của engine, số đợt, số lần phát lại âm và số sự kiện ghép GT là các đại lượng khác nhau.

### 6.2. Cấp, mẫu âm và ngắt

Áp dụng khi đã qua hiệu chuẩn mắt, đang có nhãn CLOSED và âm thanh được bật. Chu kỳ dưới đây tính **từ đầu mẫu đến đầu mẫu tiếp theo** nếu vẫn cùng cấp. Cột nghỉ cuối là thời gian lý thuyết còn lại của chu kỳ khi phát hết mẫu.

| Cấp và trạng thái | Điều kiện kích hoạt | Mẫu âm cơ bản | Biên độ | Dài mẫu / chu kỳ / nghỉ cuối | Điều kiện ngắt |
|---|---|---|---:|---|---|
| L1 · `PROLONGED_EYE_CLOSURE` | 1,2 ≤ E < 2,0 s | 880 Hz, 2 âm × 700 ms, cách 200 ms | 0,28 | 1,60 / 3,00 / 1,40 s | L2 hoặc L3 thay thế, hay hết yêu cầu mắt |
| L2 · `DROWSINESS_WARNING` | 2,0 ≤ E < 4,0 s | Luân phiên 900 và 1.200 Hz, 8 đoạn × 250 ms, không chèn nghỉ | 0,34 | 2,00 / 2,40 / 0,40 s | L3 thay thế hoặc hết yêu cầu mắt |
| L3 · `DROWSINESS_WARNING` | 4,0 ≤ E ≤ 6,0 s | Còi quét FM 850–1.500 Hz, 4 chu kỳ × 600 ms, liên tục | 0,40 | 2,40 / 2,65 / 0,25 s | Hết yêu cầu mắt |
| Đầu · mã âm 10 | R05 bật, có cảnh báo đầu và không có cấp mắt | 620 rồi 780 Hz, 2 đoạn × 300 ms, không chèn nghỉ | min(L1, 0,24) | 0,60 / 3,00 / 2,40 s | Bất kỳ cấp mắt nào ưu tiên hoặc hết yêu cầu đầu |

**Nguồn · CONFIGURED và DERIVED · `3567f7e`.** [configs/baseline_config.json](../../configs/baseline_config.json) → `prolonged_closure_sec`, `drowsiness_warning_sec`, `severe_drowsiness_sec`, `audio_l*`, `alert_repeat_level*`. [src/alert_system.py](../../src/alert_system.py) → `build_pattern_specs_from_config`, `synthesize_pattern_waveform`, `trigger`, `clear`. Thời lượng = tổng các đoạn và khoảng nghỉ bên trong. Nghỉ cuối = chu kỳ − thời lượng. Đây là thông số tổng hợp tín hiệu.

Âm chuẩn `sounddevice` lấy mẫu 44.100 Hz, tăng/giảm biên ở mép 15 ms, trần biên độ 0,45. Tùy chọn desktop nhân âm lượng mắt với hệ số 0,1–1,0 và chặn trong giới hạn. Biên độ số không suy ra dB tại tai. Webcam mặc định bật âm. Video chỉ phát âm khi chọn **Phát theo thời gian thực** và bật âm trong tùy chọn.

Một worker âm thanh giữ tối đa một lệnh chờ. Tăng ưu tiên hoặc chuyển trả từ mắt về đầu được vượt thời gian chờ lặp, hủy lệnh cũ và yêu cầu dừng âm cũ. Khi không còn nguồn, tắt âm, tạm dừng hoặc dừng phiên, worker gọi `clear`. Mắt OPEN, UNKNOWN hoặc mất dấu loại yêu cầu **riêng của mắt**, nguồn đầu có thể vẫn hoạt động. `winsound.Beep` dự phòng chạy đồng bộ theo lát âm ≤ 150 ms, kiểm tra hủy giữa các lát, còi được xấp xỉ bậc thang. Nếu không có backend có thể chỉ hiện cảnh báo. **NOT_VERIFIED** đối với thời điểm thực tế loa bắt đầu hoặc ngừng phát.

**Nguồn · CONFIGURED.** [AlertSystem._dispatch_to_backend và _dispatch_winsound_sliced](../../src/alert_system.py), [UIPreferences.apply_to_runtime_config](../../src/ui/preferences.py), [màn hình giám sát](../../src/ui/views_monitoring.py), [MonitoringWorker.run](../../src/ui/worker.py).

### 6.3. Dòng thời gian lý thuyết

**Minh họa theo cấu hình, không phải dữ liệu người thật.** Giả sử E ban đầu bằng 0, nhắm liên tục, khung đều và không mất dấu. Từ mốc 0 s, E đạt 1,2 s → L1, 2,0 s → L2, 4,0 s → L3. Nếu mở ở 4,4 s thì cấp mắt về 0 ở ngay khung mở. Mở ổn định thêm khoảng 0,5 s kết thúc đợt, gần 4,9 s. L1 có thể bị L2 cắt sau khoảng 0,8 s dù mẫu L1 dài 1,6 s. Nếu chỉ mở 0,1 s thì E giảm khoảng 0,2 s, lần nhắm tiếp có thể cảnh báo lại nhanh. Trong video, thời điểm vượt ngưỡng phụ thuộc Δt và cách làm tròn số thực. [Mục 11](#demo) có mốc đo từng khung.

<a id="huong-dau"></a>

## 7. Góc đầu và điều phối cảnh báo

### 7.1. Từ ma trận tới góc tương đối

**Phương pháp A.** Tách ma trận con 3 × 3 từ ma trận biến đổi khuôn mặt 4 × 4 do MediaPipe trả về. Chuẩn hóa độ dài từng cột, loại ma trận thiếu, không hữu hạn, cột suy biến, định thức < 0,5 hoặc chuẩn Frobenius của `RᵀR − I` > 0,15. `cv2.RQDecomp3x3` trả ba góc. Đổi dấu cả ba, quy về [−180°, 180°), loại nếu trị tuyệt đối bất kỳ góc nào > 89°. Ảnh gốc không lật. Nếu dùng đầu vào đã phản chiếu, hàm đảo thêm yaw và roll. Phương pháp B dùng `solvePnP` là đối chứng đánh giá. P2 không tự chuyển sang B khi thiếu ma trận.

**Trung tính độc lập.** Lấy mẫu với trị tuyệt đối yaw ≤ 35°, pitch ≤ 30°, roll ≤ 25°. Đợi 5 khung hợp lệ liên tiếp, thu 3 s, cần 25 mẫu, giới hạn 10 s. Chấp nhận tỉ lệ hợp lệ ≥ 0,55 và IQR từng trục yaw, pitch ≤ 12°. Lấy median từng góc. Nếu `UNRELIABLE` hoặc `INSUFFICIENT`, dùng bộ góc gốc 0°. Trừ trung tính, chuẩn hóa vòng góc rồi làm mượt từng trục bằng `EMAᵢ = 0.35·gócᵢ + 0.65·EMAᵢ₋₁`, khởi tạo bằng giá trị đầu hợp lệ.

| Trục theo người lái | Vào trạng thái P2 | Giữ trạng thái hiện có | Tính vào thời gian lệch |
|---|---|---|---|
| Yaw trái / phải | ≤ −30° / ≥ +30° | ≤ −26° / ≥ +26° | Có |
| Pitch cúi / ngẩng | ≤ −20° / ≥ +24° | ≤ −16° / ≥ +20° | Có |
| Roll, dương khi tai phải hạ | Trị tuyệt đối ≥ 25° | Trị tuyệt đối ≥ 21° | Không khi chỉ nghiêng, mặc định `roll_triggers_distraction=False` |

**Nguồn · CONFIGURED · `96a5f98`, đối chiếu `3567f7e`.** [configs/head_pose_freeze.json](../../configs/head_pose_freeze.json) → `P2_moderate_y30_p20_d2p0`, [src/head_pose.py](../../src/head_pose.py) → `extract_head_pose_from_matrix`, `HeadPoseCalibrator`, `HeadDistractionAnalyzer._classify_orientation`, `update`. Giá trị thiếu trong JSON gốc lấy từ [BaselineConfig](../../src/config.py) và `HeadPoseConfig`.

### 7.2. Thời gian và quyền ưu tiên

Ưu tiên giữ hướng cũ theo hysteresis 4°. Khi chọn hướng mới, nếu cả yaw và pitch vượt ngưỡng, chọn trục có tỉ số độ lớn/ngưỡng lớn hơn, xét roll sau. Lệch hợp lệ cộng Δt, tối đa 0,25 s mỗi bước. Đủ **2,0 s** và bật R05 thì có `DISTRACTION_WARNING`. Hướng thẳng hoặc chỉ nghiêng làm giảm thời gian lệch 2Δt. Cảnh báo có thể còn trong lúc số tích lũy ≥ 2 s. Khi dưới ngưỡng trong đợt chưa hồi phục, chỉ giữ cảnh báo nếu hướng lại lệch. Ổn định 0,5 s thì xóa tích lũy và kết thúc đợt. Khi mất dấu, đặt hướng UNKNOWN, không phát cảnh báo P2, xóa EMA, sau > 0,3 s giảm 2Δt mỗi bước.

R05 **tắt mặc định**, có thể bật trên giao diện hoặc bằng `--enable-head-pose-exp` nếu dùng CLI. Kiểm tra hướng đầu chỉ cho biết tư thế mặt. Mắt có thể liếc khi đầu vẫn thẳng, người quay đầu cũng có thể đang quan sát gương. Chưa có nhãn xác nhận ánh nhìn hay sự chú ý nhận thức.

**Điểm cần lưu ý khi đọc log.** `AlertArbitrator.arbitrate` quy định mắt L3 > L2 > L1 > đầu. Tuy nhiên, khi bật R05, `DriverTemporalAnalyzer.update` vẫn có nhánh đầu cũ dùng góc tương đối cũ, `abs(yaw)>30°` hoặc `abs(pitch)>20°` trong bộ tích lũy 2 s. Hàm trả `alert_level=max(eye_alert_level, head_alert_level)` với cấp đầu cũ bằng 1 khi kích hoạt. `MonitoringEngine.process_frame` thay trường trạng thái và góc đầu bằng P2 nhưng truyền chính cấp gộp này vào đối số `eye_alert_level`. Vì vậy nguồn cảnh báo `EYE` có thể xuất hiện dù `drowsiness_state=NORMAL`. Mục 11 ghi nhận trường hợp cụ thể, không đếm nó là nhắm mắt kéo dài. Giới hạn này được giữ nguyên theo phạm vi tài liệu.

**Nguồn · CONFIGURED · `3567f7e`.** [DriverTemporalAnalyzer.update](../../src/temporal_detector.py), [MonitoringEngine.process_frame](../../src/monitoring_engine.py), [AlertArbitrator.arbitrate](../../src/head_pose.py), [main.py](../../main.py), [tùy chọn UI](../../src/ui/preferences.py).

<a id="mrl-test"></a>

## 8. Kết quả phân loại ảnh MRL Locked Test

### 8.1. Ma trận nhầm lẫn

Đơn vị là **ảnh một mắt**, ngưỡng 0,0. Hàng là nhãn thật, cột là dự đoán. Ký hiệu TP, FP, FN, TN lấy CLOSED làm dương.

| GT \ Dự đoán | OPEN (0) | CLOSED (1) | Tổng |
|---|---:|---:|---:|
| OPEN (0) | 5.663 TN | 561 FP | 6.224 |
| CLOSED (1) | 1.335 FN | 5.108 TP | 6.443 |
| Tổng | 6.998 | 5.669 | 12.667 |

**Nguồn · MEASURED · MRL IR Locked Test, 5 người · `0cdcc50`.** [artifacts/ml/confusion_matrix.json](../../artifacts/ml/confusion_matrix.json) → `order`, `matrix`. Tổng hàng/cột là DERIVED bằng phép cộng.

| Chỉ số | Giá trị | Cách hiểu và công thức đối chiếu |
|---|---:|---|
| Accuracy | 0,850320 | Tỉ lệ đúng trên toàn bộ ảnh, (TP + TN)/N = 10.771/12.667 |
| Precision CLOSED | 0,901041 | Trong số dự đoán nhắm, phần đúng là TP/(TP + FP) |
| Recall CLOSED | 0,792798 | Trong số mắt thật sự nhắm, phần nhận ra là TP/(TP + FN) |
| F1 CLOSED | 0,843461 | Trung bình điều hòa của precision và recall, 2TP/(2TP + FP + FN) |
| Precision / Recall / F1 OPEN | 0,809231 / 0,909865 / 0,856603 | Đổi vai trò hai lớp khi tính cho OPEN |
| Macro F1 | 0,850032 | Trung bình số học hai F1, mỗi lớp một nửa trọng số |
| Balanced Accuracy | 0,851332 | Trung bình recall hai lớp |
| FPR | 0,090135 | Tỉ lệ mắt mở bị gọi nhắm, FP/(TN + FP) = 561/6.224 |
| FNR | 0,207202 | Tỉ lệ mắt nhắm bị bỏ sót, FN/(TP + FN) = 1.335/6.443 |
| ROC-AUC | 0,933435 | Diện tích dưới đường TPR theo FPR khi quét ngưỡng điểm. Không suy ra từ một ma trận tại ngưỡng 0. |

**Nguồn · MEASURED · MRL IR Locked Test · `0cdcc50`.** [test_metrics.json](../../artifacts/ml/test_metrics.json) → `test_overall` và `per_class`. Các phép chia đối chiếu là DERIVED từ ma trận trên. AUC dùng điểm liên tục trong [src/ml/metrics_utils.py](../../src/ml/metrics_utils.py).

### 8.2. Kính và độ biến thiên theo người

| Kính | Ảnh | CLOSED thật | Accuracy | P CLOSED | R CLOSED | F1 CLOSED | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Không (0) | 9.229 | 3.449 | 0,918626 | 0,860502 | 0,933604 | 0,895564 | 0,914455 | 0,974549 |
| Có (1) | 3.438 | 2.994 | 0,666958 | 0,979761 | 0,630595 | 0,767324 | 0,590823 | 0,867631 |

**Nguồn · MEASURED · MRL IR Locked Test · `0cdcc50`.** [test_metrics.json](../../artifacts/ml/test_metrics.json) → `test_subgroups.glasses`, `test_per_subject_summary`, `statistical_limitations`.

Nhóm đeo kính có 1.106 lần nhắm bị dự đoán mở trên 2.994 ảnh nhắm. Phân bố lớp giữa hai nhóm rất khác nhau. Chưa thể quy toàn bộ chênh lệch cho kính hoặc phản xạ kính. Trung bình Macro F1 khi cho **mỗi người** trọng số bằng nhau là 0,806201. Khoảng bootstrap 95% theo người (2.000 lần lấy mẫu lại) là [0,712393 – 0,897816], chỉ xấp xỉ vì có 5 người. Không diễn giải 12.667 ảnh như 12.667 người độc lập.

<a id="rgb"></a>

## 9. Đánh giá video RGB theo khung và sự kiện

### 9.1. Dữ liệu và ý nghĩa của nhãn

| Tập người thật | Dev | Test giữ riêng | Phạm vi |
|---|---|---|---|
| Eyeblink8 (EB8) + Talking Face (TF) | 4 EB8 + 1 TF, 3 người, 283 chớp trong phép so sánh Dev | Chỉ EB8, 4 video, 2 người, 186 chớp (183 đầy đủ, 3 không đầy đủ) | RGB ban ngày trong nhà, không có đợt nhắm ≥ 1,2 s để đo recall kéo dài |
| NITYMED + FL3D (NIT) | 25 video, 11 người, 64 đợt ≥ 1,2 s | 19 video, 8 người, 70 đợt ≥ 1,2 s và 41 đợt ngáp | Video RGB ban đêm trong xe, thiếu nhãn chớp mắt đầy đủ |

**Nguồn · CONFIGURED / MEASURED.** [Chia người](../../configs/eye_recognition_freeze.json) → `subject_splits`, [Dev ban ngày](../../artifacts/evaluation/hybrid_dev_experiments.json) → `split_verification`, `blink_summary`, [Dev ban đêm](../../artifacts/evaluation/calibration_dev_experiments.json) → `prolonged_gt_fixed_all`, [Locked RGB](../../artifacts/evaluation/locked_rgb_evaluation.json) → `subjects`, `video_count` và số sự kiện. Dev và Test không trùng ID người trong từng nguồn. TF không có Locked Test.

- **EB8/TF.** Hai mắt cùng cờ C → CLOSED. Ngoài chớp, nhìn chính diện, không mờ/che và không cờ đóng → OPEN. Phần chuyển tiếp, một mắt đóng, không rõ hoặc thiếu nhãn → UNKNOWN. Ghép nhóm theo `blink_id`. Nhóm có ít nhất một cờ C được đánh dấu chớp đầy đủ theo bộ đọc. GT chớp bao gồm chuyển tiếp, rộng hơn chuỗi CLOSED.
- **NIT.** Bộ đọc FL3D quy đổi `alert` → OPEN, nhãn nguồn `microsleep` → CLOSED, `yawning` → ngữ cảnh ngáp và GT mắt UNKNOWN. Khác hoặc thiếu → UNKNOWN. Đây là quy ước ánh xạ nhãn hành vi sang mắt, không xác thực y khoa. Ghép các mã khung lân cận cách nhau ≤ 2, lấy khoảng [khung đầu/FPS, (khung cuối + 1)/FPS), giữ nhắm ≥ 1,2 s, ngáp ≥ 0,4 s. Không xem tên thư mục là nhãn cho mọi khung.

**Nguồn · CONFIGURED.** [parse_blinking_matters_tag](../../src/evaluation/external_rgb_adapter.py) và [parse_fl3d_video_annotations](../../src/evaluation/supplementary_rgb_adapter.py). Nguồn video và giấy phép ở mục 11.

### 9.2. Cách tính để không nhầm mẫu số

Phân loại theo khung trả lời “khung này mở hay nhắm?”. Theo sự kiện trả lời “có báo được một đợt trong số các đợt có nhãn?”. Một sai số kéo dài nhiều khung có thể chỉ tạo một cảnh báo. Một dự đoán đúng ở vài khung nhắm vẫn có thể chưa tích đủ E để báo.

| Ký hiệu dùng trong các bảng | Định nghĩa |
|---|---|
| M, G, B | M = số khung được giám sát. G = số khung trong M có GT nhị phân. B = TP + FP + TN + FN, số khung trong G có dự đoán nhị phân. |
| Uc, Uo, U | Uc và Uo là số dự đoán UNKNOWN trên GT CLOSED và OPEN. G = B + Uc + Uo. `U (n)` = Uc + Uo. Tỉ lệ U = (Uc + Uo)/G. GT UNKNOWN nằm ngoài G. |
| Availability, Cov | `monitoring_availability` = M / toàn bộ khung đầu vào evaluator. `valid_coverage` (Cov) = B/G = 1 − U. |
| Acc B | `accuracy_on_covered` = (TP + TN)/B, chỉ xét các quyết định nhị phân. |
| Acc G | `accuracy_penalizing_unknown` = (TP + TN)/G = Acc B × Cov trước làm tròn. Mỗi dự đoán UNKNOWN trên GT đã biết đều mất điểm. |
| P, R B, R G | Precision CLOSED = TP/(TP + FP). Recall CLOSED trên B = TP/(TP + FN), trên G = TP/(TP + FN + Uc). |
| MF B, MF G | Macro F1 = (F1 CLOSED + F1 OPEN)/2. MF B dùng mẫu đã dự đoán. Với MF G, cộng Uc vào mẫu số của recall CLOSED và Uo vào mẫu số của recall OPEN, giữ precision, tính lại hai F1. |
| FPR B | FP/(TN + FP) trên OPEN đã dự đoán. Nếu xét tất cả OPEN có nhãn thì chia cho TN + FP + Uo. |

**Nguồn · CONFIGURED, phép kiểm tra lại là DERIVED · `424d45a`.** [compute_comprehensive_frame_metrics](../../src/evaluation/run_locked_rgb_evaluation.py) và [metric_definitions](../../configs/eye_recognition_freeze.json). Các bảng dùng tỉ lệ 0–1 trừ khi có dấu %. Nhãn dương là CLOSED.

### 9.3. Locked Test — từ tổng khung đến khung có quyết định

Trong phép đo đã lưu, EAR C1 và Hybrid H3a + C1 bỏ qua phần đang hiệu chuẩn, kể cả khung chốt. SVM R0 thuần không cần C1 và được chấm ngay từ đầu. Đó là lý do mẫu số khác nhau. Engine desktop hiện tại có thể bắt đầu bước thời gian ngay khung chốt. Không dùng kết quả chạy desktop thay số của evaluator.

| Tập · cách | Tổng khung | M | GT không rõ trong M | G | Availability | C1 đạt / video | Trung vị C1 | Phút giám sát |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EB8 · EAR, Hybrid | 29.769 | 29.289 | 869 | 28.420 | 98,39% | 4/4 | 3,89 s | 16,29 |
| EB8 · SVM | 29.769 | 29.769 | 1.017 | 28.752 | 100% | — | — | 16,55 |
| NIT · EAR, Hybrid | 29.340 | 27.038 | 10.867 | 16.171 | 92,15% | 18/19 | 3,36 s | 18,03 |
| NIT · SVM | 29.340 | 29.340 | 11.810 | 17.530 | 100% | — | — | 19,55 |

**Nguồn · MEASURED / DERIVED · Locked Test · `424d45a`.** [locked_rgb_evaluation.json](../../artifacts/evaluation/locked_rgb_evaluation.json) → `methods[].frame_metrics`, `cal_ok_videos`, `cal_dur_median_s`, `monitoring_availability`, `monitored_minutes`. M = `gt_known_frames + gt_unknown_frames`. Tổng khung lấy từ M của SVM không bỏ phần đầu. Phút tính bằng tổng (mốc cuối − mốc chốt hoặc đầu)/60 trên từng tệp.

**Đối chiếu.** 29.627 ở EB8 là số dòng `.tag`, khác 29.769 khung đầu vào. C1 bỏ 480 khung EB8, trong đó 332 khung GT rõ. Ở NIT hai số tương ứng là 2.302 và 1.359. Tệp `nit_s19_3131` đạt tỉ lệ hợp lệ thấp 0,59, dùng dự phòng ở 10 s và vẫn có trong thống kê. Không ghép các số SVM tính lại trên khung chung trong biên bản hậu kiểm với các bảng gốc này.

| Tập · cách | TP | FP | TN | FN | Uc | Uo | G | B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EB8 · EAR | 694 | 1.028 | 26.695 | 3 | 0 | 0 | 28.420 | 28.420 |
| EB8 · SVM | 676 | 1.156 | 23.786 | 4 | 28 | 3.102 | 28.752 | 25.622 |
| EB8 · Hybrid | 690 | 573 | 26.935 | 3 | 4 | 215 | 28.420 | 28.201 |
| NIT · EAR | 4.124 | 1.076 | 10.787 | 103 | 7 | 74 | 16.171 | 16.090 |
| NIT · SVM | 3.410 | 918 | 8.519 | 192 | 740 | 3.751 | 17.530 | 13.039 |
| NIT · Hybrid | 4.034 | 443 | 11.139 | 130 | 70 | 355 | 16.171 | 15.746 |

**Nguồn · MEASURED · Locked Test · `424d45a`.** [locked_rgb_evaluation.json](../../artifacts/evaluation/locked_rgb_evaluation.json) → `eyeblink8_locked_test` và `nitymed_fl3d_heldout_test` → `methods[].frame_metrics.confusion_matrix`, `gt_known_frames`, `covered_frames`. Đối chiếu [locked_rgb_summary.csv](../../artifacts/evaluation/locked_rgb_summary.csv).

| Tập · cách | Cov | U | Acc B | Acc G | P | R B | R G | MF B | MF G | FPR B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EB8 · EAR | 1,0000 | 0,0000 | 0,9637 | 0,9637 | 0,4030 | 0,9957 | 0,9957 | 0,7774 | 0,7774 | 0,0371 |
| EB8 · SVM | 0,8911 | 0,1089 | 0,9547 | 0,8508 | 0,3690 | 0,9941 | 0,9548 | 0,7572 | 0,7250 | 0,0463 |
| EB8 · Hybrid | 0,9923 | 0,0077 | 0,9796 | 0,9720 | 0,5463 | 0,9957 | 0,9900 | 0,8475 | 0,8448 | 0,0208 |
| NIT · EAR | 0,9950 | 0,0050 | 0,9267 | 0,9221 | 0,7931 | 0,9756 | 0,9740 | 0,9116 | 0,9097 | 0,0907 |
| NIT · SVM | 0,7438 | 0,2562 | 0,9149 | 0,6805 | 0,7879 | 0,9467 | 0,7854 | 0,8994 | 0,7823 | 0,0973 |
| NIT · Hybrid | 0,9737 | 0,0263 | 0,9636 | 0,9383 | 0,9010 | 0,9688 | 0,9528 | 0,9543 | 0,9431 | 0,0382 |

**Nguồn · MEASURED · Locked Test · `424d45a`.** [locked_rgb_summary.csv](../../artifacts/evaluation/locked_rgb_summary.csv) → `valid_coverage` đến `open_fpr_on_covered`. Kiểm tra DERIVED bằng các số đếm ngay trên và công thức mục 9.2.

- **EB8 Hybrid** có 27.625 khung đúng. Chia cho 28.201 được **97,96%**, chia cho 28.420 được **97,20%**. Precision CLOSED chỉ 54,63% vì có 573 FP so với 690 TP, trong khi có đến 26.935 TN. Accuracy cao chưa đủ để kết luận phân loại mắt nhắm tốt.
- **NIT Hybrid** có 15.173 khung đúng. Chia cho 15.746 được **96,36%**, chia cho 16.171 được **93,83%**. 425 dự đoán UNKNOWN gồm 70 trên mắt nhắm và 355 trên mắt mở. SVM thuần đạt 91,49% trên B nhưng chỉ 68,05% trên G do bỏ ngỏ 25,62% khung GT rõ.

### 9.4. Locked Test — kết quả sự kiện

**Chớp mắt EB8.** Mỗi dự đoán chớp kết thúc ở khung ghi nhận chớp, độ dài lấy từ bộ đếm khung trước với sàn 0,025 s. Ghép một–một tham lam, ưu tiên phần giao lớn, dung sai 0,15 s giữa hai khoảng. Trường hợp hòa xét độ lệch tâm rồi độ lệch đầu. Tính trên toàn bộ 186 lần chớp, kể cả phần hiệu chuẩn.

| Cách | Dự đoán | Khớp / GT | Bỏ sót | Precision | Recall | F1 | Recall chớp đầy đủ | L1+ (số đợt / tần suất mỗi phút) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EAR C1 | 177 | 168/186 | 18 | 0,9492 | 0,9032 | 0,9256 | 166/183 | 6 / 0,3684 |
| SVM R0 | 124 | 57/186 | 129 | 0,4597 | 0,3065 | 0,3677 | 57/183 | 4 / 0,2417 |
| Hybrid H3a + C1 | 178 | 168/186 | 18 | 0,9438 | 0,9032 | 0,9231 | 166/183 | 3 / 0,1842 |

**Nguồn · MEASURED · Eyeblink8 Locked Test · `424d45a`.** [JSON gốc](../../artifacts/evaluation/locked_rgb_evaluation.json) → `eyeblink8_locked_test.methods[].blink_metrics`, `false_l1_total`, `fa_per_min`. Bỏ sót = GT − khớp (DERIVED). [match_events](../../src/evaluation/rgb_eval.py) và [evaluate_method_on_eyeblink8](../../src/evaluation/run_locked_rgb_evaluation.py).

Cột cuối ghi **số đợt và tần suất mỗi phút**. EB8 không có GT nhắm kéo dài, evaluator quy mọi đợt L1+ là báo sai theo giao thức này. Trường CSV dùng chung tên `confirmed_open_fa`, nhưng EB8 không xác nhận ngữ cảnh OPEN từng đợt theo cách của NIT. Recall nhắm kéo dài ở EB8 và F1 chớp ở NIT đều **NOT_COVERED**.

**Nhắm mắt kéo dài NIT.** Dùng toàn bộ 70 đợt GT, kể cả đợt trùng hiệu chuẩn. Khoảng dự đoán đi từ khung đầu có L1+ đến khung cuối còn L1+ trong cùng đợt. Đợt chưa kết thúc nếu mắt mới hồi phục ngắn. Ghép một–một ưu tiên giao dài nhất, nếu không giao vẫn có thể ghép khi khoảng cách ≤ 0,50 s. Mỗi mốc L2/L3 chỉ tính đúng nếu GT đủ dài và đợt khớp từng đạt cấp tương ứng. Các tập 32 và 2 là tập con của 70.

| Cách | Đúng ≥ L1 / 70 | Bỏ sót | Recall L1 | L2, GT ≥ 2 s | L3, GT ≥ 4 s | Trễ phát hiện median / p95 (s) | Trễ phục hồi median / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAR C1 | 66/70 | 4 | 0,9429 | 28/32 | 1/2 | 1,160 / 1,440 | 0 / 0,750 |
| SVM R0 | 38/70 | 32 | 0,5429 | 13/32 | 1/2 | 1,280 / 3,170 | 0,120 / 1,750 |
| Hybrid H3a + C1 | 64/70 | 6 | 0,9143 | 27/32 | 1/2 | 1,200 / 1,616 | 0 / 0,628 |

**Nguồn · MEASURED · NITYMED + FL3D held-out Test · `424d45a`.** [JSON gốc](../../artifacts/evaluation/locked_rgb_evaluation.json) → `nitymed_fl3d_heldout_test.methods[].prolonged_metrics`, [match_prolonged_episodes_with_tiers](../../src/evaluation/run_locked_rgb_evaluation.py).

Độ trễ chỉ trên đợt khớp. Phát hiện = đầu dự đoán − đầu GT. Phục hồi = max(0, cuối dự đoán − cuối GT). Trung vị 0 chỉ cho biết ít nhất một nửa các đợt khớp đã hết khung báo trước hoặc ngay cuối GT, không đo thời gian ổn định 0,5 s hay âm thanh vật lý. **p90 Locked NOT_VERIFIED** vì JSON chỉ lưu median và p95, thiếu dãy trễ gốc. Không thay p90 bằng p95. Hai đợt đủ dài để chấm L3 là quá ít để kết luận ổn định.

| Cách | Không khớp | Xác nhận sai trên OPEN | Sai OPEN/phút | Trong ngữ cảnh ngáp | Không đủ nhãn | Tổng không khớp/phút |
|---|---:|---:|---:|---:|---:|---:|
| EAR C1 | 35 | 13 | 0,7212 | 14 | 8 | 1,9417 |
| SVM R0 | 12 | 2 | 0,1023 | 7 | 3 | 0,6139 |
| Hybrid H3a + C1 | 24 | 5 | 0,2774 | 12 | 7 | 1,3315 |

**Nguồn · MEASURED · NITYMED + FL3D held-out Test · `424d45a`.** [JSON gốc](../../artifacts/evaluation/locked_rgb_evaluation.json) → `false_alarm_metrics`, `monitored_minutes`, `failure_cases` và [locked_rgb_per_subject.csv](../../artifacts/evaluation/locked_rgb_per_subject.csv). Tần suất = số đợt / tổng phút giám sát chưa làm tròn, không dùng riêng phút mắt mở.

Trong đợt không ghép được, nếu số khung cảnh báo khi ngáp > 0 và ≥ số khung OPEN thì xếp ngáp. Nếu không và có khung OPEN thì xếp sai OPEN. Còn lại thiếu nhãn. Vì vậy **24 đợt không khớp không thể gọi thành 24 báo sai đã xác nhận**. Không báo cáo Precision sự kiện như khi mọi âm tính đều có nhãn chắc chắn.

**Đánh đổi.** So với EAR C1 trên cùng phần giám sát NIT, Hybrid giảm 8 báo sai OPEN (13 → 5) và phát hiện ít hơn 2 đợt (66 → 64). Trong 6 đợt Hybrid bỏ sót, một đợt ở `nit_s15_3089` bắt đầu trong hiệu chuẩn. `NIT_S18` có 3/5 báo sai OPEN của Hybrid. `NIT_S19` không có GT CLOSED, evaluator quy F1 CLOSED bằng 0 khi thiếu mẫu. Không suy diễn hiệu quả từng người từ trung bình chung.

### 9.5. Dev ban ngày — Eyeblink8 và Talking Face

So sánh ba phương pháp trong cùng lượt chọn Hybrid trước khi có C1. Cả ba cùng bỏ đoạn hiệu chuẩn A3. Sau hiệu chuẩn có 46.037 khung, 1.472 GT không xác định, còn 44.565 GT nhị phân. Thời gian được chấm 26,44 phút. Ở đây F1 chớp dùng 283 sự kiện có đầu từ sau hiệu chuẩn, 265 chớp đầy đủ.

| Cách | G | B | U (n) | Cov | U | Acc B | Acc G | P | R B | MF B | F1 chớp | L1+ | /phút |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EAR A3 | 44.565 | 44.564 | 1 | 1,0000 | 0,0000 | 0,9743 | 0,9743 | 0,5088 | 0,9941 | 0,8298 | 0,8922 | 15 | 0,5674 |
| SVM R0 | 44.565 | 43.586 | 979 | 0,9780 | 0,0220 | 0,9869 | 0,9653 | 0,6709 | 0,9287 | 0,8861 | 0,4579 | 1 | 0,0378 |
| H3a | 44.565 | 44.331 | 234 | 0,9947 | 0,0053 | 0,9929 | 0,9877 | 0,7994 | 0,9796 | 0,9384 | 0,8964 | 2 | 0,0757 |

**Nguồn · MEASURED · Dev EB8 + TF · `7d8afb1`.** [hybrid_dev_experiments.json](../../artifacts/evaluation/hybrid_dev_experiments.json) → `candidates`, ba dòng `H0_ear_a3`, `H1_svm_r0`, `H3a_borderline_d75_m25`, [run_hybrid_dev_experiments.py](../../src/evaluation/run_hybrid_dev_experiments.py). MF B ở lượt này tính từ các F1 lớp đã làm tròn trong [compute_frame_classification_metrics](../../src/evaluation/rgb_eval.py). Dù Cov hiện 1,0000, EAR vẫn có 1 khung UNKNOWN trên 44.565 khung.

| Talking Face riêng, Dev `tf_s1_talking` | Cov | U | MF B | R B | Chớp dự đoán / GT | F1 chớp | Đợt L1+ |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAR A3 | 1,0000 | 0 | 0,9171 | 1,0000 | 56/61 | 0,9572 | 1 |
| SVM R0 | 0,9920 | 0,0080 | 0,8822 | 1,0000 | 50/61 | 0,6667 | 1 |
| H3a | 1,0000 | 0 | 0,9183 | 1,0000 | 56/61 | 0,9572 | 1 |

**Nguồn · MEASURED · TF Dev, một người · `7d8afb1`.** [hybrid_dev_experiments.json](../../artifacts/evaluation/hybrid_dev_experiments.json) → `candidates[].per_video`, `session_id=tf_s1_talking`. Cột chớp so sánh hai số đếm, không phải tỉ lệ khớp. Lượt này không lưu ma trận riêng từng video để tính Acc G cho TF. Không gán số của cả năm video cho một mình TF.

### 9.6. Dev ban đêm — NITYMED + FL3D

Cùng phần đánh giá lịch sử 26,28 phút sau hiệu chuẩn A3 cho ba cách. 39.414 khung, trong đó 10.472 GT không rõ. Mẫu số SVM ở lượt Dev này khác cách chấm SVM ở Locked Test.

| Cách | G | B | U (n) | Cov | U | Acc B | Acc G | P | R B | R G | MF B | MF G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EAR A3 | 28.942 | 28.721 | 221 | 0,9924 | 0,0076 | 0,9293 | 0,9222 | 0,6939 | 0,9763 | 0,9683 | 0,8839 | 0,8806 |
| SVM R0 | 28.942 | 21.720 | 7.222 | 0,7505 | 0,2495 | 0,8574 | 0,6434 | 0,5617 | 0,9328 | 0,8068 | 0,8037 | 0,7088 |
| H3a | 28.942 | 28.241 | 701 | 0,9758 | 0,0242 | 0,9596 | 0,9364 | 0,8133 | 0,9613 | 0,9381 | 0,9284 | 0,9174 |

**Nguồn · MEASURED · NIT Dev · `4aad35b`.** [supplementary_robustness_dev.json](../../artifacts/evaluation/supplementary_robustness_dev.json) → `nitymed_fl3d_dev_real_night_rgb[].frame_metrics`. **DERIVED** cho U (n), Acc B và Acc G từ ma trận theo mục 9.2.

| Cách | Khớp / GT | Bỏ sót | Recall | Không khớp | Không khớp/phút | Phát hiện median / p90 (s) | Phục hồi median / p90 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EAR A3 | 60/64 | 4 | 0,9375 | 46 | 1,7506 | 1,160 / 1,200 | 0 / 0,244 |
| SVM R0 | 49/64 | 15 | 0,7656 | 22 | 0,8373 | 1,200 / 1,416 | 0,160 / 1,736 |
| H3a | 58/64 | 6 | 0,9062 | 29 | 1,1037 | 1,160 / 1,240 | 0 / 0,240 |

**Nguồn · MEASURED · NIT Dev · `4aad35b`.** [supplementary_robustness_dev.json](../../artifacts/evaluation/supplementary_robustness_dev.json) → `prolonged_closure_events`, [match_prolonged_alerts và evaluate_method_on_nitymed](../../src/evaluation/run_supplementary_robustness.py). Công thức trễ như mục 9.4. Giao thức cũ lọc sự kiện theo `end ≥ cal_end + 0.5`, đã lưu 64 GT. `unmatched_false_alarms` đếm toàn bộ đợt không khớp, chưa tách ngáp và thiếu nhãn.

### 9.7. Dev khi chốt C1 và các khác biệt lịch sử

Cố định H3a, so sánh C0–C3 ở giai đoạn hiệu chuẩn. Hai dòng sau chỉ mô tả **ứng viên C1 được đóng băng**. Các thử nghiệm Dev có vai trò chọn phương pháp.

| Tập | G | B | U (n) | Cov | U | Acc B | Acc G | P | R B | R G | MF B | MF G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EB8 + TF | 44.564 | 44.330 | 234 | 0,9947 | 0,0053 | 0,9929 | 0,9877 | 0,7994 | 0,9796 | 0,9713 | 0,9384 | 0,9354 |
| NIT | 28.767 | 28.062 | 705 | 0,9755 | 0,0245 | 0,9560 | 0,9326 | 0,7945 | 0,9685 | 0,9464 | 0,9231 | 0,9124 |

**Nguồn · MEASURED · Dev · `dd81d0f`.** [calibration_dev_experiments.json](../../artifacts/evaluation/calibration_dev_experiments.json) → `results[candidate=C1_geom_closure_reset_rel]` → `eyeblink8_tf_dev`, `nitymed_fl3d_dev`. **DERIVED** cho U (n) và hai Accuracy theo mục 9.2. [eval_candidate_cross_dataset](../../src/evaluation/run_calibration_dev_experiments.py) mô tả cách chấm.

- Ban ngày, C1 đạt 5/5 video, trung vị 3,18 s, availability 98,82%, F1 chớp 0,8964, 2 đợt L1+ (0,0757/phút). G giảm từ 44.565 xuống 44.564 so với phép so sánh A3. Ma trận giảm một TN, không dùng chung mẫu số dù một số tỉ lệ làm tròn trùng nhau.
- Ban đêm, C1 đạt 24/25 video, trung vị 3,16 s, availability 94,69%. Trên mẫu số **cố định** 64 sự kiện, C0 đạt 58/64 và 10 sai OPEN, C1 đạt 61/64 (0,9531), bỏ sót 3 và 11 sai OPEN (0,4207/phút). C1 có 8 cảnh báo khi ngáp, 11 thiếu nhãn, tổng 30 không khớp. Trễ phát hiện/phục hồi trung vị 1,16/0 s. Các giá trị p90 mục 9.6 thuộc lượt trước C1. Bộ chấm C1 loại cảnh báo gần bất kỳ GT nào trước khi phân ngữ cảnh, trong khi Locked phân loại sau ghép một–một.
- **Video 03** có 13 GT. Số **12/12** ở ghi chú cũ chỉ tính sau hiệu chuẩn. `per_video[nit_s09_2793]` của C1 ghi `p_tp=12, p_gt=13`. Khoảng 2,32–4,16 s nằm trong 10 s đầu hiệu chuẩn. Báo cáo toàn video dùng **12/13**.
- **Lượt A3 cũ.** [external_rgb_dev_experiments.json](../../artifacts/evaluation/external_rgb_dev_experiments.json) ở `5da9713` ghi A3 có 1.137 FP, 42.241 TN và MF B 0,8299. [Lượt so sánh H0](../../artifacts/evaluation/hybrid_dev_experiments.json) ở `7d8afb1` có 1.138 FP, 42.240 TN, MF B 0,8298. G giống nhau nhưng một phân loại OPEN khác, không chỉ do làm tròn. Chưa xác định chắc khung nào từ các bảng tổng hợp.
- **Locked.** [Biên bản cũ](../evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md) ghi C1 NIT trung vị 3,20 s và 165 khung `sticky` EB8 Hybrid. [JSON](../../artifacts/evaluation/locked_rgb_evaluation.json) và [CSV](../../artifacts/evaluation/locked_rgb_summary.csv) ghi 3,36 s. JSON ghi `sticky_closed_frames=283` (= 73 + 1 + 0 + 209). Đây là khung GT OPEN bị gọi CLOSED với O ≥ 0,6 s, không phải số sự kiện. Ưu tiên kết quả máy lưu, không đưa 165 vào phân tích. Các cột Acc viết gọn ở [PROGRESS](../../PROGRESS.md) của DMS-EVAL-01 là Acc B. Mã `LOCKED_PENDING_PROJECT_LEAD_APPROVAL` trong [manifest mắt](../../configs/eye_recognition_freeze.json) phản ánh thời điểm đóng băng `dd81d0f` trước khi có kết quả ở `424d45a`.

### 9.8. Simuletic — dữ liệu mô phỏng riêng

Sáu chuỗi, 168 khung, khoảng cách mẫu xấp xỉ 0,209 s. Có 143 GT nhị phân và 25 GT chưa xác định. Dùng ngưỡng mặc định 0,23 vì một số chuỗi bắt đầu khi mắt đã nhắm. Không cộng vào Dev hoặc Test người thật, không dùng để kết luận độ trễ hay khả năng khái quát trên tài xế.

| Cách | G | B | U (n) | Cov | U | Acc B | Acc G | P | R B | R G | MF B | MF G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EAR A3 | 143 | 138 | 5 | 0,9650 | 0,0350 | 0,9928 | 0,9580 | 0,9898 | 1,0000 | 0,9510 | 0,9913 | 0,9788 |
| SVM R0 | 143 | 131 | 12 | 0,9161 | 0,0839 | 0,9847 | 0,9021 | 1,0000 | 0,9778 | 0,8627 | 0,9825 | 0,9513 |
| H3a | 143 | 138 | 5 | 0,9650 | 0,0350 | 1,0000 | 0,9650 | 1,0000 | 1,0000 | 0,9510 | 1,0000 | 0,9874 |

**Nguồn · MEASURED trên dữ liệu mô phỏng · `4aad35b`.** [supplementary_robustness_dev.json](../../artifacts/evaluation/supplementary_robustness_dev.json) → `simuletic_synthetic_rgb.results` và [evaluate_simuletic_synthetic](../../src/evaluation/run_supplementary_robustness.py). **DERIVED** cho U (n), Acc B và Acc G theo mục 9.2. Hybrid đúng 138/138 khung đã quyết định, vẫn có 5 UNKNOWN trên 143 GT rõ.

<a id="aflw"></a>

## 10. Sai số góc đầu trên AFLW2000-3D

AFLW2000-3D (Zhu và cộng sự, CVPR 2016) có 2.000 ảnh. Đọc `Pose_Para` từ tệp `.mat` và đổi radian sang độ. Loại 31 ảnh có ít nhất một góc GT ngoài ±99°. Còn 1.969 ảnh đủ điều kiện, trộn chỉ số ảnh với seed 42, chia 60/40 thành 1.181 Dev và 788 Test. Đây là **chia theo ảnh**. Tính độc lập theo danh tính **NOT_VERIFIED**.

Dùng Face Landmarker chế độ IMAGE cho bài đo ảnh tĩnh. Với mỗi trục, `MAE = Σ |góc dự đoán − góc GT| / số ảnh dự đoán hợp lệ`. MAE chung là trung bình ba MAE chưa làm tròn. Coverage = số dự đoán hợp lệ / số ảnh trong chính miền đang xét. Miền ±35° yêu cầu **đồng thời cả ba** góc GT trong khoảng này. Miền hẹp là tập con, không cộng thêm vào tổng mẫu.

| Tập | Phương pháp | Miền GT | Hợp lệ / tổng | Coverage | Yaw (°) | Pitch (°) | Roll (°) | MAE chung (°) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Dev | A · ma trận | ±99° | 1.042/1.181 | 88,23% | 3,789 | 6,918 | 4,155 | 4,954 |
| Dev | A · ma trận | ±35° | 793/796 | 99,62% | 2,684 | 4,493 | 2,057 | 3,078 |
| Dev | B · solvePnP đã sửa | ±99° | 1.042/1.181 | 88,23% | 5,626 | 20,778 | 20,880 | 15,762 |
| Dev | B · solvePnP đã sửa | ±35° | 793/796 | 99,62% | 5,396 | 19,916 | 17,191 | 14,168 |
| Test | A · ma trận | ±99° | 707/788 | 89,72% | 4,128 | 7,093 | 4,494 | 5,238 |
| Test | A · ma trận | ±35° | 521/527 | 98,86% | 2,808 | 4,642 | 2,319 | 3,256 |
| Test | B · solvePnP đã sửa | ±99° | 707/788 | 89,72% | 5,930 | 20,409 | 21,944 | 16,094 |
| Test | B · solvePnP đã sửa | ±35° | 521/527 | 98,86% | 5,367 | 19,567 | 17,187 | 14,040 |

**Nguồn · MEASURED · AFLW2000-3D Dev / held-out Test · `96a5f98`.** [head_pose_evaluation.json](../../artifacts/evaluation/head_pose_evaluation.json) → `aflw2000_3d_angle_benchmark.{dev,test}`, `method_A_transform_matrix_*`, `method_B_solvepnp_fixed_*`. [run_aflw2000_benchmark và _angle_stats](../../src/evaluation/run_head_pose_dev_evaluation.py). Bộ đánh giá yêu cầu có cả landmark và ma trận trước khi xét A và B.

**Diễn giải.** A sai số thấp hơn B trên Dev và được dùng trong ứng dụng. Ở Test, MAE 3,256° chỉ áp dụng cho 521 ảnh dự đoán được trong miền hẹp. Toàn miền rộng có 81 ảnh không có dự đoán hợp lệ. Không chuyển MAE thành phần trăm phát hiện mất tập trung.

**Kiểm tra hành vi P2 trên Dev, không có GT sự kiện đầu.** Bản lưu `dev_video_temporal_stability.candidates[P2]` cùng JSON dùng góc lưu sẵn đã đổi dấu, bật nhánh thử nghiệm. EB8 + TF ghi 1 đợt/26,44 phút (0,0378/phút), NIT ghi 11 đợt/26,27 phút (0,4187/phút). Chỉ là tần suất đầu ra. Precision, Recall, F1 cảnh báo hướng đầu trên người thật **NOT_VERIFIED** do GT video tương ứng **NOT_COVERED**.

<a id="demo"></a>

## 11. Sáu video demo và nhật ký các mốc thực đo

### 11.1. Chọn đoạn để trình bày

Mở **Phân tích video** → **Chọn video** trong `data/demo_videos/`. Chọn **Phát theo thời gian thực** nếu muốn theo dõi diễn biến theo đồng hồ nguồn. Trong bài trình bày ngắn, nên dùng 01 để minh họa chớp, 02 để giải thích tích lũy và phục hồi, rồi 03 để chỉ ra giới hạn. Tất cả là bản sao **Dev**, không thay nhãn, không thuộc Test.

| Tệp cục bộ | Mã nguồn | Thời lượng danh định / mốc cuối đã đọc (s) | Mốc đã đối chiếu (s) |
|---|---|---:|---|
| `01_mat_mo_chop_mat_binh_thuong_EB8_04.avi` | `eb8_s2_vid4` | 181,80 / 181,769 | Chớp ở 7,300 và 10,667 trên đồng hồ ứng dụng. Nhãn chớp đầu ở 5,7656 trên đồng hồ bộ dữ liệu. |
| `02_nham_mat_keo_dai_cui_dau_P1043115.mp4` | `nit_s17_3115` | 122,20 / 122,160 | GT nhắm 4,32–7,36. L2 tại 6,24, pitch tương đối −31,91° theo P2. |
| `03_canh_bao_tang_cap_P1042793.mp4` | `nit_s09_2793` | 125,80 / 125,760 | GT nhắm 27,16–30,52. L3 ở bốn khung 759–762, từ 30,36 đến 30,48. |
| `04_ngap_ban_dem_P1043120.mp4` | `nit_s17_3120` | 16,72 / 16,680 | GT ngáp 1,20–4,12, 6,96–9,16 và 12,76–14,40. Lượt Dev cũ có 0 đợt mắt. |
| `05_deo_kinh_khi_ngap_P1043080.mp4` | `nit_s13_3080` | 22,00 / 21,960 | Có kính, GT ngáp 3,56–6,84 và 10,44–13,44. Không có L1 trong 14 s đầu. |
| `06_quay_dau_anh_sang_yeu_P1042777.mp4` | `nit_s07_2777` | 124,72 / 124,680 | GT nhắm 11,52–14,16. Hướng trái do P2 ước lượng từ 63,76, về thẳng 66,08. Không có GT góc đầu. |

**Nguồn · Dev · `3567f7e`.** [videos.json](../../artifacts/evaluation/demo_01/videos.json) → `copies[].source`, `sha256`, `previous_run.last_sec`, [handover_dev.json](../../artifacts/evaluation/handover_dev.json) → `videos[].last_sec` (MEASURED). Thời lượng danh định **DERIVED** bằng `CAP_PROP_FRAME_COUNT / CAP_PROP_FPS` đọc trên sáu bản sao, lần lượt 5.454/30, 3.055/25, 3.145/25, 418/25, 550/25, 3.118/25. Tổng 593,24 s. Riêng AVI 01 chỉ giải mã được 5.405 khung trong lượt QA. Không dùng số khung trong header làm số khung đã suy luận.

**Nhãn và bản quyền.** 01 là `26122013_230654_cam.avi` thuộc Eyeblink8, Drutarovsky & Fogelton, bản [Blinking Matters](https://www.blinkingmatters.com/research) GPL-3.0. 02–06 thuộc [NITYMED HDTV720](https://www.kaggle.com/datasets/nikospetrellis/nitymed) của Nikos Petrellis, CC BY-ND 4.0. Nhãn [FL3D](https://www.kaggle.com/datasets/matjazmuc/frame-level-driver-drowsiness-detection-fl3d) của Matjaz Muc, CC BY-SA 4.0. Xem [README bộ demo](../../data/demo_videos/README.md). Sáu SHA-256 khớp danh sách, video ở ngoài Git. Mốc GT đối chiếu `gt_blinks_all`, `gt_prolonged`, `gt_yawning` và `rows[fid].gt` trong dữ liệu cục bộ `data/external_rgb/cache/` hoặc `cache_fl3d/`, tệp `<id>_db0c26d84066_v1.json` của bộ đọc ở mục 9.1.

### 11.2. Phương pháp đo bổ sung

**MEASURED · Dev · `3567f7e`.** Chạy một lượt cho mỗi đoạn từ khung 0, không tua qua khâu hiệu chuẩn, không thay tốc độ timestamp. Với 01, 02, 03, 05, 06 lần lượt xử lý **340, 251, 826, 351, 1.701** khung đến 13, 10, 33, 14, 68 s. 04 đã có đủ nhãn và kết quả cũ nên không đo lại. Năm đoạn dùng SVM đã đóng băng, Hybrid + C1, không GUI, không loa. Chỉ 06 bật R05. Lưu giá trị trả về từng khung, trích các chuyển tiếp ở dưới. Không dùng tần suất lấy mẫu CSV mặc định để suy ra đầu sự kiện.

**Dấu vết tại máy lập báo cáo.** Lệnh đo `.\.venv\Scripts\python.exe logs/evidence_01/read_dev.py` tạo `logs/evidence_01/clip{1,2,3,5,6}.csv` (ngoài Git, chỉ các giá trị theo khung). Các bảng sau giữ lại mốc cần trích dẫn. Kiểm tra độc lập nhãn gốc `.tag`/`.txt` và `fl3d/classification_frames/<tên video gốc>/annotations_final.json` theo hai registry trong mục 9.1. Các mốc GT làm tròn đến bốn chữ số thập phân khi cần.

Để đối chiếu, dùng [VideoSource.read](../../src/video_source.py) và [MonitoringEngine.process_frame](../../src/monitoring_engine.py) theo trình tự sau. `fid` là chỉ số **từ 0** của `FramePacket`. Mốc s thuộc thời gian nguồn, không phải đồng hồ chạy chương trình.

```text
cfg = BaselineConfig.load("configs/baseline_config.json")
cfg.enable_audio = False
cfg.enable_head_pose_warning = (số video == 6)
Mỗi tệp mở một VideoSource và một MonitoringEngine mới
    MonitoringEngine(config=cfg, mode="hybrid", compare_mode=True, run_calibration=True)
Đọc tuần tự các packet p có p.timestamp_sec ≤ giới hạn của đoạn
    out = engine.process_frame(p.frame, p.timestamp_sec, p.timestamp_ms)
    Ghi p.frame_index, p.timestamp_sec, out.snapshot, out.head_snapshot,
        out.arbitrated_alert và mốc out.calibration_just_finished
Đóng nguồn và engine sau mỗi đoạn
```

### 11.3. Chuyển trạng thái ghi được

**01 · Mắt mở và chớp.** C1 chốt ở 6,500 s, T = 0,1807. File `.txt` của EB8 và đồng hồ video trên OpenCV **khác gốc và nhịp**, phải nối theo fid. Chớp GT đầu 5,7656–6,0382 s gồm fid 168–176. Ứng dụng đọc fid 168 lúc 7,300 s. Trừ trực tiếp hai đồng hồ sẽ tạo ra độ trễ giả.

| 01 · chớp | GT bắt đầu có cả hai mắt CLOSED, fid / s nhãn | Hybrid CLOSED, fid / s nguồn | Hybrid OPEN lại lần đầu, fid / s nguồn | EAR ghi chớp, fid / s nguồn | Mức mắt |
|---|---|---|---|---|---|
| 1 | 168 / 5,7656 | 168 / 7,300 | 174 / 7,500 | 175 / 7,533 | 0 |
| 2 | 269 / 9,1415 | 269 / 10,667 | 273 / 10,800 | 275 / 10,867 | 0 |

**Nguồn · MEASURED · EB8 Dev `eb8_s2_vid4`.** `26122013_230654_cam.tag` và `.txt` theo [registry](../../src/evaluation/external_rgb_adapter.py), trích nhật ký mục 11.2 → `eye_state`, `ear_eye_state`, `event=blink_detected`. Chớp thứ hai có chuyển tiếp từ fid 268, sau lần OPEN đầu có UNKNOWN ở fid 274. Hai mốc đầu CLOSED trùng chỉ số khung, chưa chứng minh độ trễ vật lý bằng 0.

**02 và 03 · Tăng cấp và mở mắt trở lại.** Mỗi ô ghi **giây nguồn (fid)**. FL3D dùng 25 khung/s, khung cuối của khoảng GT là cận phải loại trừ.

| Mốc | 02 · `nit_s17_3115` | 03 · `nit_s09_2793` |
|---|---|---|
| Chốt C1 | 3,16 (79), T = 0,2264 | 10,00 (250), T dự phòng = 0,2300 |
| GT CLOSED → OPEN | 4,32 (108) → 7,36 (184) | 27,16 (679) → 30,52 (763) |
| Hybrid CLOSED đầu chuỗi | 4,28 (107), E = 0,04 | 26,40 (660), E = 0,04 |
| L1 | 5,44 (136), E = 1,20 | 27,60 (690), E = 1,24 |
| L2 | 6,24 (156), E = 2,00 | 28,36 (709), E = 2,00 |
| L3 | Không đạt | 30,36 (759), E = 4,00 |
| Khung báo cuối | 7,32 (183), L2 | 30,48 (762), L3 |
| OPEN và ngắt yêu cầu mắt | 7,36 (184), E = 3,00, O = 3,08 | 30,52 (763), E = 4,04, O = 4,12 |
| `eye_recovery_confirmed` | 7,84 (196), S = 0,52 | 31,00 (775), S = 0,52 |

**Nguồn · MEASURED · NIT Dev, đoạn 02 và 03 · `3567f7e`.** [Bản sao và SHA-256](../../artifacts/evaluation/demo_01/videos.json), GT FL3D `gt_prolonged`, `rows[fid]` và trích nhật ký mục 11.2 → `alert_level`, `closure_evidence_sec`, `observed_closed_sec`, `stable_open_sec`, `active_source`, `event`. Mức 0 tại khung OPEN có nghĩa là đã ngắt yêu cầu logic.

- **02 · DERIVED.** Chênh mốc CLOSED − đầu GT = −0,04 s. Fid 107 thực ra có GT UNKNOWN nên chưa xác định độ trễ nhận biết mí mắt chính xác. Từ CLOSED đến L1 là 5,44 − 4,28 = 1,16 s. Trễ sự kiện tính từ GT là 5,44 − 4,32 = **1,12 s**. Khung đầu đóng đã cộng 0,04 s. Mở lại tới xác nhận dài 0,48 s theo chênh hai timestamp vì S tính cả khung mở đầu.
- **03 · DERIVED.** Sau một lần reset, C1 có 62 mẫu và tỉ lệ hợp lệ 0,4306, thấp hơn 0,60. Từ 26,40 đến 27,12 s có **19 khung GT OPEN đã bị gọi CLOSED**. Chênh mốc là −0,76 s, bằng chứng đã lên 0,80 s ở đầu GT. L1 sau CLOSED 1,20 s nhưng chỉ cách đầu GT **0,44 s**. GT dài 3,36 s trong khi L3 xuất hiện. Không dùng ví dụ này để tuyên bố hệ thống nhận ra một đợt GT ≥ 4 s. Tại fid 689 giá trị E lưu đủ độ chính xác là `1.1999999999999993`, nhỏ hơn 1,2 dù màn hình có thể làm tròn thành 1,20.
- **05 · Ngáp và kính.** C1 chốt ở 3,16 s, T = 0,1760. Trong nhãn ngáp thứ ba, Hybrid CLOSED ở 11,64 s (291), OPEN ở 11,76 s (294), không L1–L3. GT mắt UNKNOWN ở các mốc này. Không xác định được đúng/sai hoặc trễ nhận biết mắt.
- **06 · Mất dấu.** C1 chốt ở 3,20 s, T = 0,2244. GT và Hybrid bắt đầu CLOSED ở 11,52 s (288), L1 ở 12,72 s (318). Mất tracking ở 13,28 s (332) đưa cấp mắt về 0 dù E còn 1,76 s. Hệ thống trả OPEN lúc 13,32 s khi GT vẫn CLOSED. GT mở ở 14,16 s, đến 15,20 s mới xác nhận hồi phục sau nhiều lần gián đoạn. Không đạt L2/L3 trong đợt này.

### 11.4. Video 06 khi bật cảnh báo hướng đầu

| Mốc s (fid) | Hướng P2, yaw tương đối | Trạng thái P2 | Nguồn và mã âm được yêu cầu |
|---|---|---|---|
| 63,76 (1594) | Trái −30,09° | Bình thường | NONE 0 |
| 65,64 (1641) | Trái −43,61° | Bình thường, tích lũy 1,92 s | EYE 1 |
| 65,72 (1643) | Trái −42,52° | Bắt đầu cảnh báo, đủ 2,00 s | EYE 1 |
| 66,00 (1650) | Trái −29,45° | Đang cảnh báo | HEAD 10 |
| 66,08 (1652) | Thẳng −25,84° | Còn 2,24 s tích lũy | HEAD 10 |
| 66,24 (1656) | Thẳng −19,35° | Hết cảnh báo | NONE 0 |
| 66,56 (1664) | Thẳng −11,67° | Xác nhận hồi phục | NONE 0 |

**Nguồn · MEASURED · `nit_s07_2777` Dev · `3567f7e`.** Trích nhật ký mục 11.2 → `head_snapshot`, `snapshot.eye_state`, `drowsiness_state`, `arbitrated_alert.active_source/audio_level`. Cơ chế trong [MonitoringEngine.process_frame](../../src/monitoring_engine.py) và mục 7.2. Không bật loa.

**WARNING.** Chín khung 1641–1649 (65,64–65,96 s) có mắt OPEN, E = 0, `drowsiness_state=NORMAL` nhưng trường nguồn cảnh báo ghi `EYE 1` do nhánh đầu cũ. Không gọi đây là đợt mắt. Không có GT tư thế để kết luận cảnh báo đầu đúng hoặc sai. Giữ mặc định R05 tắt khi trình diễn riêng nhận diện mắt.

**Năm loại thời gian.** Chênh mốc trạng thái đo CLOSED so với nhãn. Thời gian tích lũy mô tả E theo thiết kế. Độ trễ sự kiện đo L1 so với đầu GT. Chi phí mỗi khung đo bằng đồng hồ máy ở mục 12. Độ trễ từ sự kiện thực đến tiếng loa cần đồng bộ cảm biến và đo âm thực tế, hiện **NOT_VERIFIED**. Mốc trong các bảng video không thay thế phép đo cuối này.

<a id="kiem-thu"></a>

## 12. Khởi động, hiệu năng và kiểm thử phần mềm

### 12.1. Môi trường và phép đo mở camera

**MEASURED.** [Thông tin máy lưu trong benchmark ML](../../artifacts/ml/benchmark.json) → `environment` ghi Windows 11 build 26300, AMD64 Family 25 Model 68, 6 nhân vật lý / 12 luồng logic. Đối chiếu máy lập báo cáo bằng `Get-ItemProperty` tại `HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0` và `platform.platform()` thấy AMD Ryzen 5 7535HS, Windows 11 cùng build. Môi trường `.venv` hiện tại có Python 3.12.8, OpenCV 5.1.0, MediaPipe 1.3.0, NumPy 2.5.5, scikit-learn 1.10.0, scikit-image 0.26.0, PySide6 6.12.1 và sounddevice 0.5.6. Từng tệp đo lịch sử không ghi đầy đủ định danh phần cứng, phiên bản driver hay tải nền. Không suy rộng sang mọi máy hoặc camera.

**Giao thức DMS-DEMO-01.** Webcam vật lý số 0, cấu hình 640 × 480, Windows, Qt **offscreen**, Hybrid + C1, tắt âm và ghi phiên. Mỗi lượt dùng một tiến trình mới, dựng cửa sổ trước, lấy mốc 0 khi nhấn **Bắt đầu giám sát**, dừng khi hiệu chuẩn mắt chốt. Mỗi phiên chỉ mở thiết bị một lần. Hai lượt trước ở `762c758`, hai lượt sau ở `3567f7e`, giữ nguyên thứ tự. Cả bốn để OpenCV tự chọn và ghi nhận backend **MSMF**. Hai lượt sau ghi trực tiếp độ phân giải 640 × 480, hai lượt trước chỉ có cấu hình yêu cầu.

| Thời lượng từng công đoạn (ms) | Trước 1 | Trước 2 | Sau 1 | Sau 2 |
|---|---:|---:|---:|---:|
| Tạo `VideoCapture` | 6.430,17 | 5.771,26 | 617,43 | 435,79 |
| Mở cả `VideoSource`, gồm hàng trên và thương lượng thông số | 16.937,01 | 16.227,93 | 617,56 | 435,88 |
| Lần `read` đầu, gồm kiểm tra ảnh không đen | 384,15 | 232,45 | 513,74 | 247,14 |
| Tạo toàn bộ engine | 10.063,90 | 7.289,15 | 10.153,13 | 76,15 |
| Trong engine · MediaPipe Face Landmarker | 10.056,50 | 7.282,74 | 10.141,77 | 67,36 |
| Trong engine · bộ phân loại SVM | 7,24 | 6,27 | 11,12 | 8,61 |
| Hiệu chuẩn mắt, từ lúc bắt đầu xử lý khung đầu | 3.139,99 | 3.156,26 | 3.202,96 | 3.153,80 |

**Nguồn · MEASURED · `762c758` → `3567f7e`.** [artifacts/evaluation/demo_01/startup.json](../../artifacts/evaluation/demo_01/startup.json) → `before_msmf`, `after_msmf`, `capture_constructor_ms`, `video_open_ms`, `video_read_ms`, `engine_init_ms`, `landmarker_init_ms`, `svm_init_ms`, `calibration_ms`. Các dòng lồng nhau và một số công việc chạy đồng thời, không cộng tất cả.

| Mốc từ lúc nhấn nút (ms) | Trước 1 | Trước 2 | Sau 1 | Sau 2 |
|---|---:|---:|---:|---:|
| Nhận xong khung đầu | 27.385,69 | 23.750,51 | 1.131,57 | 682,99 |
| **Qt vẽ xong ảnh đầu** | **27.438,09** | **23.797,44** | **1.142,74** | **699,64** |
| Engine tạo xong, mô hình đã nạp¹ | 10.065,65 | 7.290,84 | 11.290,57 | 763,55 |
| **Bắt đầu suy luận đầu tiên** | **27.387,19** | **23.751,61** | **11.323,83** | **799,03** |
| Kết thúc xử lý khung suy luận đầu | 27.428,63 | 23.788,64 | 11.365,19 | 834,15 |
| **Chốt hiệu chuẩn mắt từ khi nhấn nút²** | **30.527,18** | **26.907,87** | **14.526,79** | **3.952,83** |
| Kết quả C1 | Đạt | Đạt | Đạt | Đạt |

**Nguồn · MEASURED, riêng ¹ và ² DERIVED.** [startup.json](../../artifacts/evaluation/demo_01/startup.json) → `first_read_done_ms`, `first_paint_ms`, `first_inference_start_ms`, `first_inference_done_ms`, `calibration_ok`. ¹ `engine_start_ms + engine_init_ms` là mốc xấp xỉ hoàn tất hàm khởi tạo, chưa đảm bảo đã có khung đầu. ² `first_inference_start_ms + calibration_ms`. Xem [measure](../../src/evaluation/measure_camera_startup.py) và [MonitoringWorker.run](../../src/ui/worker.py).

**Có thể nói khi bảo vệ.** Hai lần đo sau cho hình xem trước trên Qt sau khoảng **1,143 và 0,700 s**. Suy luận bắt đầu sau **11,324 và 0,799 s**. Hiệu chuẩn mắt hoàn tất sau **14,527 và 3,953 s**. Trước đây engine được tạo trước khi mở nguồn, riêng mở và cấu hình MSMF đã mất hơn 16 s. Sau thay đổi, worker lấy ảnh trước và tiếp tục xem trước trong khi nạp mô hình. Hai lần đã vẽ 299 và 4 hình trước suy luận. Các hình này không dùng để hiệu chuẩn. MediaPipe vẫn có một lần mất hơn 10 s.

[run.bat](../../run.bat) đặt `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` nếu chưa được đặt. [VideoSource](../../src/video_source.py) tránh đặt lại kích thước khi đã đúng. Các thay đổi được đo cùng nhau, không tách được đóng góp của từng thay đổi. Năm lượt DirectShow trong `directshow_exploration` gồm một đối chứng ban đầu vẽ sau 1.571,59 ms, ba lượt trung gian lỗi đọc và một lượt chốt C1 thất bại. Không đưa chúng vào thống kê MSMF.

**WARNING / NOT_VERIFIED.** Hai lượt mỗi điều kiện trên một webcam không bảo đảm thời gian khởi động phổ biến. `first_paint_ms` kết thúc ở `paintEvent` trên Qt offscreen, không đo photon trên màn hình. Không có cơ sở tuyên bố sẵn sàng nhận diện sau một giây hoặc đã kiểm chứng phản ứng thật của người lái.

### 12.2. Tốc độ xử lý khung đã đo

Các phép đo sau dùng **video tệp**, xử lý nhanh theo khả năng của máy. Với lượt CLI lịch sử, FPS ổn định = 1.000 / trung bình thời gian xử lý khung (ms), FPS toàn lượt = số khung / số giây đồng hồ kể cả khởi tạo. Không lấy nghịch đảo của trung vị để tính FPS trung bình.

| Hybrid H3a + C1 · DMS-EVAL-01 | Khung | FPS toàn lượt | FPS ổn định | Khung p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| EB8 640 × 480, không GUI | 300 | 63,72 | 68,27 | 14,340 / 17,033 |
| NIT 1280 × 720, không GUI | 300 | 22,36 | 51,22 | 19,005 / 23,144 |
| EB8, dựng HUD 1080p | 600 | 48,73 | 50,06 | 19,674 / 22,284 |
| NIT, dựng HUD 1080p | 3.120 | 31,32 | 34,84 | 26,565 / 41,774 |

**Nguồn · MEASURED · video RGB ngoại tuyến · `424d45a`.** [runtime_benchmark.json](../../artifacts/evaluation/runtime_benchmark.json) → `Hybrid_H3a_C1_headless`, `runtime_with_hud_*`, `stages.end_to_end_ms`, `total_frame_with_hud_ms`. [run_runtime_verification.py](../../src/evaluation/run_runtime_verification.py). Đây là lượt lịch sử của bộ xử lý và HUD OpenCV, trước giao diện PySide6.

**Desktop UI-02.** Mỗi cấu hình 180 khung đầu video Dev `26122013_223310_cam.avi` hoặc `P1042787_720.mp4`, hai kích thước cửa sổ 1366 × 768 và 1920 × 1080, chế độ cơ bản/kỹ thuật, bật overlay và R05, tắt âm và log. Bảng ghi **min–max của toàn bộ lượt có dữ liệu** trong từng nhóm. Cột p50 và p95 là khoảng các phân vị từng lượt, không gộp mẫu khung.

| Qt và giai đoạn | Nguồn | Lượt lưu | FPS hiển thị | Đọc đến vẽ p50 (ms) | Đọc đến vẽ p95 (ms) |
|---|---|---:|---:|---:|---:|
| Offscreen trước UI-02 | 480p | 12 | 26,92–35,06 | 31,60–42,20 | 35,24–54,01 |
| Offscreen trước UI-02 | 720p | 12 | 24,12–28,48 | 38,08–47,47 | 43,90–54,07 |
| Offscreen sau UI-02 | 480p | 12 | 33,66–41,17 | 24,63–29,54 | 27,16–40,46 |
| Offscreen sau UI-02 | 720p | 12 | 30,57–33,81 | 29,70–33,65 | 34,26–46,83 |
| Windows trước UI-02 | 480p | 12 | 25,27–33,30 | 34,92–45,45 | 38,09–61,13 |
| Windows trước UI-02 | 720p | 12 | 19,69–26,74 | 43,03–58,17 | 47,01–70,84 |
| Windows sau UI-02 · PARTIAL | 480p | 7 | 30,37–39,14 | 26,23–32,78 | 30,74–47,09 |
| Windows sau UI-02 · PARTIAL | 720p | 4 | 22,68–29,60 | 31,00–45,64 | 50,85–59,98 |

**Nguồn · DERIVED từ MEASURED · Dev · `762c758`.** [before_offscreen](../../artifacts/evaluation/ui_02/before_offscreen.json), [after_offscreen](../../artifacts/evaluation/ui_02/after_offscreen.json), [before_windows](../../artifacts/evaluation/ui_02/before_windows.json), [after_windows](../../artifacts/evaluation/ui_02/after_windows.json) → `scenarios[]`, `display_fps`, `end_to_end_latency_median_ms` và `end_to_end_latency_p95_ms`. [run_ui_benchmark.py](../../src/evaluation/run_ui_benchmark.py) tính FPS hiển thị từ khung vẽ đầu tới khi worker kết thúc, bỏ khung đầu khỏi tử số. Độ trễ tính từ trước đọc tới vẽ lại đồng bộ trên các khung được hiển thị.

**PARTIAL / WARNING.** Windows sau UI-02 chỉ lưu **11/24** phép đo, hoàn tất **1/3** vòng. Các lượt 720p đã lưu đều dưới 30 FPS. Không kết luận đã đạt 30 FPS ổn định, không so như hai mẫu đủ ba vòng. Thời gian từ nút Bắt đầu tới hình webcam thuộc mục 12.1, không lấy từ các lượt tệp này.

### 12.3. Hồi quy, đối chiếu và chạy dài

| Bằng chứng lịch sử | Phiên bản và kết quả | Giới hạn |
|---|---|---|
| Hồi quy cuối DEMO-01 | `3567f7e` · Qt offscreen, 180/180, 0 bỏ qua, 75,223 s | Kiểm thử phần mềm. Không tái chạy trong nhiệm vụ tài liệu. |
| Đối chiếu CLI/desktop đủ tệp ở QA | `a549c97` · 36 tệp, 88.861 khung, 0 sai khác. Trong đó 30 Dev người thật 88.007 khung và 6 tệp minh họa 854 khung | Đối chiếu đầu ra trước gộp khung hiển thị. Tệp minh họa không dùng làm GT. |
| Đối chiếu đại diện UI-02 | `762c758` · 6 đoạn Dev, 3.578 khung, 0 sai khác | Chỉ các đoạn lưu trong JSON. Không có lượt đầy đủ mới ở DEMO-01. |
| Soak QA · Qt offscreen | Video `P1042787_720.mp4`, 36 phiên, mốc cuối 1.826,42 s, 122 mẫu, danh sách lỗi rỗng | Đạt mốc quan sát 30 phút. Lượt 60 phút dừng sớm, có đối chiếu chạy song song. Bắt đầu trước các sửa đổi cuối của QA. Không chứng nhận độ bền bản DEMO-01. |
| Toàn vẹn tệp đóng băng | DEMO-01 ghi 13/13 khớp `762c758`. Kiểm tra lại khi lập báo cáo theo mục 15. | Chứng minh nội dung tệp nhất quán, không chứng minh chất lượng dự đoán. |

**Nguồn · MEASURED, tổng khung là DERIVED bằng tổng `frames`.** [demo_01/verification.json](../../artifacts/evaluation/demo_01/verification.json) → `regression`, `matched`, [handover_dev.json](../../artifacts/evaluation/handover_dev.json) → `videos`, [ui_02/dev_parity.json](../../artifacts/evaluation/ui_02/dev_parity.json) → `frames`, `mismatches`, [handover_soak.json](../../artifacts/evaluation/handover_soak.json) → `cycles`, `samples`, `errors` và [biên bản điều kiện dừng QA](../evaluation/HANDOVER_QA_01.md).

**Cách diễn giải.** Hai đường xử lý có thể cùng sai với nhãn thật. Khớp 100% giữa CLI và desktop chỉ chứng minh tính nhất quán trên dữ liệu đã so. Lệnh hồi quy lịch sử là `python -m unittest discover -s tests -p "test_*.py" -v` trong môi trường dự án.

<a id="gioi-han"></a>

## 13. Hạn chế và hướng kiểm chứng tiếp

- **Miền dữ liệu.** Ảnh mắt IR đã cắt sẵn khác ROI RGB từ video về phổ sáng, góc nhìn, kích thước và nhiễu. Kết quả MRL mô tả bộ phân loại một mắt. Kết quả RGB còn phụ thuộc tìm mặt, ROI, hiệu chuẩn, hai mắt và luật thời gian. Không cộng mẫu hoặc so chênh lệch như cùng một bài toán.
- **Kính, phản xạ và ánh sáng.** Kính có thể che viền mi hoặc phản chiếu nguồn sáng. Trong tối, mất tương phản làm thiếu ROI hoặc landmark. Các nhóm có số người, số ảnh và tỉ lệ nhắm khác nhau. Không có phép đo lux đồng bộ để công bố ngưỡng ánh sáng tối thiểu.
- **Mắt nhỏ, híp, bất đối xứng và ngáp.** Hysteresis, C1 và H3a giảm một số quyết định mâu thuẫn, nhưng nhắm sâu theo EAR vẫn có thể bị gọi nhầm. Không có nhãn chuyên biệt cho mắt híp hoặc nháy một mắt. Ngáp có thể đi kèm khép mắt thật, không mặc định là báo sai.
- **Mất mặt và hiệu chuẩn.** Thiếu quan sát có thể làm mất cảnh báo hoặc trì hoãn phát hiện. Mẫu ban đầu không đại diện, cúi đầu và nhắm khi bắt đầu có thể tạo ngưỡng lệch hoặc buộc dùng dự phòng. Mục 11 cho thấy báo sớm và ngắt do mất dấu đều có thể xảy ra.
- **Phạm vi suy luận.** Mẫu Test nhỏ (MRL 5 người, EB8 2, NIT 8), các khung liền kề tương quan. AFLW chia theo ảnh. Không có GT video liên tục về mất tập trung nhận thức, ánh nhìn hoặc xác nhận giấc ngủ lâm sàng. Giới hạn gán nguồn cảnh báo khi bật R05 ở mục 11.4 cần được cân nhắc nếu dùng tính năng thử nghiệm.
- **Ưu tiên kiểm chứng sau báo cáo.** Nếu có dữ liệu được phép sử dụng, nên gán nhãn riêng chớp, híp, nhắm kéo dài, ngáp và quay đầu, giữ người độc lập giữa các tập. Đối chiếu timestamp nhãn, quyết định, màn hình và âm thanh bằng cùng đồng hồ. Đây là định hướng, chưa có kết quả mới.

<a id="bao-ve"></a>

## 14. Tóm tắt để bảo vệ

**Câu giới thiệu đề xuất.** “Nhóm em dùng MediaPipe để lấy hình học khuôn mặt và tự huấn luyện Linear SVM trên đặc trưng HOG của ảnh mắt. Hệ thống kết hợp hai nguồn thông tin rồi tích lũy bằng chứng theo thời gian để cảnh báo dấu hiệu nhắm mắt kéo dài. Góc đầu là một chỉ báo thử nghiệm bổ sung.”

| Câu hỏi thường gặp | Ý chính nên trả lời |
|---|---|
| Phần nào là học máy? | MediaPipe là mô hình có sẵn. Nhóm học bộ phân loại HOG 800 chiều + StandardScaler + LinearSVC C = 0,01 trên 59.506 ảnh Train. EAR, H3a và các cấp theo thời gian là quy tắc. |
| Chống rò rỉ dữ liệu thế nào? | Chia MRL theo người 24/8/5, kiểm tra trùng ID, byte và pixel, chỉ dùng Validation để chọn. Test 12.667 ảnh, Accuracy 85,03%, Macro F1 0,8500, ROC-AUC 0,9334. |
| Một lần chớp có báo động không? | Khoảng chớp 25–600 ms tính theo EAR, L1/L2/L3 cần E đạt 1,2 / 2,0 / 4,0 s. Mở thì hạ cấp mắt ngay, ổn định 0,5 s mới chốt hồi phục. |
| Vì sao có hai Accuracy? | NIT Test Hybrid đúng 15.173/15.746 khi đã dự đoán (96,36%), đúng 15.173/16.171 khi tính UNKNOWN (93,83%). Coverage 97,37%. |
| Điểm mạnh và đánh đổi của Hybrid? | EB8 Test F1 chớp 0,9231. NIT Test phát hiện 64/70, bỏ sót 6, sai OPEN 5. EAR C1 phát hiện 66/70 nhưng sai OPEN 13. Không khẳng định Hybrid tốt nhất ở mọi chỉ số. |
| Độ trễ cảnh báo là bao nhiêu? | NIT Test Hybrid trung vị 1,20 s tới L1 trên các đợt ghép được. Đây là thời gian theo video, đã gồm tích lũy. Chưa đo âm thanh đến tai. |
| Hướng đầu đáng tin đến đâu? | MAE Test 5,238° toàn miền, 3,256° trong ±35° trên mẫu dự đoán được. Chưa có F1 sự kiện mất tập trung. R05 tắt mặc định. |
| Khởi động có mất một giây? | Hai lượt MSMF sau có hình Qt khoảng 1,14 / 0,70 s. Suy luận bắt đầu 11,32 / 0,80 s. Chốt C1 sau 14,53 / 3,95 s kể từ nhấn nút. |

**Nguồn · CONFIGURED / MEASURED / DERIVED.** Các dòng lần lượt đối chiếu [cấu hình SVM](../../models/eye_state_svm.metadata.json), [MRL Test](../../artifacts/ml/test_metrics.json), [ngưỡng mắt](../../configs/eye_recognition_freeze.json), [RGB Test](../../artifacts/evaluation/locked_rgb_evaluation.json), [góc đầu](../../artifacts/evaluation/head_pose_evaluation.json) và [camera](../../artifacts/evaluation/demo_01/startup.json). Công thức, phiên bản và mẫu số chi tiết ở các mục 3–12.

<a id="nguon"></a>

## 15. Đối chiếu nguồn và phiên bản

| Nội dung cần tra | Nguồn chính trong kho | Mốc lưu và phạm vi |
|---|---|---|
| Nguồn, loại trùng, chia người | [Thư mục dataset](../../artifacts/dataset/) và [kiểm tra rò rỉ](../../artifacts/ml/data_integrity_report.json) | `8c13663`, `0cdcc50` · MRL |
| Huấn luyện và mở Test IR | [Cấu hình](../../configs/ml_training_config.json), [ứng viên](../../artifacts/ml/candidate_results.csv), [đóng băng](../../artifacts/ml/model_freeze.json), [ma trận](../../artifacts/ml/confusion_matrix.json) | `0cdcc50` · Train, Validation và Locked Test tách riêng |
| Chọn H3a, kiểm tra dữ liệu bổ sung, chốt C1 | [Hybrid](../../artifacts/evaluation/hybrid_dev_experiments.json), [NIT và mô phỏng](../../artifacts/evaluation/supplementary_robustness_dev.json), [C1](../../artifacts/evaluation/calibration_dev_experiments.json) | `7d8afb1`, `4aad35b`, `dd81d0f` · Dev |
| Kết quả RGB chính | [JSON chi tiết](../../artifacts/evaluation/locked_rgb_evaluation.json), [CSV tổng hợp](../../artifacts/evaluation/locked_rgb_summary.csv), [CSV theo người](../../artifacts/evaluation/locked_rgb_per_subject.csv) | `424d45a` · EB8 và NIT Locked |
| Góc đầu và P2 | [Chốt P2](../../configs/head_pose_freeze.json), [AFLW và video Dev](../../artifacts/evaluation/head_pose_evaluation.json) | `96a5f98` · MAE theo ảnh, tần suất trên video |
| Tốc độ và nhất quán | [CLI](../../artifacts/evaluation/runtime_benchmark.json), [QA](../../artifacts/evaluation/handover_dev.json), [soak](../../artifacts/evaluation/handover_soak.json), [UI-02](../../artifacts/evaluation/ui_02/) | `424d45a`, `a549c97`, `762c758` · phiên bản lịch sử |
| Camera và trình diễn | [Startup](../../artifacts/evaluation/demo_01/startup.json), [6 video](../../artifacts/evaluation/demo_01/videos.json), [hồi quy](../../artifacts/evaluation/demo_01/verification.json), [trích nhật ký](#demo) | `3567f7e` · webcam offscreen và các đoạn Dev |
| Mã thực thi được đối chiếu | [Engine](../../src/monitoring_engine.py), [thời gian](../../src/temporal_detector.py), [góc đầu](../../src/head_pose.py), [âm thanh](../../src/alert_system.py), [worker](../../src/ui/worker.py) | `3567f7e` · luồng hiện hành |

**Nguồn phiên bản.** Lịch sử Git cục bộ đến `3567f7e7c7177c4b6ffe05543224d1785b5f7b66`. Đường dẫn tương đối trong tài liệu dẫn đến tệp cùng kho. Mốc lưu kết quả có thể khác phiên bản ứng dụng đang trình diễn.

**Kiểm tra toàn vẹn · MEASURED.** Đọc hằng `FROZEN_ARTIFACTS_SHA256` bằng `git show 3567f7e:tests/test_dms_ui_01.py`, so SHA-256 nội dung từng tệp trên đĩa với hằng này và `sha256` trong [verification.json](../../artifacts/evaluation/demo_01/verification.json). **13/13 khớp**, gồm 3 cấu hình, 3 tệp mô hình/metadata và 7 mô-đun xử lý. Không chạy lại Locked Evaluation, huấn luyện, benchmark, soak, đối chiếu toàn video hoặc hồi quy toàn bộ khi lập tài liệu này.
