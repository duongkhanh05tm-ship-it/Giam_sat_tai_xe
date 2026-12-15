# Quy trình Thực nghiệm Dữ liệu Video RGB (`DMS-ML-04`)

> **Quyết định chuyển hướng (`DMS-ML-04 — Pivot to Public Annotated RGB Datasets`):**
> Để bảo vệ quyền riêng tư và loại bỏ gánh nặng gán nhãn thủ công video cá nhân, dự án chuyển sang sử dụng **dataset RGB công khai có sẵn nhãn ground truth theo từng frame/blink** lưu cục bộ tại `data/external_rgb/` (đã được `.gitignore`). Công cụ gán nhãn cục bộ (`src/evaluation/rgb_annotator.py`) và bộ đánh giá (`src/evaluation/rgb_eval.py`) vẫn được bảo toàn như công cụ tái sử dụng tùy chọn, **không** yêu cầu Owner quay hay gán nhãn video cá nhân.

---

## 1. Nguồn dữ liệu RGB công khai đã kiểm định (`data/external_rgb/`, gitignored)

| Dataset | Nguồn chính thức | Giấy phép | Dung lượng tải | Số video / chủ thể | Annotation thực tế | Trạng thái tích hợp |
|---|---|---|---:|---|---|---|
| **Eyeblink8** (Drutarovsky & Fogelton, 2014) | `https://www.blinkingmatters.com/research` (`eyeblink8.zip`) | **GPL-3.0** | `298.19 MB` | `8` video RGB `640×480` @ `30 FPS`, `4` chủ thể (1 người đeo kính ở video 11) | `.tag` v1.1 (`70,992` dòng nhãn frame, `408` blinks: `388` complete + `20` incomplete) + `.txt` timestamp từng frame | **ĐÃ TÍCH HỢP** |
| **Talking Face** (FGNET / Blinking Matters) | `https://www.blinkingmatters.com/research` (`talkingFace.zip`) | **GPL-3.0** | `20.04 MB` | `1` video RGB `720×576` (`5,000` frames @ `25 FPS` theo `.txt` timestamp, `200s`; header AVI ghi `30 FPS`) | `.tag` v1.1 (`5,000` dòng, `61` blinks: `60` complete + `1` incomplete) + `.txt` timestamp | **ĐÃ TÍCH HỢP** |
| **ZJU Eyeblink** | Pan et al., 2007 | Gated academic agreement | — | `80` clips | Blinking Matters chỉ lưu `zjuAnnotations.zip`, không chứa video | **BỎ QUA** (cần ký thỏa thuận email) |
| **DMD** (Vicomtech) | `https://dmd.vicomtech.org/` | Gated academic registration | Nhiều GB | Multi-camera driver videos | Cần đăng ký học thuật + tài khoản Box | **BỎ QUA** (gated & dung lượng lớn) |
| **YawDD** | Abtahi et al., 2014 | Academic | `~4.9 GB` | Dash/mirror clips | Chủ yếu nhãn ngáp mức clip, thiếu nhãn frame eye-state/blink | **BỎ QUA** (dung lượng lớn, không có GT mắt theo frame) |

> **Lưu ý về bản quyền & phạm vi phân phối dữ liệu:** Toàn bộ video và file `.tag` gốc của **Eyeblink8** và **Talking Face** thuộc giấy phép **GPL-3.0**, chỉ được lưu cục bộ trong `data/external_rgb/` (đã nằm trong `.gitignore`) để chạy đánh giá; tuyệt đối **không** đóng gói hay phân phối lại tệp video/annotation GPL trong mã nguồn dự án và **không** sao chép mã nguồn GPL vào `src/`. Tương tự, **MRL Eye Dataset** không công bố giấy phép nguồn mở SPDX chuẩn nên không được phân phối lại trong repository. Dự án chỉ giữ adapter đọc định dạng dữ liệu thuần Python (`src/evaluation/external_rgb_adapter.py`).

---

## 2. Quy ước tách Dev / Locked Test độc lập chủ thể (`0` subject overlap)

> **Phân biệt kiểm kê annotation với đánh giá/tuning:** Trong `DMS-ML-04`, dự án chỉ đọc tệp `.tag` metadata của Locked Test để **kiểm kê số frame, số blink và xác minh 0 trùng chủ thể** (`verify_subject_disjoint_split()`). Tuyệt đối **không** chạy suy luận MediaPipe/SVM, không tính chỉ số và không dùng Locked Test để lựa chọn tham số ROI, calibration hay luật Hybrid Fusion.

Định nghĩa cứng tại `EXTERNAL_RGB_REGISTRY` trong `src/evaluation/external_rgb_adapter.py`:

| Tập | Chủ thể (`subject_id`) | Video | Số frame có nhãn | Tổng số blink (`complete` / `incomplete`) | Ghi chú |
|---|---|---|---:|---:|---|
| **DEV** (phân tích & lựa chọn ứng viên) | `EB8_S1`, `EB8_S2`, `TF_S1` (`3` subjects) | `eb8_s1_vid1`, `eb8_s1_vid2`, `eb8_s2_vid3`, `eb8_s2_vid4`, `tf_s1_talking` (`5` videos, `26.44` phút) | `46,365` | `283` (`265` / `18`) | Bao gồm chuyển động tự nhiên, nói chuyện liên tục (`Talking Face`), và hiện tượng EAR lệch baseline (`vid2`) |
| **LOCKED TEST** (khóa hoàn toàn trong `DMS-ML-04`) | `EB8_S3`, `EB8_S4` (`2` unseen subjects) | `eb8_s3_vid8`, `eb8_s3_vid9`, `eb8_s4_vid10`, `eb8_s4_vid11_glasses` (`4` videos, `16.46` phút) | `29,627` | `186` (`183` / `3`) | **Tuyệt đối không dùng để chọn tham số/ROI/calibration**; gồm chủ thể đeo kính (`vid11`) để kiểm chứng độc lập sau này |

---

## 3. Ngữ nghĩa nhãn `.tag` v1.1 & Phạm vi chưa được bao phủ

### 3.1. Ánh xạ nhãn từ `.tag` v1.1 sang `eye_state` chuẩn (`OPEN` / `CLOSED` / `UNKNOWN`)
Định dạng mỗi dòng trong `.tag`: `frame_id:blink_id:NF:left_C:left_U:right_C:right_U:...` (căn theo chỉ số 0-based `frame_id` khớp trực tiếp với timestamp `.txt`):
- **`CLOSED`:** Cả hai mắt đều được gắn cờ đóng hoàn toàn (`left_C == "C"` và `right_C == "C"`).
- **`OPEN`:** Không nằm trong chớp mắt (`blink_id == -1`), không có cờ `C`, không có cờ `U` (unclear), không có cờ `NF` (non-frontal / face lost).
- **`UNKNOWN`:** Mọi frame nằm ngoài phạm vi đánh nhãn của `.tag` (ví dụ đầu video `2, 4, 9, 10` bắt đầu từ frame `59, 89, 74, 59`), frame gắn `U` hoặc `NF`, frame chỉ đóng 1 mắt, hoặc frame chuyển tiếp đầu/cuối của một blink (`blink_id >= 0` nhưng chưa cả 2 mắt đều `C`).
- **Sự kiện `blink_events`:** Mỗi `blink_id >= 0` là một sự kiện `[start_sec, end_sec]`; tách riêng `complete` (có ít nhất 1 frame `C`) và `incomplete` (chớp dở không chạm `C`, không ép bộ đếm đóng mắt phải bắt chớp dở).

### 3.2. Tình huống KHÔNG có ground truth trong Eyeblink8 & Talking Face (báo cáo trung thực)
Tuyệt đối **không tạo ground truth giả** cho các tình huống sau:
- **Nhắm mắt kéo dài (`>= 1.2s`):** `0` sự kiện trong toàn bộ 9 video (thời lượng `C` liên tục dài nhất trong tập là `0.80s`). Do đó mọi cảnh báo `L1/L2/L3` phát sinh trên Eyeblink8 & Talking Face là **cảnh báo nhầm (False Alarm)**, còn **Prolonged Closure Recall / Detection Delay / Recovery Delay** trên video thật chưa được xác minh bằng hai bộ dữ liệu này (chỉ kiểm chứng bằng synthetic regression tests trong `tests/test_dms_hybrid_01.py` và kiểm thử webcam trực tiếp).
- **Híp mắt (`squint`), ngáp (`yawn`), góc đầu cực đoan (`head_pose`) và mất dấu dài (`tracking_loss`, `NF=0`):** Không có nhãn ngữ cảnh riêng trong `.tag`.
- **Nguồn RGB có nhãn nhắm mắt kéo dài / buồn ngủ tham khảo cho nghiên cứu mở rộng sau học phần (không tải trong `DMS-HYBRID-01`):**
  - **NTHU-DDD:** Dữ liệu RGB + IR (~36 chủ thể) có nhãn `drowsy` và `eye_state` theo từng frame; yêu cầu đơn đăng ký học thuật.
  - **DMD (Vicomtech):** Dữ liệu đa camera trong khoang lái có nhãn `eyes_state` & `drowsiness` theo thời gian; yêu cầu đăng ký học thuật + tài khoản Box, dung lượng nhiều GB.
  - **UTA-RLDD:** ~60 chủ thể quay video mức cảnh giác/buồn ngủ (nhãn mức clip ~10 phút, cần yêu cầu truy cập học thuật).
  - **DROZY (ULg):** Đa phương thức EEG + video IR; yêu cầu phê duyệt truy cập học thuật.

---

## 4. Lệnh chạy thực nghiệm trên tập Dev công khai

```powershell
# DMS-ML-04: Đánh giá baseline EAR vs Frozen SVM & ROI candidates trên 5 video DEV (không đọc Locked Test)
.\.venv\Scripts\python.exe -m src.evaluation.run_external_rgb_experiments --out artifacts/evaluation/external_rgb_dev_experiments.json

# DMS-HYBRID-01: So sánh H0 (EAR A3) vs H1 (SVM R0) vs H2/H3/H4 (Hybrid Fusion) trên 5 video DEV
.\.venv\Scripts\python.exe -m src.evaluation.run_hybrid_dev_experiments --out artifacts/evaluation/hybrid_dev_experiments.json

# DMS-HYBRID-02: Đánh giá độ bền vững trên 25 video NITYMED+FL3D Dev (ban đêm xe thật, nhắm mắt kéo dài & ngáp) + 6 chuỗi Simuletic (mô phỏng)
.\.venv\Scripts\python.exe -m src.evaluation.run_supplementary_robustness --out artifacts/evaluation/supplementary_robustness_dev.json

# DMS-HYBRID-03: So sánh các ứng viên hiệu chuẩn bền vững C0..C3 cùng H3a đóng băng trên toàn bộ 30 video Dev
.\.venv\Scripts\python.exe -m src.evaluation.run_calibration_dev_experiments --out artifacts/evaluation/calibration_dev_experiments.json

# DMS-EVAL-01: Đánh giá Độc lập Cuối cùng (One-Shot) trên 2 Locked RGB Tests + Runtime Verification + 5 Biểu đồ
.\.venv\Scripts\python.exe -m src.evaluation.run_locked_rgb_evaluation --out artifacts/evaluation/locked_rgb_evaluation.json
.\.venv\Scripts\python.exe -m src.evaluation.run_runtime_verification --out artifacts/evaluation/runtime_benchmark.json
.\.venv\Scripts\python.exe -m src.evaluation.generate_eval_charts
```

---

## 4b. Nguồn dữ liệu bổ sung đã kiểm định & tách theo Modality (`DMS-HYBRID-02` / `DMS-HYBRID-03`)
1. **`NITYMED` (Nikos Petrellis, CC BY / CC BY-ND 4.0) + `FL3D` (Matjaz Muc, CC BY-SA 4.0) — Modality `RGB_NIGHT_REAL_CAR`:**
   - `44` video 720p 25 FPS khớp 1-1 (`template correlation = 0.99914` tại đúng chỉ số `0-based`; lưu ý: template correlation xác minh căn chỉnh frame vật lý, không thay thế việc kiểm định trực quan chất lượng nhãn).
   - `19` chủ thể độc lập (`NIT_S01..NIT_S19`, gồm `3` chủ thể đeo kính `NIT_S05`, `NIT_S06`, `NIT_S13`).
   - Chia tập độc lập chủ thể (`0` overlap): **Dev** (`11` subjects, `25` videos, **`64`** sự kiện `microsleep >= 1.2s`, `0` sự kiện bị loại sau hiệu chuẩn) và **Held-out Test** (`8` unseen subjects, `19` videos, **`70`** sự kiện `>= 1.2s`, giữ khóa).
   - Quy ước nhãn đã xác minh trực quan: `alert -> OPEN`, `microsleep -> CLOSED`, `yawning -> UNKNOWN` (tách riêng làm context slice; mọi cảnh báo trong lúc ngáp được báo cáo tách biệt với `confirmed_open_false_alarms` trên nền `OPEN` đã xác nhận).
2. **`Simuletic DMS Free Sample` (CC BY-NC-SA 4.0) — Modality `RGB_SYNTHETIC`:**
   - `6` chuỗi mô phỏng (`168` frames, `dt ~ 0.209s`); chỉ dùng kiểm thử bổ trợ, tuyệt đối không gộp chung số liệu với dữ liệu người thật.
3. **Đóng băng pipeline nhận diện mắt & Đánh giá Locked RGB (`configs/eye_recognition_freeze.json`, `DMS-EVAL-01`):** Đã thực thi đánh giá một lần (one-shot, không tuning) trên cả `Eyeblink8 Locked Test` (`EB8_S3/EB8_S4`, `4` video, `29,627` dòng nhãn, `186` blinks) và `NITYMED+FL3D Held-out Test` (`8` chủ thể độc lập, `19` video, `70` sự kiện `>= 1.2s`), lưu đầy đủ kết quả, biểu đồ và phân tích lỗi tại `docs/evaluation/FINAL_EYE_RECOGNITION_EVALUATION.md`.
4. **Các nguồn không khả dụng hoặc chưa đạt tiêu chuẩn nhãn/giấy phép:** `DMD` (gated form/JS app, CC BY-NC-ND 4.0), `BP4D/BP4D+/DISFA` (gated academic agreements; DISFA gốc không gán AU7/AU43/AU45), `NTHU-DDD` Kaggle mirror (`license: Unknown`, ảnh crop IR rời không tách eye-state), `UTA-RLDD` Kaggle mirror (`3.04 GB`, upload không chính thức, `CLIP_LEVEL_ONLY`), `DROZY` (`2.46 GB`, IR + KSS clip-level + license agreement).

---

## 5. Quy tắc khớp sự kiện & chỉ số báo cáo (dùng chung cho `rgb_eval.py` và `run_external_rgb_experiments.py`)
- **Khớp sự kiện (1-to-1 greedy max-overlap, tách dung sai theo loại sự kiện):**
  - **Blink ngắn:** dung sai **`±0.15s`** (tránh ghép nhầm các blink liên tiếp gần nhau).
  - **Nhắm mắt kéo dài (`>= 1.2s`):** dung sai **`±0.50s`** cho giao thức đóng băng NITYMED+FL3D (`configs/eye_recognition_freeze.json`, đối chiếu 1-1 với `_in_alert_episode` kèm phân cấp L1/L2/L3 và tách riêng `confirmed_open_false_alarms`, `yawning_context_alerts`, `unlabeled_unknown_alerts`); `rgb_eval.py` giữ `±0.35s` cho video cục bộ tùy chọn.
  - Báo cáo `Precision`, `Recall` (tách riêng `complete_blink_recall`), `Blink F1`, `Count Error`, `False Alarms L1/phút`, `Sticky CLOSED frames (>= 0.6s)`.
- **Không ẩn `UNKNOWN`:** Báo cáo đồng thời `valid_coverage`, `unknown_rate`, `accuracy_on_covered`, `Macro F1`, `CLOSED Recall / FNR`, `OPEN FPR`, ma trận nhầm lẫn và ma trận bất đồng EAR vs Frozen SVM.

---

## 6. Công cụ gán nhãn & đánh giá cục bộ tùy chọn (bảo toàn từ commit `7a00226`)
Các tệp `configs/rgb_annotation_template.json`, `src/evaluation/rgb_annotator.py` và `src/evaluation/rgb_eval.py` được giữ nguyên để phục vụ đánh giá video cục bộ trong tương lai nếu cần (không bắt buộc Owner tự quay/gán nhãn trong `DMS-ML-04`). Nếu sử dụng trên video cục bộ, tuân thủ tuyệt đối: chỉ quay tại bàn, có đồng ý người tham gia, lưu 100% trong `data/local_rgb/` (gitignored), không commit và không tải dữ liệu khuôn mặt lên dịch vụ bên ngoài.
