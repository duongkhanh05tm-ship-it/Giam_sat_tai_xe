# Báo cáo Đánh giá Ước lượng Hướng đầu & Phát hiện Mất tập trung (`DMS-POSE-01`)

> **Dự án:** `Giam_Sat_Tai_Xe` — Bài báo cáo kết thúc học phần Học máy (Nhóm 13)  
> **Nhánh:** `dms-pose-01` (từ baseline đóng băng mắt `424d45a`)  
> **Nguyên tắc khoa học (R01–R05):** Hướng đầu đo tư thế 3D của đầu so với tư thế nhìn thẳng trung tính (`pitch`, `yaw`, `roll`), **không** đồng nhất với hướng nhìn đồng tử hay mức độ tập trung nhận thức thực tế. Toàn bộ pipeline nhận diện mắt (`R0 + HOG + Frozen SVM + C1 + H3a + Eye Temporal`) được giữ nguyên **100% bất biến checksum**.

---

## 1. Nghiên cứu & Kiểm định Nguồn Dữ liệu Head Pose (`Phase E`)

| Nguồn dữ liệu | URL chính thức / Mirror | Giấy phép | Dung lượng | Chủ thể / Quy mô | Loại nhãn thực tế | Trạng thái |
|---|---|---|---:|---|---|---|
| **AFLW2000-3D** (Zhu et al., CVPR 2016) | `cbsr.ia.ac.cn` (HTTP timeout) / Kaggle mirror `mohamedadlyi/aflw2000-3d` | Academic non-commercial / Apache 2.0 wrapper | `83.4 MB` | `2,000` ảnh khuôn mặt người thật (`1,969` trong `±99°`) | `.mat` `Pose_Para` (`pitch, yaw, roll` 3D chính xác từng ảnh) | **ĐÃ TẢI & ĐÁNH GIÁ** (`60% Dev / 40% Held-out Test`, `seed=42`, gitignored tại `data/external_rgb/aflw2000_3d/`) |
| **BIWI Kinect Head Pose** (Fanelli et al., ETH Zurich) | `data.vision.ee.ethz.ch/cvl/gfanelli/kinect_head_pose_db.tgz` / HF `ETHZurich/biwi_kinect_head_pose` | Non-commercial academic/research | `~1.5 GB` | `20` người / `24` chuỗi liên tục (`~15,678` frames) | 3D Kinect `pose.txt` theo từng frame | **KHÔNG TẢI TRỰC TIẾP ĐƯỢC** (server ETHZ trả `HTTP 403 Forbidden`, không bypass) |
| **DD-Pose** (TU Delft / Daimler) | `https://dd-pose-dataset.tudelft.nl` | DD-POSE Research Use License (GDPR) | Nhiều GB | Driver in-cabin | 3D head pose + occlusion | **BỎ QUA** (yêu cầu đăng ký & phê duyệt tài khoản học thuật) |
| **DMD** (Vicomtech) | `https://dmd.vicomtech.org/` | CC BY-NC-ND 4.0 (gated) | Nhiều GB | Multi-camera driver videos | Driver action / distraction | **BỎ QUA** (gated form/Box, không bypass) |
| **Eyeblink8 + Talking Face + NITYMED+FL3D Dev** | Đã tích hợp sẵn (`data/external_rgb/`) | GPL-3.0 / CC BY / CC BY-SA 4.0 | Đã có sẵn | `30` video RGB Dev (`14` chủ thể) | **Không có nhãn sự kiện hướng đầu** | **CHỈ DÙNG KIỂM THỬ ỔN ĐỊNH & HIỆU CHUẨN** (không dùng làm GT recall hướng đầu) |
| **Simuletic DMS** | Đã tích hợp sẵn (`data/external_rgb/simuletic_dms/`) | CC BY-NC-SA 4.0 | `8.2 MB` | `6` chuỗi tổng hợp (`168` frames) | `p/y/r` hẹp (`[-2.5°, +0.4°]`, gần chính diện) | **BỔ TRỢ ĐỐI CHIẾU** (dải góc quá hẹp cho đánh giá quay đầu) |

---

## 2. Hệ trục Tọa độ, Quy ước Dấu & So sánh Method A vs Method B (`Phase B–C–F`, `MEASURED`)

### 2.1. Quy ước chuẩn hướng tài xế (`src/head_pose.py`)
Kiểm chứng đồng thời bằng **ma trận xoay 3D tổng hợp** (`round-trip error = 0.000°`) và **ảnh thật `AFLW2000-3D`**:
- **`pitch_deg > 0`:** `HEAD_UP` (ngẩng đầu) | **`pitch_deg < 0`:** `HEAD_DOWN` (cúi đầu).
- **`yaw_deg > 0`:** `HEAD_RIGHT` (tài xế quay sang phải giải phẫu) | **`yaw_deg < 0`:** `HEAD_LEFT` (tài xế quay sang trái giải phẫu).
- **`roll_deg > 0`:** nghiêng tai phải xuống | **`roll_deg < 0`:** nghiêng tai trái xuống.
- **Nhất quán camera gương/không gương:** `pipeline.py` luôn suy luận trên ảnh thô chưa lật (`is_mirrored_input=False`); nếu gọi trực tiếp trên ảnh đã lật gương (`is_mirrored_input=True`), hàm tự động đảo dấu `yaw` và `roll` và giữ nguyên `pitch`.
- **Phát hiện lỗi hệ thống cũ (`Phase B`):** `head_pose_from_transform_matrix` cũ trả dấu ngược cả 3 trục so với chuẩn `AFLW2000-3D`; `head_pose_angles` (`solvePnP` 6 điểm cũ) bị lật `±180°` trục `roll` (`Roll MAE = 124.5°`).

### 2.2. Kết quả Benchmark Sai số Góc trên `AFLW2000-3D` (`1,969` ảnh `±99°`, `artifacts/evaluation/head_pose_evaluation.json`)

| Tập / Phạm vi góc | Phương pháp | Valid Cov | Pitch MAE (Med / p95) | Yaw MAE (Med / p95) | Roll MAE (Med / p95) | **Mean MAE** |
|---|---|---:|---:|---:|---:|---:|
| **DEV (`n=1,181`) — Tất cả `±99°`** | **Method A (`transform_matrix`)** | **88.2%** | **6.92°** (4.43 / 24.2) | **3.79°** (2.25 / 11.9) | **4.16°** (1.90 / 17.5) | **4.95°** |
| **DEV (`n=1,181`) — Dải lái xe `±35°`** | **Method A (`transform_matrix`)** | **99.6%** | **4.49°** (3.63 / 11.6) | **2.68°** (1.80 / 8.5) | **2.06°** (1.32 / 6.4) | **3.08°** |
| DEV (`n=1,181`) — Tất cả `±99°` | Method B (`solvePnP` đã sửa trục) | 88.2% | 20.78° (17.68 / 49.6) | 5.63° (4.38 / 14.3) | 20.88° (13.60 / 64.7) | 15.76° |
| DEV (`n=1,181`) — Tất cả `±99°` | Method B cũ (`face_metrics.py`) | 88.2% | 28.37° (27.77 / 57.5) | 5.95° (4.46 / 15.9) | 124.48° (175.28 / 189.4) | 52.93° |
| **HELD-OUT TEST (`n=788`) — Tất cả `±99°`** | **Method A (`transform_matrix`)** | **89.7%** | **7.09°** (4.58 / 22.8) | **4.13°** (2.67 / 13.0) | **4.49°** (2.09 / 18.0) | **5.24°** |
| **HELD-OUT TEST (`n=788`) — Dải lái xe `±35°`** | **Method A (`transform_matrix`)** | **98.9%** | **4.64°** (3.63 / 12.9) | **2.81°** (2.03 / 7.8) | **2.32°** (1.51 / 7.4) | **3.26°** |

→ **Lựa chọn:** **Method A (`extract_head_pose_from_matrix`)** vượt trội gấp `3.2×–4.5×` so với `solvePnP` 6 điểm, đạt **`Mean MAE = 3.08° (Dev) / 3.26° (Held-out Test)`** trong dải lái xe `±35°` với `99.6% / 98.9%` coverage và không cần thêm mô hình suy luận thứ hai.

---

## 3. Khảo sát Ứng viên Ngưỡng Temporal & Đóng băng (`Phase D & F`, `MEASURED`)

Trên `30` video Dev (`Eyeblink8+TalkingFace Dev` + `NITYMED+FL3D Dev`, không có GT sự kiện hướng đầu → chỉ dùng đánh giá độ ổn định hiệu chuẩn và tỷ lệ báo động trên video lái xe/nói chuyện thường):

| Ứng viên (`Yaw / PitchDown / Duration`) | `EB8+TF Dev` Cal OK | `EB8+TF Dev` Episodes (/phút) | `NITYMED Dev` Cal OK | `NITYMED Dev` Episodes (/phút) | `HEAD_TILT` (%) |
|---|---:|---:|---:|---:|---:|
| `P0` (`20° / 15° / 1.5s`) | 100.0% | 5 (0.19/m) | 92.0% | 71 (2.70/m) | 0.07% |
| `P1` (`25° / 18° / 2.0s`) | 100.0% | 2 (0.08/m) | 92.0% | 20 (0.76/m) | 0.08% |
| **`P2` (`30° / 20° / 2.0s`, `PitchUp=24°`, `Roll=25°`) — CHỌN & ĐÓNG BĂNG** | **100.0%** | **1 (0.04/m)** | **92.0%** | **11 (0.42/m)** | **0.12%** |
| `P3` (`35° / 25° / 2.5s`) | 100.0% | 1 (0.04/m) | 92.0% | 1 (0.04/m) | 0.18% |

- **Đóng băng cấu hình tại `configs/head_pose_freeze.json` (`P2_moderate_y30_p20_d2p0`):** `yaw=30°`, `pitch_down=20°`, `pitch_up=24°`, `roll=25°`, `hysteresis=4°`, `ema_alpha=0.35`, `distraction_duration=2.0s`, `recovery_forward=0.5s`, `roll_triggers_distraction=False`, `enable_warning=False` mặc định theo R05.
- **Trạng thái chỉ số sự kiện (`Precision / Recall / F1` trên video thật):** **`NOT_VERIFIED`** do chưa có bộ video RGB công khai gắn nhãn sự kiện mất tập trung hướng đầu không bị khóa đăng ký học thuật; logic thời gian đã được kiểm chứng xác định qua `tests/test_dms_pose_01.py`.

---

## 4. Tích hợp Thống nhất, Phân xử Cảnh báo & Hiệu năng (`Phase G–H`, `MEASURED`)

- **Kiến trúc 2 luồng độc lập, 1 camera, 1 MediaPipe, 1 `AlertSystem` worker:**
  - `AlertArbitrator`: **Eye Closure Risk (`L3 > L2 > L1`) luôn có độ ưu tiên cao hơn tuyệt đối so với Head Distraction (`HEAD_DISTRACTION_AUDIO_KEY = 10`)**.
  - Hướng đầu / ngáp tuyệt đối không được phủ quyết cảnh báo mắt nhắm; phục hồi một loại cảnh báo không vô tình xóa cảnh báo còn hoạt động của loại kia; không phát chồng hai âm thanh.
- **Benchmark hiệu năng (`artifacts/evaluation/head_pose_runtime_benchmark.json`):**

| Kịch bản (`Hybrid H3a + C1` + Head Pose ON) | Steady FPS | Latency Median | Latency p95 | Chi phí Head Pose (Med) | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Headless `640×480` (`Eyeblink8`) | **51.96 FPS** | 19.40 ms | 23.53 ms | **`0.168 ms`** (`0.143 + 0.025`) | 232.1 MB |
| Headless `1280×720` (`NITYMED`) | **54.88 FPS** | 17.58 ms | 21.30 ms | **`0.119 ms`** (`0.099 + 0.020`) | 273.0 MB |
| **HUD Tiếng Việt + 2 ROI + Thẻ Đầu + 1080p LB (`480p` src)** | **49.88 FPS** | **19.27 ms** | **22.55 ms** | `< 0.2 ms` | 273.0 MB |
| **HUD Tiếng Việt + 2 ROI + Thẻ Đầu + 1080p LB (`720p` src)** | **37.73 FPS** | **25.54 ms** | **31.63 ms** | `< 0.2 ms` | 288.5 MB |

→ Đạt vượt mức mục tiêu **`>= 30 FPS`** trên cả 480p và 720p kèm HUD đầy đủ; chi phí thuật toán hướng đầu chỉ `~0.12–0.17 ms/frame`.

---

## 5. Failure Cases & Hạn chế Trung thực

1. **Tách tập `AFLW2000-3D` theo mức ảnh (image-level split):** Tập `AFLW2000-3D` không cung cấp `subject_id` chính thức nên chia `60/40` là image-level split, chưa xác minh tính độc lập tuyệt đối theo chủ thể (`subject independence`).
2. **Góc quay mặt cực lớn (`|yaw| > 60°` trên `AFLW2000-3D`):** MediaPipe không phát hiện được khuôn mặt ở `~10–12%` ảnh góc nghiêng cực đoan (`Cov = 88.2% / 89.7%` trên toàn bộ `±99°`, so với `99.6% / 98.9%` trong dải lái xe `±35°`). Ở góc cực lớn, tài xế quay hẳn sang bên sẽ rơi vào `TRACKING_LOST / UNKNOWN` (đã hiển thị cảnh báo mất dấu rõ ràng, không coi là `NORMAL`).
3. **Thiếu GT sự kiện hướng đầu trên video thật & cấu hình thử nghiệm `P2`:** `Event Precision / Recall / F1` trên video lái xe thật giữ nguyên trạng thái **`NOT_VERIFIED`** (do `BIWI` HTTP 403, `DD-Pose` & `DMD` yêu cầu đăng ký học thuật). Cấu hình `P2` (`30°/20°/2.0s`) là **experimental configuration** (mặc định tắt cảnh báo theo R05, người dùng chủ động bật qua opt-in).
4. **Phạm vi giấy phép dataset:** Giấy phép wrapper (ví dụ Apache 2.0 của mirror Kaggle) **không** tự động thay thế điều khoản sử dụng phi thương mại/học thuật của bộ dữ liệu gốc (`AFLW2000-3D`, `NITYMED`, `FL3D`, `Eyeblink8`, `MRL`). Mọi dữ liệu thô được giữ cục bộ trong thư mục gitignored và không phân phối lại.
5. **Webcam sống & loa vật lý:** Giữ **`NOT_VERIFIED`** theo kế hoạch hoãn kiểm thử thủ công đến sau giai đoạn giao diện PySide6 của Owner.

---

## 6. Hướng dẫn CLI Thử nghiệm bằng Video Công khai

```powershell
# Chạy Hybrid H3a + C1 kèm giám sát & cảnh báo hướng đầu (R05 opt-in) trên video công khai
.\.venv\Scripts\python.exe main.py --source "data\external_rgb\nitymed\DSM_Dataset-HDTV720\Microsleep\Female\HDTV720\P1043089_720.mp4" --mode hybrid --calibrate --debug-roi --head-pose --no-audio

# Chạy headless kiểm thử nhanh trên video Eyeblink8
.\.venv\Scripts\python.exe main.py --source "data\external_rgb\eyeblink8\eyeblink8\8\27122013_151644_cam.avi" --mode hybrid --calibrate --head-pose --headless --no-audio --max-frames 300
```
