# Quy trình Thực nghiệm & Gán nhãn Dữ liệu Webcam RGB (`DMS-ML-04` — Phase B)

## 1. An toàn & Quyền riêng tư (Bắt buộc)
- **Chỉ ghi hình tại bàn/phòng an toàn.** Tuyệt đối không thực hiện khi đang lái xe.
- **Có sự đồng ý rõ ràng** của người tham gia (`consent_recorded: true`).
- **Lưu trữ cục bộ 100%:** Đặt video và file gán nhãn trong `data/local_rgb/` (đã nằm trong phạm vi `.gitignore`, tuyệt đối **không** commit video/ảnh khuôn mặt lên Git và không tải lên dịch vụ bên ngoài).

## 2. Cấu trúc thư mục khuyến nghị
```text
data/local_rgb/
├── dev/
│   ├── videos/rgb_dev_s01_001.mp4
│   └── annotations/rgb_dev_s01_001.json
└── test/
    ├── videos/rgb_test_s01_001.mp4
    └── annotations/rgb_test_s01_001.json
```

## 3. Quy tắc chia tập Dev / Test (Chống rò rỉ dữ liệu)
- **Ưu tiên person-disjoint:** Nếu có từ 2 người tham gia trở lên, tách hoàn toàn theo `subject_id` (người thuộc `test` không xuất hiện trong `dev`).
- **Nếu chỉ có 1 người tham gia:** Tách thành **các phiên ghi hình độc lập** (khác thời điểm / góc ngồi / ánh sáng) giữa `dev` và `test`, và **bắt buộc ghi rõ hạn chế** trong báo cáo rằng kết quả không kết luận khả năng tổng quát hóa sang người khác.
- **Khóa tập Test:** Tuyệt đối không dùng tập `test` RGB hay tập Locked Test MRL IR để chọn tham số ROI, calibration, hysteresis hay thiết kế Hybrid Fusion.

## 4. Kịch bản quay bắt buộc (14 tình huống, mỗi phiên ~60–90 giây ở 640×480, 30 FPS)
1. **Mở mắt tự nhiên** (5–10s đầu để hiệu chuẩn, nhìn thẳng thả lỏng — không cố trợn mắt).
2. **Chớp mắt nhanh (~100ms), bình thường (~200ms), chậm (~350–400ms).**
3. **Chớp mắt liên tiếp** (3–5 lần cách nhau ~0.5–1.0s).
4. **Híp mắt nhẹ** và **híp mắt mạnh** (gắn context `mild_squint` / `strong_squint`; không tạo lớp mới cho frozen binary SVM).
5. **Nhắm mắt kéo dài mô phỏng** (`2.5s` và `4.5s` để kiểm chứng L1/L2/L3).
6. **Mở mắt trở lại sau cảnh báo** (giữ mở ổn định `>= 2s` để đo recovery delay).
7. **Ngáp khi mắt vẫn mở** (`yawn_open`).
8. **Ngáp kèm nhắm mắt ngắn** (`yawn_closed`).
9. **Ngửa đầu, cúi đầu, nghiêng đầu (roll)** (`head_pitch_up`, `head_pitch_down`, `head_roll`).
10. **Quay đầu sang trái / phải** (`head_yaw_left`, `head_yaw_right`).
11. **Mất dấu khuôn mặt** (rời khung hình hoặc che camera ~2s -> `UNKNOWN`).
12. **Thay đổi khoảng cách camera** (ngồi gần ~40cm và xa ~80cm).
13. **Điều kiện ánh sáng khác nhau** (đủ sáng chính diện vs ngược sáng / sáng lệch một bên).
14. **Đeo kính** (nếu người tham gia sử dụng kính).

## 5. Quy ước gán nhãn (Template: `configs/rgb_annotation_template.json`)
- **`eye_state_segments`:** Khoảng `[start_sec, end_sec]` với nhãn `OPEN`, `CLOSED`, hoặc `UNKNOWN` (mất mặt, che mắt, chuyển tiếp mờ không rõ, hoặc đoạn video **chưa xem**).
- **`blink_events`:** Mốc `[start_sec, end_sec]` cho từng lần chớp mắt; mỗi blink được bấm `[B]` sẽ đồng thời gắn `eye_state = CLOSED` cho đúng khoảng nhắm mắt đó.
- **`prolonged_closure_events`:** Mốc `[start_sec, end_sec]` cho từng đợt nhắm mắt kéo dài (`>= 1.2s`, tự động suy ra từ các đoạn `CLOSED >= 1.2s`).
- **`context_segments` (bảng nhãn chuẩn dùng chung với `src/evaluation/rgb_annotator.py` & `rgb_eval.py`, chồng lấn hợp lệ với mọi `eye_state`):**
  - `mild_squint` (phím `4`): Híp mắt nhẹ
  - `strong_squint` (phím `5`): Híp mắt mạnh
  - `yawn` (phím `6`): Ngáp (ngáp mở mắt vs ngáp nhắm mắt được tách tự động khi giao với `eye_state`)
  - `head_pose` (phím `7`): Ngửa đầu / cúi đầu / nghiêng đầu / quay đầu
  - `distance_or_lighting` (phím `8`): Thay đổi khoảng cách camera hoặc ánh sáng
  - `glasses` (phím `9`): Đeo kính

## 6. Công cụ gán nhãn cục bộ không cần viết JSON (`src/evaluation/rgb_annotator.py`)
Owner chạy trực tiếp 3 lệnh sau để mở cửa sổ xem từng video ở tốc độ `0.5x` (hoặc từng frame `[A]/[D]`), bấm phím nóng để đánh dấu `[1]` `OPEN`, `[2]` `CLOSED`, `[3]` `UNKNOWN`, `[B]` `Blink` (tự tạo đồng bộ `CLOSED`), `[4..9]` Ngữ cảnh, `[X]` Xóa nhãn tại vị trí hiện tại, `[Z]` Undo và `[S]` Lưu JSON (đoạn chưa xem luôn giữ `UNKNOWN`; chỉ xác nhận hoàn chỉnh khi đã xem hết video và không còn đoạn chưa đóng):

```powershell
# 1) Gán nhãn Dev 001 (113.4s)
.\.venv\Scripts\python.exe -m src.evaluation.rgb_annotator --video data/local_rgb/dev/videos/rgb_dev_s01_001.mp4 --split dev

# 2) Gán nhãn Dev 002 (96.5s)
.\.venv\Scripts\python.exe -m src.evaluation.rgb_annotator --video data/local_rgb/dev/videos/rgb_dev_s01_002.mp4 --split dev

# 3) Gán nhãn Test 001 (91.0s — chỉ dùng đánh giá cuối cùng, không dùng tuning)
.\.venv\Scripts\python.exe -m src.evaluation.rgb_annotator --video data/local_rgb/test/videos/rgb_test_s01_001.mp4 --split test
```

## 7. Lệnh chạy đánh giá offline (Method A EAR vs Method B Frozen SVM)
```powershell
# Đánh giá một phiên RGB đã gán nhãn
.\.venv\Scripts\python.exe -m src.evaluation.rgb_eval `
  --annotation data/local_rgb/dev/annotations/rgb_dev_s01_001.json `
  --out artifacts/evaluation/rgb_dev_s01_001_report.json

# Thử nghiệm ứng viên ROI padding trên tập DEV (tuyệt đối không chạy tuning trên TEST)
.\.venv\Scripts\python.exe -m src.evaluation.rgb_eval `
  --annotation data/local_rgb/dev/annotations/rgb_dev_s01_001.json `
  --roi-padding 1.35 `
  --out artifacts/evaluation/rgb_dev_s01_001_pad135.json
```

## 8. Quy tắc khớp sự kiện & chỉ số báo cáo
- **Khớp sự kiện (1-to-1 greedy max-overlap, tách dung sai theo loại sự kiện):**
  - **Blink ngắn:** dung sai **`±0.15s`** (tránh ghép nhầm các blink liên tiếp gần nhau).
  - **Nhắm mắt kéo dài (`>= 1.2s`):** dung sai **`±0.35s`**.
  - Báo cáo `Precision`, `Recall`, `Count Error`, `Missed Events`, `False Alarms/phút`, `Detection Delay` (median), `Recovery Delay` (median).
- **Không ẩn `UNKNOWN`:** Báo cáo đồng thời `valid_coverage`, `unknown_rate`, `accuracy_on_covered`, `accuracy_penalizing_unknown`, `Macro F1`, `CLOSED FNR`, `OPEN FPR`, ma trận nhầm lẫn và ma trận bất đồng EAR vs SVM.
