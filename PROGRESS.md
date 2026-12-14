# PROGRESS — Theo dõi tiến độ dự án Giam_Sat_Tai_Xe (Nhóm 13)

| Giai đoạn | Mã nhiệm vụ | Trạng thái | Checkpoint | Sản phẩm chính |
|---|---|---|---|---|
| 1. Nghiên cứu mã nguồn mở & kiểm toán môi trường | `DMS-RESEARCH-01` | Hoàn thành (đã duyệt có điều chỉnh R01–R08) | `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS` | `docs/research/REPOSITORY_REVIEW.md` |
| 2. Clone nền tảng MIT, chuyển MediaPipe Tasks API & tích hợp EAR baseline | `DMS-BASE-01` | Hoàn thành (chờ manual seated verification) | `DMS_BASE_01_PENDING_MANUAL_VERIFICATION` | `main.py`, `src/*`, `configs/baseline_config.json`, `tests/*`, `THIRD_PARTY_NOTICES.md`, `docs/implementation/BASELINE_INTEGRATION.md` |
| 2b. Sửa lỗi runtime thực tế + cải thiện cửa sổ OpenCV & phát hiện frame đen | `DMS-BASE-02` | Đã sửa & tích hợp (gộp xác minh thủ công với `DMS-BASE-03`) | `DMS_BASE_02_READY_FOR_REVIEW` | Hotfix `src/alert_system.py`, letterbox resize/fullscreen, `CAMERA_BLACK_FRAME` |
| 2c. Adaptive calibration, tăng cấp cảnh báo 3 mức & cơ chế recovery | `DMS-BASE-03` | Sẵn sàng review (chờ Owner xác minh trực tiếp trên webcam) | `DMS_BASE_03_READY_FOR_REVIEW` | Adaptive calibration (`max 10s`, phím `c`), 3-level single-worker audio (`1.2s/2.0s/4.0s`), recovery `0.5s`, bounded evidence, episode tracking, 34/34 tests PASS |
| 3. Huấn luyện HOG + Linear SVM (MRL Eye Dataset, subject-independent) | *(Chưa giao)* | Chưa bắt đầu | — | Pipeline training + đánh giá MRL + model serialization |
| 4. Tích hợp Eye ROI + Hybrid Fusion (A/B/C/D) & Thực nghiệm đánh giá | *(Chưa giao)* | Chưa bắt đầu | — | So sánh định lượng frame-level, event-level, FPS |
| 5. Hoàn thiện UI/UX (định hướng **PySide6 Desktop Monitoring Dashboard**) & Báo cáo học phần | *(Chưa giao)* | Chưa bắt đầu | — | Giao diện desktop PySide6 & báo cáo bảo vệ Nhóm 13 |

## Ghi chú gần nhất (`2026-12-14`)

- **`DMS-BASE-03` (Adaptive Calibration, 3-Level Escalation & Recovery):**
  - Phân tích forensic [session_20261214_192556_173.csv](logs/session_20261214_192556_173.csv) xác định 3 nguyên nhân gốc: (1) calibration cố định 3s khởi chạy trước khi tracking ổn định nên dừng ở `20/25` mẫu; (2) `closure_evidence_sec` không có trần và không reset khi mở mắt ổn định khiến cảnh báo kéo dài thêm >5 giây sau khi đã mở mắt (`11.80s -> 1.18s`); (3) sinh thread mới mỗi lần `trigger()` và `clear()` không dừng `sd.stop()` hay hủy token cũ.
  - Đã nâng cấp `BaselineCalibrator` chờ tracking ổn định (`5` frame liên tiếp), tự kéo dài đến tối đa `10.0s` để đủ `25` mẫu, không cộng thời gian nhắm mắt khi đang calibration, và hỗ trợ hiệu chuẩn lại bằng phím `c`.
  - Đã thiết kế lại `AlertSystem` với đúng **1 worker thread có giới hạn**, 1-slot trạng thái mới nhất + `generation` token + `sd.stop()` khi `clear()`, hỗ trợ tăng cấp 3 mức (`L1 >= 1.2s` / 1 bíp / 2.0s, `L2 >= 2.0s` / 2 bíp / 1.0s, `L3 >= 4.0s` / 3 bíp nhanh / 0.5s) với độ trễ gọi `0.005–0.023 ms`.
  - Đã bổ sung cơ chế phục hồi sau `0.5s` mở mắt ổn định (`recovery_open_sec`), giới hạn trần `evidence_cap_sec = 6.0s`, ngừng lên lịch âm thanh ngay khi mắt `OPEN`, và tách `episode_count` lịch sử (1 lần nhắm mắt liên tục = 1 episode).
  - Kiểm thử tự động: **`34/34` tests PASS** (`5.225s`). Chờ Owner kiểm thử trực tiếp khi ngồi trước webcam.
