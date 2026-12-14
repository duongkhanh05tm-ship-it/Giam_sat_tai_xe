# PROGRESS — Theo dõi tiến độ dự án Giam_Sat_Tai_Xe (Nhóm 13)

| Giai đoạn | Mã nhiệm vụ | Trạng thái | Checkpoint | Sản phẩm chính |
|---|---|---|---|---|
| 1. Nghiên cứu mã nguồn mở & kiểm toán môi trường | `DMS-RESEARCH-01` | Hoàn thành (đã duyệt có điều chỉnh R01–R08) | `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS` | `docs/research/REPOSITORY_REVIEW.md` |
| 2. Clone nền tảng MIT, chuyển MediaPipe Tasks API & tích hợp EAR baseline | `DMS-BASE-01` | Hoàn thành (chờ manual seated verification) | `DMS_BASE_01_PENDING_MANUAL_VERIFICATION` | `main.py`, `src/*`, `configs/baseline_config.json`, `tests/*`, `THIRD_PARTY_NOTICES.md`, `docs/implementation/BASELINE_INTEGRATION.md` |
| 2b. Sửa lỗi runtime thực tế + cải thiện cửa sổ OpenCV & phát hiện frame đen | `DMS-BASE-02` | Sẵn sàng review (chờ Owner xác minh trực tiếp trên webcam) | `DMS_BASE_02_READY_FOR_REVIEW` | Hotfix `src/alert_system.py`, hiển thị trạng thái calibration HUD & letterbox resize/fullscreen (`src/hud.py`, `src/pipeline.py`), phân biệt `CAMERA_BLACK_FRAME` vs `TRACKING_LOST`, log traceback, 7 tests mới |
| 3. Huấn luyện HOG + Linear SVM (MRL Eye Dataset, subject-independent) | *(Chưa giao)* | Chưa bắt đầu | — | Pipeline training + đánh giá MRL + model serialization |
| 4. Tích hợp Eye ROI + Hybrid Fusion (A/B/C/D) & Thực nghiệm đánh giá | *(Chưa giao)* | Chưa bắt đầu | — | So sánh định lượng frame-level, event-level, FPS |
| 5. Hoàn thiện UI/UX (định hướng **PySide6 Desktop Monitoring Dashboard**) & Báo cáo học phần | *(Chưa giao)* | Chưa bắt đầu | — | Giao diện desktop PySide6 & báo cáo bảo vệ Nhóm 13 |

## Ghi chú gần nhất (`2026-12-14`)

- **`DMS-BASE-02` (Hotfix + Bổ sung Owner):**
  - Xác định và sửa nguyên nhân gốc lỗi `ValueError: The truth value of an array with more than one element is ambiguous` tại `src/alert_system.py` dòng 127 (`wave = self._tones.get(level) or self._tones.get(1)` -> kiểm tra `is None`), đồng thời đẩy `sounddevice.play()` sang luồng nền có khóa (giảm độ trễ gọi `trigger()` từ `~826 ms` xuống `0.58 ms`).
  - Nâng cấp cửa sổ OpenCV baseline: `cv2.namedWindow(..., WINDOW_NORMAL | WINDOW_KEEPRATIO)` cho phép thay đổi kích thước, maximize và bật/tắt fullscreen bằng phím `f`, kết hợp `fit_frame_to_window()` (letterboxing) bảo toàn tuyệt đối tỷ lệ khung hình, không làm biến dạng ảnh/landmark/HUD.
  - Bổ sung `is_black_frame()` và trạng thái `CAMERA_BLACK_FRAME` (sau `>= 1.0s` frame đen kéo dài) để phân biệt lỗi shutter/nguồn đen với `TRACKING_LOST` (vẫn tuân thủ R03, không cộng thời gian nhắm mắt).
  - Ghi nhận định hướng UI/UX tương lai là **PySide6 Desktop Monitoring Dashboard** (chưa cài đặt PySide6 hay thay đổi giao diện baseline trong nhiệm vụ này).
  - Kiểm thử tự động: **`27/27` tests PASS**, chờ Owner chạy manual seated smoke test trực tiếp trên webcam.
