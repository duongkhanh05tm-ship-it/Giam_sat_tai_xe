# PROGRESS — Theo dõi tiến độ dự án Giam_Sat_Tai_Xe (Nhóm 13)

| Giai đoạn | Mã nhiệm vụ | Trạng thái | Checkpoint | Sản phẩm chính |
|---|---|---|---|---|
| 1. Nghiên cứu mã nguồn mở & kiểm toán môi trường | `DMS-RESEARCH-01` | Hoàn thành (đã duyệt có điều chỉnh R01–R08) | `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS` | `docs/research/REPOSITORY_REVIEW.md` |
| 2. Clone nền tảng MIT, chuyển MediaPipe Tasks API & tích hợp EAR baseline | `DMS-BASE-01` | Hoàn thành (chờ manual seated verification) | `DMS_BASE_01_PENDING_MANUAL_VERIFICATION` | `main.py`, `src/*`, `configs/baseline_config.json`, `tests/*`, `THIRD_PARTY_NOTICES.md`, `docs/implementation/BASELINE_INTEGRATION.md` |
| 2b. Sửa lỗi runtime thực tế khi kích hoạt cảnh báo âm thanh | `DMS-BASE-02` | Sẵn sàng review (chờ Owner xác minh trực tiếp trên webcam) | `DMS_BASE_02_READY_FOR_REVIEW` | Hotfix `src/alert_system.py`, hiển thị trạng thái calibration HUD (`src/hud.py`), log traceback (`src/pipeline.py`, `main.py`), 3 regression/integration tests mới |
| 3. Huấn luyện HOG + Linear SVM (MRL Eye Dataset, subject-independent) | *(Chưa giao)* | Chưa bắt đầu | — | Pipeline training + đánh giá MRL + model serialization |
| 4. Tích hợp Eye ROI + Hybrid Fusion (A/B/C/D) & Thực nghiệm đánh giá | *(Chưa giao)* | Chưa bắt đầu | — | So sánh định lượng frame-level, event-level, FPS |
| 5. Hoàn thiện UI/UX & Báo cáo học phần | *(Chưa giao)* | Chưa bắt đầu | — | Giao diện hoàn chỉnh & báo cáo bảo vệ Nhóm 13 |

## Ghi chú gần nhất (`2026-12-14`)

- **`DMS-BASE-02` (Hotfix):** Đã xác định nguyên nhân gốc lỗi `ValueError: The truth value of an array with more than one element is ambiguous` tại `src/alert_system.py` dòng 127 (`wave = self._tones.get(level) or self._tones.get(1)` — toán tử `or` ép `bool(np.ndarray)` khi `level=1` kích hoạt âm thanh lần đầu sau khi nhắm mắt đủ `1.2s`).
- Đã sửa sang kiểm tra `if wave is None:` và đẩy lệnh `sounddevice.play()` sang luồng nền có khóa `self._play_lock` (giảm độ trễ gọi `trigger()` trên Windows từ `~826 ms` xuống `0.58 ms`).
- Bổ sung ghi traceback đầy đủ khi có lỗi không mong muốn (`src/pipeline.py`, `main.py`) và hiển thị rõ trạng thái `CAL:OK` / `CAL:FAIL->DEF` trên HUD (`src/hud.py`).
- Kiểm thử tự động: **`23/23` tests PASS** (`10.463s`), bao gồm regression test tái hiện chính xác lỗi cũ và integration test trên ảnh khuôn mặt thật công khai (`skimage.data.astronaut`, 478 landmarks, `faces_detected >= 18/25`, calibration `OK`, `TRACKING_LOST` + recovery). Manual seated smoke test trên webcam thật cần Owner chạy lại để xác nhận cảnh báo hình ảnh & âm thanh thực tế.
