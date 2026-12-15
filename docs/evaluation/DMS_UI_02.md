# DMS-UI-02 · Bàn giao giao diện desktop

Nhóm 13 · Bài báo cáo kết thúc học phần Học máy · 15/12/2026

**DMS_UI_02_READY_FOR_REVIEW** · Nhánh cục bộ `dms-ui-02` từ `a549c97` ([QA-01](HANDOVER_QA_01.md) đã duyệt kèm cảnh báo). **WARNING** về FPS 720p và khởi động. Benchmark Windows của bản cuối là **PARTIAL** theo yêu cầu dừng của Owner.

## Giao diện

[26 ảnh chụp Qt ở 1366×768 và 1920×1080](../../artifacts/ui_screenshots/ui_02/README.md) dùng dữ liệu giả lập Simuletic qua ứng dụng thật. Tệp mô phỏng thay camera. FPS trong ảnh chỉ minh họa.

- **Giám sát** giữ tỷ lệ camera, tách Tổng quan và Kỹ thuật. Dải cảnh báo có chữ nằm ngoài khuôn mặt, cập nhật theo khung nhận được. Chỉ số phụ cập nhật ở 5 Hz.
- **Video** có tiến trình theo thời gian nguồn, hai chế độ phát và tổng kết khi hết tệp.
- **Lịch sử** lọc phiên và xuất TXT. **Thống kê** tách sự kiện khỏi mẫu log và giữ khoảng trống dữ liệu thiếu. **Cài đặt** nhóm tùy chọn, giữ thuật toán chỉ đọc và R05 mặc định tắt.

[Trước](../../artifacts/ui_screenshots/ui_02/before_1366x768.png) và [sau](../../artifacts/ui_screenshots/ui_02/live_1366x768.png) ở khung 115. So sánh 65%, 72%, 80% và chọn **Muted Teal `#65B8A6` ở 72%**. Viền khử răng cưa 1,25–1,88 px thiết bị ở DPI 100–150%, đồng bộ camera và hai ROI. Không đổi màu theo chớp mắt thường, không nhấp nháy, có thể tắt viền.

## Kiểm chứng

- [175/175 test trong 72,015 giây](../../artifacts/evaluation/ui_02/verification.json), gồm 23 test mới. `pip check` không có xung đột, **13/13 SHA-256** khớp bản nền. Không thay đổi đầu vào, suy luận, model hay ngưỡng đóng băng.
- [Dev](../../artifacts/evaluation/ui_02/dev_parity.json) khớp 3.578/3.578 khung CLI và desktop trong 6 ca gồm ngày, đêm, lỗi hiệu chuẩn, mất dấu và L1–L3. Đây là kiểm tra tính đồng nhất. Cả hai cùng báo 3 sự kiện mắt ở `nit_s14_3086` dù nhãn chỉ ghi 3 đợt ngáp.
- [126 tổ hợp bố cục](../../artifacts/evaluation/ui_02/layout.json) không phát hiện tràn ngang. Windows 125% có thể giới hạn cửa sổ yêu cầu 1920×1080 còn 1539×844 pixel logic.

## Hiệu năng

**Windows Native · PARTIAL** · [Bản nền](../../artifacts/evaluation/ui_02/before_windows.json) đủ 24/24. [UI-02](../../artifacts/evaluation/ui_02/after_windows.json) lưu 11/24 kết quả từ console, không tính lượt 12 bị dừng. Bảng so sánh vòng đầu trên cùng video Dev 720p, 180 khung, chạy tuần tự. Kích thước là giá trị yêu cầu. Cả bốn cấu hình dưới 30 FPS.

| Cửa sổ yêu cầu · chế độ | FPS trước → sau | Vẽ p50 trước → sau (ms) |
|---|---:|---:|
| 1366×768 · Tổng quan | 22,09 → 29,60 | 7,91 → 3,41 |
| 1366×768 · Kỹ thuật | 19,69 → 22,68 | 10,74 → 4,50 |
| 1920×1080 · Tổng quan | 25,95 → 23,24 | 7,61 → 4,76 |
| 1920×1080 · Kỹ thuật | 23,59 → 26,29 | 10,21 → 4,93 |

[Offscreen trước](../../artifacts/evaluation/ui_02/before_offscreen.json) và [sau](../../artifacts/evaluation/ui_02/after_offscreen.json) đủ 24 lượt mỗi bản. Số cấu hình đạt trung vị 30 FPS tăng từ 3/8 lên 8/8. [Ma trận cũ](../../artifacts/evaluation/ui_02/initial/) được lưu riêng.

[Đo riêng trước](../../artifacts/evaluation/ui_02/before_profile_windows.json) và [sau](../../artifacts/evaluation/ui_02/after_profile_windows.json) ở Tổng quan 720p ghi nhận trung vị vẽ nét mắt tăng 0,046 → 0,328 ms, chuyển QImage giảm 1,383 → 0,620 ms. Có lần khởi tạo MediaPipe mất 7–10 giây. Chưa kiểm chứng webcam, loa, độ trễ cảnh báo thực tế hoặc mức mỏi mắt lâu dài. Không chạy lại soak hay đối chiếu đủ 36 video.

## Phạm vi commit

- `src/ui/` gồm `icons.py`, `main_window.py`, `theme.py`, `views_monitoring.py`, `views_analytics.py`, `views_settings.py`, `widgets.py`, `worker.py`.
- `src/evaluation/` gồm `capture_ui.py`, `profile_desktop.py`, `run_handover_parity.py`, `run_ui_benchmark.py`, `run_ui_parity.py`.
- `tests/test_dms_ui_02.py`, `README.md`, `PROGRESS.md`, biên bản này và bằng chứng trong `artifacts/evaluation/ui_02/`, `artifacts/ui_screenshots/ui_02/`.

Chờ Project Lead và Owner review. Không merge master hoặc push GitHub.
