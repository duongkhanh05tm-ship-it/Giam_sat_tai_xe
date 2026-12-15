# Ảnh giao diện DMS-UI-02

Ảnh chụp trực tiếp cửa sổ PySide6 qua `QWidget.grab()` trên Qt offscreen, hệ số 1,00. Xem [biên bản kiểm chứng](../../../docs/evaluation/DMS_UI_02.md).

## So sánh viền mắt

Cùng khung 115 từ tệp mô phỏng. Tỷ lệ ảnh được giữ nguyên khi kích thước vùng camera thay đổi.

| Bản trước · a549c97 | UI-02 · Muted Teal 72% |
|---|---|
| [![Viền trước](before_1366x768.png)](before_1366x768.png) | [![Viền sau](live_1366x768.png)](live_1366x768.png) |

Các vùng 224 × 88 bên dưới được chụp trực tiếp từ cùng vị trí trên canvas. Chúng chỉ khác độ đục của nét vẽ.

| 65% | 72% · mặc định | 80% |
|---|---|---|
| ![65%](eyes_65.png) | ![72%](eyes_72.png) | ![80%](eyes_80.png) |

## Năm màn hình và trạng thái

| Màn hình | 1366 × 768 | 1920 × 1080 |
|---|---|---|
| Camera chờ | [Mở ảnh](idle_1366x768.png) | [Mở ảnh](idle_1920x1080.png) |
| Giám sát · Tổng quan | [Mở ảnh](live_1366x768.png) | [Mở ảnh](live_1920x1080.png) |
| Giám sát · Kỹ thuật | [Mở ảnh](technical_1366x768.png) | [Mở ảnh](technical_1920x1080.png) |
| Nhắc nhở cấp 1 | [Mở ảnh](alert_l1_1366x768.png) | [Mở ảnh](alert_l1_1920x1080.png) |
| Cảnh báo cấp 2 | [Mở ảnh](alert_1366x768.png) | [Mở ảnh](alert_1920x1080.png) |
| Cảnh báo cấp 3 | [Mở ảnh](alert_l3_1366x768.png) | [Mở ảnh](alert_l3_1920x1080.png) |
| Đang phân tích video | [Mở ảnh](video_1366x768.png) | [Mở ảnh](video_1920x1080.png) |
| Tổng kết khi hết video | [Mở ảnh](eof_1366x768.png) | [Mở ảnh](eof_1920x1080.png) |
| Lịch sử phiên | [Mở ảnh](history_1366x768.png) | [Mở ảnh](history_1920x1080.png) |
| Thống kê | [Mở ảnh](stats_1366x768.png) | [Mở ảnh](stats_1920x1080.png) |
| Cài đặt | [Mở ảnh](settings_1366x768.png) | [Mở ảnh](settings_1920x1080.png) |

## Nguồn và phạm vi sử dụng

- Tác giả ảnh mô phỏng là **Simuletic**, [Driver Drowsiness Detection Monitoring Dataset](https://www.kaggle.com/datasets/simuletic/driver-drowsiness-detection-monitoring-dataset). Các ảnh chứa nội dung Simuletic được chia sẻ theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Ảnh đã được cắt ngang, lặp và sắp xếp lại theo thời gian, rồi hiển thị cùng giao diện và viền mắt. Không ngụ ý tác giả gốc bảo trợ ứng dụng.
- [Công cụ chụp](../../../src/evaluation/capture_ui.py) tạo video MJPG 400 khung, 25 FPS trong thư mục tạm từ các ảnh đã có. Màn Giám sát nhận tệp thay camera. Màn Video dùng cùng tệp. Cả hai phiên chạy qua worker và `MonitoringEngine`, mỗi phiên 400/400 khung, hai chớp mắt và một sự kiện mắt đi qua ba cấp. Lịch sử và Thống kê đọc hai CSV thật phát sinh trong lần chụp. Cả hai nguồn được ghi là Video.
- Trong lúc chụp một trạng thái ở hai kích thước, công cụ giữ khung hiển thị để ảnh so sánh nhất quán. FPS trong ảnh chỉ minh họa. Không dùng chuỗi đã chỉnh thời gian để đánh giá độ chính xác, độ trễ hoặc hiệu quả cảnh báo.
- Không dùng camera, ảnh cá nhân hoặc loa. Tệp video và CSV tạm được dọn sau khi đóng cửa sổ. Chạy `python -m src.evaluation.capture_ui` bằng Python của dự án với Qt offscreen ở 100% trong bản sao riêng để tạo lại ảnh UI-02. Ảnh trước đã lưu từ baseline và được giữ nguyên.
