# DMS-DEMO-01 · Chuẩn bị trình diễn

**DMS_DEMO_01_READY_FOR_REVIEW** · Nhóm 13 · 15/12/2026 · Nhánh `dms-demo-01` từ UI-02 `762c758`.

Mở `run.bat` → **Giám sát trực tiếp** → **Camera 0** → **Bắt đầu giám sát**. Khi có dòng **Xem trước camera · Chưa giám sát**, ảnh đang chạy nhưng hệ thống chưa suy luận hoặc phát cảnh báo. Khi bắt đầu hiệu chuẩn, nhìn thẳng và mở mắt tự nhiên. Bộ [6 video Dev](../../data/demo_videos/README.md) đã có trên máy, kèm mốc minh họa và giấy phép.

## Từ nút Bắt đầu tới hình đầu tiên

**MEASURED** · Webcam vật lý 0 trên Windows, Qt offscreen, âm thanh và nhật ký tắt. Mỗi lượt dùng tiến trình mới, đo từ nút Bắt đầu sau khi cửa sổ đã dựng. Cùng camera và cấu hình 640×480. [Số đo gốc](../../artifacts/evaluation/demo_01/startup.json) · [Công cụ](../../src/evaluation/measure_camera_startup.py).

| Công đoạn, giây | MSMF trước 1 | Trước 2 | MSMF sau 1 | Sau 2 |
|---|---:|---:|---:|---:|
| Mở và cấu hình webcam | 16,937 | 16,228 | 0,618 | 0,436 |
| Lệnh đọc khung đầu | 0,384 | 0,232 | 0,514 | 0,247 |
| Từ Bắt đầu đến nhận ảnh | 27,386 | 23,751 | 1,132 | 0,683 |
| **Từ Bắt đầu đến Qt vẽ ảnh** | **27,438** | **23,797** | **1,143** | **0,700** |
| Khởi tạo MediaPipe | 10,057 | 7,283 | 10,142 | 0,067 |
| Nạp SVM | 0,007 | 0,006 | 0,011 | 0,009 |
| Từ Bắt đầu đến suy luận đầu tiên | 27,387 | 23,752 | 11,324 | 0,799 |
| Hiệu chuẩn mắt từ đầu suy luận | 3,140 | 3,156 | 3,203 | 3,154 |

**Nguyên nhân chính** là mở và cấu hình MSMF, trước đây còn phải đợi MediaPipe trước khi mở webcam. Hai lượt gốc chậm hơn con số 15 giây Owner quan sát. Hiệu chuẩn diễn ra sau khi bắt đầu xử lý, không làm chậm khung xem trước. Các dòng có thời gian chồng nhau.

- `run.bat` đặt `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` trong phạm vi launcher nếu chưa được cấu hình. Giữ lựa chọn backend tự động, bỏ qua thao tác đặt lại đúng độ phân giải đã có. Hai thay đổi được đo cùng nhau. Nếu chạy Python trực tiếp, đặt biến này trước khi mở tiến trình để có cùng cấu hình.
- Worker mở camera đúng một lần. Trong lúc một luồng phụ khởi tạo engine duy nhất, worker tiếp tục đọc ảnh vào bộ đệm một khung của UI-02. Hình xem trước không vào log, hiệu chuẩn hoặc bộ phát hiện. Đồng hồ phiên bắt đầu lại trước suy luận. Nút Dừng trả camera và chờ lời gọi khởi tạo đang chạy kết thúc.
- **WARNING** · DirectShow cho hình sau 1,57 giây trong lần đối chứng ban đầu. Bốn lượt thử trung gian có ba lỗi đọc và một lần hiệu chuẩn không thành công. Không chọn DirectShow. Hai lượt MSMF cuối đều có hình dưới 3 giây, cùng đạt hiệu chuẩn. Một lần vẫn chờ MediaPipe hơn 10 giây trước khi theo dõi được.
- **NOT_VERIFIED** · Thời gian hiển thị vật lý trên màn hình, loa, độ trễ cảnh báo trong thực tế và các camera khác. Mẫu nhỏ, không đảm bảo tốc độ mọi lần mở.

## Kiểm chứng và dữ liệu

- [Một lượt hồi quy cuối](../../artifacts/evaluation/demo_01/verification.json) đạt **180/180** trong **75,223 giây**. Năm test mới kiểm tra xem trước, Dừng, lỗi camera, lỗi mô hình, bàn giao sang hiệu chuẩn và mốc thời gian. **13/13 SHA-256** khớp danh sách tại `762c758:tests/test_dms_ui_01.py`. Giữ nguyên H3a, C1, SVM, P2, ngưỡng và thời lượng hiệu chuẩn.
- [Kiểm kê và SHA-256](../../artifacts/evaluation/demo_01/videos.json) gồm 141 tệp video cục bộ, trong đó NITYMED 126, Eyeblink8 8, Talking Face 1 và Simuletic 6. Chọn 6 trong 30 video thật đăng ký Dev. Bản sao khớp từng byte, Git chỉ nhận README trong thư mục demo. Kết quả dự kiến dựa trên nhãn và bằng chứng cũ.
- Không tải dữ liệu, chạy Locked, soak, đối chiếu toàn video hoặc benchmark diện rộng. Không merge master hoặc push.
