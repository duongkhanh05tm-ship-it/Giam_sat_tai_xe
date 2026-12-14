# AGENTS.md — Hướng dẫn kỹ thuật cho dự án Giam_Sat_Tai_Xe

## Bối cảnh dự án

- **Dự án:** `Giam_Sat_Tai_Xe` — Bài báo cáo kết thúc học phần Học máy (Nhóm 13).
- **Đề tài:** Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế.
- **Vai trò:** ChatGPT (Project Lead), Người dùng (Owner), Antigravity & Codex (Developers).

## Môi trường & Quy tắc bất biến

- Sử dụng Python tại `D:\Giam_Sat_Tai_Xe\.venv\Scripts\python.exe` (Python 3.12.8, OpenCV 5.1.0, MediaPipe 1.3.0, NumPy 2.5.5, scikit-learn 1.10.0, scikit-image 0.26.0, sounddevice 0.5.6).
- **Không** tự ý downgrade thư viện hoặc cài thêm thư viện ngoài phạm vi khi chưa có phê duyệt.
- **Bắt buộc** dùng MediaPipe Tasks API (`mediapipe.tasks.python.vision.FaceLandmarker`, `RunningMode.VIDEO`); `mp.solutions` không tồn tại trong `mediapipe==1.3.0`.
- Giữ nguyên bản clone trong `_references/` (không chỉnh sửa, không commit).
- Không sửa/ghi đè `docs/research/REPOSITORY_REVIEW.md`.
- Không commit `.venv/`, `_references/`, `models/*.task`, `datasets/`, `logs/`, video/ảnh cá nhân.

## Quy tắc kiến trúc bắt buộc (R01–R08)

- **R01:** Tách độc lập trạng thái `tracking_status`, `eye_state`, `drowsiness_state`, `head_state`.
- **R02:** Dùng thuật ngữ khoa học (`PROLONGED_EYE_CLOSURE`, `DROWSINESS_WARNING`, `DISTRACTION_WARNING`, `TRACKING_LOST`); không tuyên bố phát hiện "microsleep" hay người dùng đã ngủ chỉ từ camera.
- **R03:** Không cộng thời gian mất tracking vào thời gian nhắm mắt; không coi `UNKNOWN` là `CLOSED`.
- **R04:** Cá nhân hóa EAR bằng median + kiểm tra mẫu hợp lệ; ngưỡng cấu hình hiện tại là ngưỡng thử nghiệm.
- **R05:** Hỗ trợ hiệu chỉnh góc đầu trung tính; cảnh báo head pose giữ ở trạng thái experimental (tắt mặc định) đến khi kiểm chứng thực nghiệm.
- **R06:** Huấn luyện HOG + Linear SVM giai đoạn sau bắt buộc chia tập theo `subject_id` (person-disjoint).
- **R07:** Log đủ dữ liệu theo thời gian/sự kiện; không tạo số liệu benchmark giả.
- **R08:** Giữ phạm vi gọn gàng cho học phần; không thêm YOLO, LSTM, PyTorch, TensorFlow, FastAPI, Streamlit.

## Lệnh kiểm tra nhanh

```powershell
# Chạy toàn bộ unit & integration tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Chạy smoke test headless (không mở GUI)
.\.venv\Scripts\python.exe main.py --source 0 --headless --no-log --no-audio --max-frames 15
```
