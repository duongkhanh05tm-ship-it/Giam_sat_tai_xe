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
- Không commit `.venv/`, `_references/`, `datasets/`, `logs/`, video/ảnh cá nhân. Ngoại lệ do Owner duyệt (17/12/2026): commit đúng hai mô hình chạy `models/face_landmarker.task` (Apache-2.0) và `models/eye_state_svm.joblib` để bản clone chạy được ngay; mọi `.task`/`.joblib` khác vẫn bị bỏ qua.

## Quy tắc kiến trúc bắt buộc (R01–R08)

- **R01:** Tách độc lập trạng thái `tracking_status`, `eye_state`, `drowsiness_state`, `head_state`.
- **R02:** Dùng thuật ngữ khoa học (`PROLONGED_EYE_CLOSURE`, `DROWSINESS_WARNING`, `DISTRACTION_WARNING`, `TRACKING_LOST`); không tuyên bố phát hiện "microsleep" hay người dùng đã ngủ chỉ từ camera.
- **R03:** Không cộng thời gian mất tracking vào thời gian nhắm mắt; không coi `UNKNOWN` là `CLOSED`.
- **R04:** Cá nhân hóa EAR bằng median + kiểm tra mẫu hợp lệ; ngưỡng cấu hình hiện tại là ngưỡng thử nghiệm.
- **R05:** Hỗ trợ hiệu chỉnh góc đầu trung tính; cảnh báo head pose giữ ở trạng thái experimental (tắt mặc định) đến khi kiểm chứng thực nghiệm.
- **R06:** Huấn luyện HOG + Linear SVM giai đoạn sau bắt buộc chia tập theo `subject_id` (person-disjoint).
- **R07:** Log đủ dữ liệu theo thời gian/sự kiện; không tạo số liệu benchmark giả.
- **R08:** Giữ phạm vi gọn gàng cho học phần; không thêm YOLO, LSTM, PyTorch, TensorFlow, FastAPI, Streamlit.

## Engineering Skills tích hợp (Project-Level — `.agents/skills/`)

Hai skill gốc do Owner cung cấp được đặt tại `.agents/skills/` (phạm vi project-level, độc lập hoàn toàn với các dự án khác; **mọi quy tắc R01–R08 và cấu hình đóng băng của `Giam_Sat_Tai_Xe` luôn có độ ưu tiên cao hơn**):

1. **`clean-code-engineering`** (`.agents/skills/clean-code-engineering/SKILL.md`):
   - **Áp dụng cho:** Python, Computer Vision, Machine Learning, tiền xử lý dữ liệu, suy luận mô hình, đa luồng (bounded worker/timeout/cleanup), quản lý cấu hình tập trung, xử lý lỗi tường minh (không nuốt exception), kiểm thử tự động (RED→GREEN cho bugfix quan trọng) và ứng dụng desktop PySide6 trong tương lai.
   - **Quy tắc trọng tâm:** Tách mức **MUST / SHOULD / EXCEPTION**; không tạo phụ thuộc vòng tròn; một chủ thể duy nhất cho mỗi quy tắc nghiệp vụ (không duplicate preprocessing/logic); đo bottleneck trước khi tối ưu và gắn nhãn bằng chứng `MEASURED` / `ESTIMATED` / `NOT_VERIFIED`; mọi cache đều phải có owner, giới hạn kích thước và luật invalidation; review gate `BLOCK` / `WARNING` / `PASS` theo baseline + ratchet (không refactor hàng loạt ngoài phạm vi); tài liệu chung áp dụng: `references/architecture.md`, `references/performance.md`, `references/review-gate.md`, `references/ui-simplicity.md`.
   - **Không áp dụng:** Các tài liệu/quy tắc đặc thù Java Spring Boot (`java-spring.md`), React/Vite (`react-vite.md`), Konva/Canvas 2D web (`konva-canvas.md`), MySQL (`sql-mysql.md`), CSS/npm/Maven (`css-and-deps.md`, các lệnh npm/mvn trong `checks.md`).

2. **`ui-ux-pro-max`** (`.agents/skills/ui-ux-pro-max/SKILL.md`):
   - **Áp dụng chọn lọc cho Desktop Monitoring Dashboard (PySide6 tương lai & HUD chẩn đoán):** Phân cấp thị giác (visual hierarchy), typography (kích thước dễ đọc, số tabular/monospace cho đồng hồ & chỉ số thời gian thực), hệ màu ngữ nghĩa có độ tương phản ≥ 4.5:1 (light/dark độc lập, không dựa duy nhất vào màu sắc cho cảnh báo), accessibility (focus, phím tắt, nhãn rõ ràng), bố cục dashboard có mật độ hợp lý & responsive theo kích thước cửa sổ desktop, thiết kế tương tác phản hồi nhanh, trực quan hóa cảnh báo và biểu đồ dữ liệu (`--domain ux`, `--domain color`, `--domain typography`, `--domain chart`).
   - **Không áp dụng:** Các quy tắc đặc thù web/mobile như React, HTML, CSS, Tailwind, SEO, Next.js/Vue/Angular/Laravel, GSAP, mobile safe-area/notch/bottom-nav/haptics/Dynamic Type, hoặc cài thêm gói web icon (`@phosphor-icons/react`).

## Lệnh kiểm tra nhanh

```powershell
# Chạy toàn bộ unit & integration tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Chạy smoke test headless (không mở GUI)
.\.venv\Scripts\python.exe main.py --source 0 --headless --no-log --no-audio --max-frames 15
```
