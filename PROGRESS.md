# PROGRESS — Theo dõi tiến độ dự án Giam_Sat_Tai_Xe (Nhóm 13)

| Giai đoạn | Mã nhiệm vụ | Trạng thái | Checkpoint | Sản phẩm chính |
|---|---|---|---|---|
| 1. Nghiên cứu mã nguồn mở & kiểm toán môi trường | `DMS-RESEARCH-01` | Hoàn thành (đã duyệt có điều chỉnh R01–R08) | `DMS_RESEARCH_01_ACCEPTED_WITH_CORRECTIONS` | `docs/research/REPOSITORY_REVIEW.md` |
| 2. Clone nền tảng MIT, chuyển MediaPipe Tasks API & tích hợp EAR baseline | `DMS-BASE-01` | Sẵn sàng review (chờ manual seated smoke test) | `DMS_BASE_01_READY_FOR_REVIEW` | `main.py`, `src/*`, `configs/baseline_config.json`, `tests/*`, `THIRD_PARTY_NOTICES.md`, `docs/implementation/BASELINE_INTEGRATION.md` |
| 3. Huấn luyện HOG + Linear SVM (MRL Eye Dataset, subject-independent) | *(Chưa giao)* | Chưa bắt đầu | — | Pipeline training + đánh giá MRL + model serialization |
| 4. Tích hợp Eye ROI + Hybrid Fusion (A/B/C/D) & Thực nghiệm đánh giá | *(Chưa giao)* | Chưa bắt đầu | — | So sánh định lượng frame-level, event-level, FPS |
| 5. Hoàn thiện UI/UX & Báo cáo học phần | *(Chưa giao)* | Chưa bắt đầu | — | Giao diện hoàn chỉnh & báo cáo bảo vệ Nhóm 13 |

## Ghi chú gần nhất (`2026-12-14`)

- Đã khởi tạo Git cục bộ tại `D:\Giam_Sat_Tai_Xe` với `.gitignore` đầy đủ.
- Đã clone nguyên trạng 4 repo MIT (`A1`, `A2`, `A4`, `B6`) vào `_references/` đúng commit SHA đã nghiên cứu.
- Đã tải `models/face_landmarker.task` (Apache-2.0, `float16/1`) từ nguồn chính thức Google MediaPipe và kiểm chứng suy luận `RunningMode.VIDEO` trên `mediapipe==1.3.0`.
- Đã kế thừa và nâng cấp nền tảng từ A1 (+ thành phần chọn lọc A2, A4, B6), sửa toàn bộ lỗi MAR/logging/EAR HUD/NumPy 2.x/head-pose 1-frame/audio blocking và áp dụng R01–R08.
- Kết quả kiểm thử tự động: `20/20` unit & integration tests PASS (`9.78s`), headless live webcam smoke test PASS (`15 frames`, `32.60 FPS`). Manual seated GUI & audio smoke test cần Owner chạy trực tiếp.
