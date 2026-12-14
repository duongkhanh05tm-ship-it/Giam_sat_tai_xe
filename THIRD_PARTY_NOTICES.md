# THIRD-PARTY NOTICES AND ATTRIBUTION

Dự án **Giam_Sat_Tai_Xe** (Nhóm 13 — Báo cáo kết thúc học phần Học máy) kế thừa có chọn lọc mã nguồn từ các repository mã nguồn mở có giấy phép MIT hợp lệ và sử dụng các thư viện/model chuẩn dưới giấy phép permissive. Toàn bộ thông báo bản quyền gốc được giữ nguyên theo đúng nghĩa vụ giấy phép.

---

## 1. Bảng phân loại nguồn gốc thành phần (REUSED / ADAPTED / NEW / REFERENCE ONLY)

| Thành phần trong dự án | Phân loại | Nguồn gốc | Tác giả / Copyright Holder | Commit SHA / Phiên bản | Giấy phép | File/Chức năng kế thừa & Chỉnh sửa đã thực hiện |
|---|---|---|---|---|---|---|
| `src/face_metrics.py` | **ADAPTED** | [A1: AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | Copyright (c) 2026 Murugavel J | `0863f68d29bc67cc84259d56567799db9bcac574` | MIT | Kế thừa `utils/face_metrics.py` (`eye_aspect_ratio`, `head_pose_angles`, chỉ số landmark MediaPipe). Sửa lỗi hình học `mouth_aspect_ratio` (đổi sang vành môi trong `78-308`, `13-14`, `82-87`, `312-317`), thêm bảo vệ mẫu số 0 cho EAR, sửa tương thích NumPy 2.x và bổ sung `head_pose_from_transform_matrix` dùng `cv2.RQDecomp3x3`. |
| `src/alert_system.py` | **ADAPTED** | [A1: AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | Copyright (c) 2026 Murugavel J | `0863f68d29bc67cc84259d56567799db9bcac574` | MIT | Kế thừa cấu trúc `utils/alert_system.py` (`AlertSystem`, tổng hợp sóng sine NumPy, cooldown thread-safe). Loại bỏ hoàn toàn `pygame` và `time.sleep`/`pygame.time.wait` chặn luồng; chuyển sang `sounddevice` (`blocking=False`) kèm fallback `winsound` không chặn và ưu tiên leo thang mức cảnh báo vượt cooldown mức thấp. |
| `src/session_logger.py` | **ADAPTED** | [A1](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) & [B6: Drowsiness-Detector](https://github.com/kishore1035/Drowsiness-Detector) | Copyright (c) 2026 Murugavel J; Copyright (c) 2026 kishore1035 | A1: `0863f68...` / B6: `960777e3489fa2a2dc731b6195aeb4ab13917232` | MIT | Kế thừa `SessionLogger` từ A1 (`utils/session_logger.py`) và cấu hình `RotatingFileHandler` từ B6 (`main.py` L13-22). Sửa lỗi ghi/flush mọi frame của A1 bằng cơ chế ghi theo chu kỳ/sự kiện + flush định kỳ, bổ sung đóng handler sạch trên Windows, thêm cột R01/R02/R03/R07 và file `.meta.json`. |
| `src/hud.py` | **ADAPTED** | [A1: AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | Copyright (c) 2026 Murugavel J | `0863f68d29bc67cc84259d56567799db9bcac574` | MIT | Kế thừa các hàm vẽ HUD từ `monitor.py` (`draw_filled_rect`, `draw_metric_bar`, `draw_hud`). Sửa lỗi đảo màu thanh EAR (`higher_is_bad=False`), tối ưu `draw_filled_rect` chỉ blend ROI thay vì copy toàn khung hình, hiển thị các trạng thái tách biệt theo R01/R02. |
| `src/pipeline.py` & `main.py` | **ADAPTED** | [A1: AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | Copyright (c) 2026 Murugavel J | `0863f68d29bc67cc84259d56567799db9bcac574` | MIT | Kế thừa cấu trúc vòng lặp giám sát và CLI argparse từ `monitor.py`. Chuyển đổi sang `MediaPipeFaceLandmarker` (Tasks API), tách hiển thị lật gương khỏi khung suy luận, bổ sung `try/finally` giải phóng tài nguyên an toàn và chế độ `--headless`/`--max-frames` cho kiểm thử. |
| `src/analyze_session.py` | **ADAPTED** | [A1: AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | Copyright (c) 2026 Murugavel J | `0863f68d29bc67cc84259d56567799db9bcac574` | MIT | Kế thừa logic phân tích CSV hậu kỳ từ `analyze_session.py`. Cập nhật đọc ngưỡng EAR cá nhân hóa từ CSV (bỏ hardcode `0.25`) và vẽ các chuỗi R02/R03 (`observed_closed_sec`, `closure_evidence_sec`, `TRACKING_LOST`). |
| `src/calibration.py` | **ADAPTED** | [A1](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) & [A4: DrowSim-FYP](https://github.com/esraaH2/DrowSim-FYP) | Copyright (c) 2026 Murugavel J; Copyright (c) 2026 Esra Halboup | A1: `0863f68...` / A4: `b16531f7eb9f97964ca0f8d3b56c23aafafb12ce` | MIT | Kết hợp ý tưởng hiệu chuẩn đầu phiên từ A1 (`monitor.py::calibrate`) và hiệu chuẩn theo `median * 0.75` từ A4 (`server/server4.py` L131-136). Nâng cấp thành trimmed upper median lọc nháy mắt, lưu baseline từng mắt + góc đầu trung tính (R04/R05), có kiểm tra số mẫu tối thiểu và fallback an toàn. |
| `src/model_downloader.py` | **ADAPTED** | [B6: Drowsiness-Detector](https://github.com/kishore1035/Drowsiness-Detector) | Copyright (c) 2026 kishore1035 | `960777e3489fa2a2dc731b6195aeb4ab13917232` | MIT | Kế thừa mẫu tải model bằng `urllib.request` từ `download_model.py`. Chuyển nguồn tải sang `face_landmarker.task` chính thức của MediaPipe và bổ sung hàm tính SHA-256 cục bộ. |
| `tests/test_landmarker_and_io.py` | **ADAPTED** | [A2: somnolence-detection](https://github.com/imprvhub/somnolence-detection) | Copyright (c) 2024 Iván Luna | `a9172a13c993d551bf70c885bd2726cb7e069643` | MIT | Kế thừa ý tưởng kiểm thử camera fail, lỗi đọc frame và xác minh `cap.release()` từ `tests/test_robustness.py` (chuyển sang stdlib `unittest`, bổ sung kiểm thử suy luận MediaPipe Tasks thực tế và end-to-end video file). |
| `src/face_landmarker.py`, `src/video_source.py`, `src/temporal_detector.py`, `src/config.py`, `configs/baseline_config.json`, `tests/test_metrics_and_calibration.py`, `tests/test_temporal_detector.py` | **NEW** | Nhóm 13 (`Giam_Sat_Tai_Xe`) | Nhóm 13 | DMS-BASE-01 | Dự án học phần | Phát triển mới để tương thích `mediapipe==1.3.0` Tasks API, đồng bộ timestamp webcam/video, áp dụng hysteresis theo thời gian thực (tham khảo ý tưởng phân rã từ A4) và thực thi các quy tắc kiến trúc R01–R08. |
| `A3`, `B5`, `B7`, `B8` (trong `REPOSITORY_REVIEW.md`) | **REFERENCE ONLY** | GeekySalami, Practical-CV, VEDANKAR, ANUBprad | Nhiều tác giả | Xem `REPOSITORY_REVIEW.md` | Không có file LICENSE chuẩn | **Không sao chép bất kỳ dòng mã nào.** Chỉ đọc phân tích kỹ thuật trong giai đoạn nghiên cứu. |

---

## 2. Pretrained Model Attribution

- **Model:** MediaPipe Face Landmarker (`face_landmarker.task`, `float16/1`)
- **Publisher:** Google AI Edge / MediaPipe
- **Source URL:** `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`
- **License:** Apache License, Version 2.0
- **Local File (gitignored):** `models/face_landmarker.task` (`3,758,596` bytes)
- **Self-computed SHA-256:** `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` *(tự tính cục bộ sau khi tải; không có checksum công bố chính thức kèm URL để đối chiếu)*

---

## 3. Core Library Licenses (trong `.venv`)

- **OpenCV (`opencv-contrib-python==5.1.0.95`):** Apache-2.0
- **MediaPipe (`mediapipe==1.3.0`):** Apache-2.0
- **NumPy (`2.5.5`), SciPy (`1.18.1`), scikit-learn (`1.10.0`), scikit-image (`0.26.0`), joblib (`1.6.0`), Pandas (`3.1.2`), Seaborn (`0.13.2`), psutil (`7.2.2`):** BSD-3-Clause / BSD-compatible
- **Matplotlib (`3.11.2`):** Matplotlib License (PSF-based)
- **sounddevice (`0.5.6`):** MIT License

---

## 4. Nguyên văn thông báo bản quyền & Giấy phép MIT của các nguồn kế thừa

### 4.1. AI-Driver-Drowsiness-Distraction-Monitor (A1)

```text
MIT License

Copyright (c) 2026 Murugavel J (murugavel03)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4.2. somnolence-detection (A2)

```text
MIT License

Copyright (c) 2024 Iván Luna

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4.3. DrowSim-FYP (A4)

```text
MIT License

Copyright (c) 2026 Esra Halboup

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 4.4. Drowsiness-Detector (B6)

```text
MIT License

Copyright (c) 2026 kishore1035

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
