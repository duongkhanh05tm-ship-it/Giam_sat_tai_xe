# BÁO CÁO NGHIÊN CỨU MÃ NGUỒN MỞ — DMS-RESEARCH-01

- **Dự án:** `Giam_Sat_Tai_Xe` (Nhóm 13)
- **Đề tài:** Ứng dụng thị giác máy tính trong phát hiện, cảnh báo trạng thái ngủ gật và mất tập trung của tài xế
- **Mã nhiệm vụ:** `DMS-RESEARCH-01` (Research Only — Không triển khai mã nguồn ứng dụng)
- **Ngày lập báo cáo:** 2026-12-14
- **Người thực hiện:** Antigravity (Senior CV/ML/Python Engineer, Open-source Research Engineer, Architecture Reviewer)
- **Phê duyệt & Review:** ChatGPT (Project Lead) và Nhóm 13

### Quy ước gắn nhãn mức độ xác minh (Verification Legend)

Mọi nhận định quan trọng trong báo cáo được phân loại bằng một trong các nhãn sau:

- `[VERIFIED]`: Đã kiểm chứng trực tiếp bằng lệnh thực thi cục bộ, kiểm tra mã nguồn tĩnh tại commit cụ thể hoặc tài liệu chính thức.
- `[PARTIALLY VERIFIED]`: Đã kiểm chứng một phần (ví dụ: đã kiểm tra API signature nhưng chưa chạy inference do chưa tải file model `.task`).
- `[AUTHOR REPORTED]`: Số liệu hoặc tuyên bố do tác giả repository/bài báo công bố; **không phải** kết quả tái kiểm chứng hay kết quả của dự án `Giam_Sat_Tai_Xe`.
- `[PROPOSED]`: Đề xuất kỹ thuật, kiến trúc hoặc quy trình thực nghiệm mới cần Project Lead review và nhóm kiểm chứng thực nghiệm.
- `[UNVERIFIED]`: Thiếu bằng chứng độc lập để khẳng định.
- `[BLOCKED]`: Không thể truy cập hoặc thực thi do rào cản quyền truy cập/môi trường.

---

## 1. Executive Summary

Báo cáo này tổng hợp kết quả kiểm toán môi trường thực tế tại `D:\Giam_Sat_Tai_Xe` và phân tích mã nguồn tĩnh toàn bộ **8 repository mã nguồn mở** (4 Priority A, 4 Priority B) phục vụ thiết kế hệ thống giám sát tài xế `Giam_Sat_Tai_Xe`.

### Phát hiện cốt lõi

1. **Đứt gãy tương thích nghiêm trọng với MediaPipe (`[VERIFIED]`):** Môi trường hiện tại cài đặt `mediapipe==1.3.0`, trong đó **API cũ `mp.solutions` đã bị gỡ bỏ hoàn toàn** (`hasattr(mp, 'solutions') == False`, `from mediapipe import solutions` gây `ImportError`). Toàn bộ **5/5 repository dùng MediaPipe** trong danh sách nghiên cứu (`A1`, `A2`, `A3`, `A4`, `B8`) đều gọi `mp.solutions.face_mesh`, do đó **không thể chạy trực tiếp** trên môi trường hiện tại mà bắt buộc phải viết lại theo **MediaPipe Tasks API (`mediapipe.tasks.python.vision.FaceLandmarker`)**.
2. **Hỗ trợ sẵn của MediaPipe Tasks API (`[PARTIALLY VERIFIED]`):** `FaceLandmarker`, `FaceLandmarkerOptions`, `output_face_blendshapes`, `output_facial_transformation_matrixes` và `RunningMode` (`IMAGE`, `VIDEO`, `LIVE_STREAM`) đều có sẵn và import thành công trong `mediapipe==1.3.0`. Tuy nhiên, chưa có tệp model `.task` trong workspace nên chưa kiểm thử inference đầy đủ.
3. **Không có repository nào đáp ứng đầy đủ yêu cầu HOG + Linear SVM phân loại mắt (`[VERIFIED]`):** Trong 8 repository được khảo sát, các repo dùng `dlib` (`B5`, `B6`, `B7`) chỉ sử dụng HOG + Linear SVM dựng sẵn của `dlib` để **phát hiện khuôn mặt** (face detection), không phải để phân loại trạng thái mắt mở/nhắm. Toàn bộ nhánh **HOG + Linear SVM phân loại ảnh mắt mở/nhắm** trên MRL Eye Dataset cần được nhóm tự huấn luyện và phát triển mới theo đúng phạm vi đề tài.
4. **Phát hiện nhiều lỗi thuật toán và sai lệch README–Code ở mã nguồn tham khảo (`[VERIFIED]`):**
   - `A1` (`murugavel03`): Hàm `mouth_aspect_ratio()` tính khoảng cách giữa landmark `39` và `269` (đều thuộc môi trên, hướng ngang) thay vì khoảng cách dọc mở miệng; điều kiện logging `int(elapsed) % 1 == 0` luôn đúng khiến ghi và `flush()` đĩa mọi frame; `draw_metric_bar()` đảo màu cảnh báo EAR; head distraction cảnh báo ngay sau 1 frame.
   - `A3` (`GeekySalami`): Không có license; README tuyên bố có MAR, Head Pose, `config.py`, `requirements.txt` nhưng mã nguồn thực tế chỉ có 1 file 188 dòng tính EAR đảo ngược (không có epsilon chống chia 0), `time.sleep(3)` chặn main thread và khóa cứng UI Tkinter.
   - `A4` (`esraaH2/DrowSim-FYP`): Có nhiều ý tưởng đáng tham khảo nhất về calibration theo **median**, bộ đếm **hysteresis** (`+1/-2`), tách **person-disjoint split**; tuy nhiên tồn tại bug sai lệch FPS (`TARGET_FPS=10` với `PROCESS_EVERY=2` tức 5 FPS hiệu dụng nhưng vẫn gửi `fps=10.0` lên server) và kiến trúc PyTorch BiLSTM + FastAPI/AWS nằm ngoài phạm vi đề tài.
   - `B8` (`ANUBprad/No-Nap-Drive`): LSTM huấn luyện 100% trên dữ liệu tổng hợp giả lập (`generate_sequence`), file âm thanh `alarm.wav` và `beep.wav` rỗng `0 bytes`, phần lớn tham số `config.yaml` bị bỏ qua trong `app.py`.
5. **Tình trạng giấy phép (`[VERIFIED]`):** Chỉ **4/8 repository** có giấy phép rõ ràng (đều là **MIT**: `A1`, `A2`, `A4`, `B6`). 4 repository còn lại (`A3`, `B5`, `B7`, `B8`) **không có file LICENSE** (mặc định All Rights Reserved; riêng `B8` chỉ ghi một dòng *"academic and educational use only"* trong README) nên **chỉ được dùng ở mức `REFERENCE ONLY` hoặc `REJECT`**, tuyệt đối không sao chép mã nguồn.
6. **Chiến lược âm thanh Windows không cần cài thêm thư viện (`[VERIFIED]`):** Môi trường đã có sẵn `winsound` (thư viện chuẩn Python trên Windows) và `sounddevice==0.5.6` (MIT, đã cài trong `.venv`). Không cần cài `pygame` hay `playsound`.

### Tóm tắt khuyến nghị cho Project Lead

- **Tái sử dụng có chọn lọc (`ADAPT`):** Chỉ cân nhắc chuyển thể một số ý tưởng/công thức sạch từ các repo giấy phép MIT (`A1`, `A2`, `A4`, `B6`) — chủ yếu là cấu trúc `SessionLogger`, khung kiểm thử `pytest`, thuật toán calibration bằng median + bộ đếm hysteresis (chuyển sang đơn vị thời gian thực), và cấu trúc phân tích hậu kỳ `analyze_session`.
- **Tự triển khai mới (`REIMPLEMENT`):** Toàn bộ pipeline `MediaPipe FaceLandmarker Tasks API`, trích xuất ROI mắt, pipeline huấn luyện & suy luận `HOG + Linear SVM` trên MRL Eye Dataset, hệ thống calibration cá nhân hóa có kiểm tra chất lượng, bộ máy trạng thái theo thời gian thực (`time.monotonic()` / video timestamp), ước lượng tư thế đầu bằng `facial_transformation_matrixes` (đối chiếu với `solvePnP`), và quản lý cảnh báo không chặn luồng (`sounddevice`/`winsound`).

---

## 2. Project Scope

### 2.1. Phạm vi chức năng và kỹ thuật (`[VERIFIED]` theo đề bài)

Hệ thống `Giam_Sat_Tai_Xe` là một **dự án học phần** (không phải sản phẩm thương mại hay hệ thống an toàn ô tô đã được chứng nhận), nhận đầu vào từ webcam hoặc tệp video có sẵn để:

- Phát hiện và theo dõi khuôn mặt theo thời gian thực qua **MediaPipe Face Landmarker Tasks API**.
- Trích xuất vùng mắt (Eye ROI) và tự huấn luyện bộ phân loại **HOG + Linear SVM** trên **MRL Eye Dataset** để phân loại trạng thái mắt mở/nhắm (**yêu cầu bắt buộc**, không thay thế bằng rule-based EAR thuần túy hay pretrained model của MediaPipe).
- Nghiên cứu và thực nghiệm các tín hiệu bổ trợ: **EAR cá nhân hóa**, **MAR**, **Face Blendshapes** (chỉ giữ lại nếu chứng minh được giá trị thực nghiệm), và **Head Pose Estimation** (phát hiện mất tập trung qua hướng đầu).
- Phân tích hành vi theo thời gian (**Temporal Behavior Analysis**) để phân biệt chớp mắt tự nhiên, híp mắt, nheo mắt, ngáp với nhắm mắt kéo dài.
- Cảnh báo trực quan (visual overlay) và âm thanh không chặn luồng (non-blocking audio) trên Windows.
- Đánh giá định lượng cả ở mức frame (frame-level), mức sự kiện (event-level) và hiệu năng hệ thống (performance).

### 2.2. Phân tách nguồn gốc thành phần (Attribution Boundary) (`[PROPOSED]`)

Để đảm bảo trung thực học thuật và tuân thủ giấy phép, dự án phân định rõ 6 nhóm thành phần:

| Nhóm phân loại | Ví dụ cụ thể trong `Giam_Sat_Tai_Xe` |
|---|---|
| **1. Công nghệ & thư viện có sẵn** | Python 3.12, OpenCV 5.1, MediaPipe Tasks API (`face_landmarker.task`), NumPy, SciPy, scikit-image (`hog`), scikit-learn (`LinearSVC`), Pandas, Matplotlib, Seaborn, `sounddevice`, `winsound`, `psutil`. |
| **2. Mã nguồn tái sử dụng hợp pháp (`REUSE`/`ADAPT`)** | Các đoạn tiện ích nhỏ được chọn lọc từ repo giấy phép MIT (`A1`, `A2`, `A4`, `B6`) nếu được Project Lead phê duyệt, có ghi đầy đủ copyright & notice trong `THIRD_PARTY_NOTICES.md`. |
| **3. Thuật toán tham khảo (`REFERENCE ONLY`)** | Công thức EAR (Soukupová & Čech, 2016), MAR (Abtahi et al., 2014), ý tưởng median calibration và hysteresis decay từ `A4`, tư duy `solvePnP` 6 điểm từ `A1`/`B7`, khung mock test từ `A2`. |
| **4. Thành phần nhóm cải tiến** | Chuyển đếm frame sang đo thời gian thực (`monotonic` / video timestamp); calibration EAR có lọc nháy mắt & kiểm tra tư thế đầu; hysteresis kết hợp debouncing & recovery; xử lý mất tracking an toàn. |
| **5. Thành phần nhóm tự phát triển** | Pipeline trích xuất ROI mắt từ MediaPipe 478 landmarks -> HOG -> `LinearSVC` tự huấn luyện với subject-independent split; cơ chế fusion kết hợp SVM + EAR (+ Blendshapes nếu có bằng chứng); hệ thống đánh giá event-level & ablation study. |
| **6. Kết quả thực nghiệm của nhóm** | Toàn bộ bảng số liệu Accuracy/Precision/Recall/F1, Confusion Matrix, FA/min, Detection Latency, FPS đo trên tập test độc lập chủ thể và kịch bản webcam thực tế của Nhóm 13 (sẽ thực hiện ở giai đoạn sau, **không** lấy số liệu từ repo ngoài). |

### 2.3. Ranh giới ngoài phạm vi (Out of Scope)

Không tích hợp: YOLO/object detection (phát hiện điện thoại, dây an toàn), TensorFlow/Keras, PyTorch, BiLSTM/LSTM-Attention, FastAPI/cloud server, Streamlit/web app, ứng dụng di động, hay `dlib` (đã có MediaPipe Tasks API).

---

## 3. Environment Audit

Toàn bộ lệnh kiểm tra được thực hiện ở chế độ chỉ đọc (read-only introspection) ngày 2026-12-14, không cài đặt, nâng cấp, hạ cấp hay thay đổi bất kỳ tệp nào trong `.venv` hoặc `requirements.txt`.

### 3.1. Trạng thái Workspace và Git (`[VERIFIED]`)

| Hạng mục | Kết quả kiểm tra thực tế | Ghi chú |
|---|---|---|
| Workspace path | `D:\Giam_Sat_Tai_Xe` | Tồn tại |
| Nội dung hiện có | `.venv/` (thư mục), `requirements.txt` (1,077 bytes, 57 dòng) | Chưa có mã nguồn ứng dụng |
| Git version | `git version 2.52.0.windows.1` | Đã cài đặt trên hệ thống |
| Git repository trong workspace | **Chưa khởi tạo** (không có `.git`) | Ghi nhận theo quy trình; **không** tự chạy `git init` |
| Tệp báo cáo `docs\research\REPOSITORY_REVIEW.md` | Chưa tồn tại trước khi chạy (`False`) | Hợp lệ để tạo mới |
| Tệp model `*.task` trong workspace | **Không có** | Chưa thể chạy inference thực tế cho `FaceLandmarker`; **không** tự tải |

### 3.2. Python, Virtual Environment và Thư viện (`[VERIFIED]`)

- **Executable:** `D:\Giam_Sat_Tai_Xe\.venv\Scripts\python.exe`
- **Python version:** `3.12.8 (tags/v3.12.8:2dc476b, Dec 3 2024, 19:30:04) [MSC v.1942 64 bit (AMD64)]`
- **`pip check`:** `No broken requirements found.`

| Thư viện | Phiên bản cài đặt | Ghi chú kiểm chứng |
|---|---|---|
| `opencv-contrib-python` (`cv2`) | `5.1.0.95` (`cv2.__version__ == '5.1.0'`) | Có `solvePnP`, `Rodrigues`, `RQDecomp3x3` |
| `mediapipe` | `1.3.0` | Chỉ còn Tasks API (`Image`, `ImageFormat`, `tasks`) |
| `numpy` | `2.5.5` | Lưu ý hành vi chặt chẽ của NumPy 2.x khi ép kiểu mảng 1 phần tử sang `float()` |
| `scikit-learn` | `1.10.0` | Có `LinearSVC`, `SVC` |
| `scikit-image` | `0.26.0` | Có `skimage.feature.hog` |
| `scipy` | `1.18.1` | Có `scipy.spatial.distance` |
| `joblib` | `1.6.0` | Sẵn sàng serialize model SVM |
| `pandas` | `3.1.2` | Sẵn sàng xử lý CSV/bảng kết quả |
| `matplotlib` / `seaborn` | `3.11.2` / `0.13.2` | Sẵn sàng trực quan hóa thực nghiệm |
| `ipykernel` | `7.4.0` | Hỗ trợ notebook thực nghiệm |
| `sounddevice` | `0.5.6` | **Đã cài sẵn** (MIT) — hỗ trợ phát âm thanh non-blocking |
| `psutil` | `7.2.2` | **Đã cài sẵn** (BSD-3-Clause) — hỗ trợ đo CPU/RAM |
| `winsound` / `tkinter` | Stdlib (Python 3.12) | Khả dụng sẵn trên Windows |

> **Lưu ý kiểm toán:** Các thư viện phổ biến ở các repo tham khảo như `pygame`, `playsound`, `dlib`, `imutils`, `pyyaml`, `pytest`, `torch`, `tensorflow`, `ultralytics`, `fastapi`, `streamlit` **không có** trong `.venv` hiện tại.

### 3.3. Kiểm toán chi tiết MediaPipe API (`mediapipe==1.3.0`) (`[VERIFIED]` về API, `[PARTIALLY VERIFIED]` về inference)

Kết quả introspection trực tiếp từ `.venv`:

1. **Top-level attributes của `mediapipe`:** `['Image', 'ImageFormat', 'tasks']`.
2. **Solutions API (`mp.solutions`):**
   - `hasattr(mp, 'solutions')` -> `False`
   - `from mediapipe import solutions` -> `ImportError: cannot import name 'solutions' from 'mediapipe'`
   - **Hệ quả:** Mọi mã nguồn cũ dùng `mp.solutions.face_mesh` hoặc `mp.solutions.drawing_utils` đều **lỗi ngay khi chạy** trên môi trường này.
3. **Tasks API (`mediapipe.tasks.python.vision`):**
   - Khả dụng đầy đủ: `FaceDetector`, `FaceDetectorOptions`, `FaceDetectorResult`, `FaceLandmarker`, `FaceLandmarkerOptions`, `FaceLandmarkerResult`, `FaceLandmarksConnections`, `RunningMode`.
   - `BaseOptions` fields: `model_asset_path`, `model_asset_buffer`, `delegate`, `npu_dispatch_library_dir`.
   - `FaceLandmarker` methods: `create_from_model_path`, `create_from_options`, `detect`, `detect_for_video`, `detect_async`, `close`.
   - `FaceLandmarkerOptions` fields (đã kiểm chứng từng trường dataclass):
     - `base_options: BaseOptions` (bắt buộc)
     - `running_mode: VisionTaskRunningMode = IMAGE` (`IMAGE`, `VIDEO`, `LIVE_STREAM`)
     - `num_faces: int = 1`
     - `min_face_detection_confidence: float = 0.5`
     - `min_face_presence_confidence: float = 0.5`
     - `min_tracking_confidence: float = 0.5`
     - `output_face_blendshapes: bool = False` — **Khả dụng**
     - `output_facial_transformation_matrixes: bool = False` — **Khả dụng** (lưu ý chính tả là `matrixes`, không phải `matrices`)
     - `result_callback: Optional[Callable[[FaceLandmarkerResult, Image, int], None]] = None`
   - `FaceLandmarkerResult` fields:
     - `face_landmarks: List[List[NormalizedLandmark]]`
     - `face_blendshapes: List[List[Category]]`
     - `facial_transformation_matrixes: List[numpy.ndarray]`
   - `FaceLandmarksConnections` đã xác nhận các tập chỉ số chuẩn ngay trong SDK:
     - `FACE_LANDMARKS_LEFT_EYE` (16 điểm): `[249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]`
     - `FACE_LANDMARKS_RIGHT_EYE` (16 điểm): `[7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]`
     - `FACE_LANDMARKS_LEFT_IRIS` (4 điểm): `[474, 475, 476, 477]`
     - `FACE_LANDMARKS_RIGHT_IRIS` (4 điểm): `[469, 470, 471, 472]`
     - `FACE_LANDMARKS_LIPS` (40 điểm): gồm `0, 13, 14, 17, 61, 78, 291, 308, ...`
   - `mp.Image` & `mp.ImageFormat.SRGB`: Khả dụng để bọc mảng RGB NumPy từ OpenCV.
4. **Giới hạn kiểm thử hiện tại:** Vì chưa có tệp `face_landmarker.task` trong workspace (và nhiệm vụ cấm tự tải model weights), việc gọi `FaceLandmarker.create_from_options(...)` và chạy `detect_for_video(...)` trên ảnh/video thực tế **chưa được kiểm thử (`[PARTIALLY VERIFIED]`)**.

---

## 4. Repository Inventory

> **Ghi chú phương pháp thu thập (`[VERIFIED]`):** Khi thử tạo thư mục tham chiếu ngoài workspace `D:\DMS_Research_References\`, môi trường sandbox trả về `PermissionDenied`. Để tuyệt đối không vi phạm ranh giới sandbox và không clone vào `D:\Giam_Sat_Tai_Xe`, toàn bộ 8 repository công khai đã được kiểm tra metadata, cây thư mục đầy đủ và mã nguồn tĩnh tại commit HEAD cố định thông qua GitHub REST API (`api.github.com`) và `raw.githubusercontent.com` (lưu tạm chỉ các file mã nguồn/config/license/notebook vào thư mục scratch của phiên làm việc). **Không có model weights, dataset lớn, file nhị phân hay Git LFS asset nào được tải về; không có script bên thứ ba nào được thực thi.**

Cả **8/8 repository** đều công khai, truy cập thành công (`0 BLOCKED`).

| ID | Ưu tiên | Repository | Default Branch | Commit Hash (HEAD nghiên cứu) | Ngày commit cuối (UTC) | License tại commit | Tech Stack chính | Entry Point |
|---|---|---|---|---|---|---|---|---|
| **A1** | Priority A | [murugavel03/AI-Driver-Drowsiness-Distraction-Monitor](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor) | `master` | `0863f68d29bc67cc84259d56567799db9bcac574` | `2026-09-30T09:19:49Z` | **MIT** (`LICENSE`) | Python, OpenCV, MediaPipe `solutions.face_mesh`, SciPy, Pygame, Pandas, Matplotlib, Seaborn | `monitor.py`, `analyze_session.py`, `demo_simulate.py` |
| **A2** | Priority A | [imprvhub/somnolence-detection](https://github.com/imprvhub/somnolence-detection) | `main` | `a9172a13c993d551bf70c885bd2726cb7e069643` | `2024-11-25T19:05:25Z` | **MIT** (`LICENSE.md`) | Python, OpenCV, MediaPipe `solutions.face_mesh`, SciPy, NumPy, Pytest | `somnolence_detection.py` |
| **A3** | Priority A | [GeekySalami/Rule-Based-Driver-Drowsiness-Detection](https://github.com/GeekySalami/Rule-Based-Driver-Drowsiness-Detection) | `main` | `afab8e4d2ee184986da86f3502e8146eaa1b3e30` | `2025-11-06T06:33:52Z` | **NONE** (thiếu file license) | Python, OpenCV, MediaPipe `solutions.face_mesh`, SciPy, Pygame, Tkinter | `Finale_wth_mndppe.py` |
| **A4** | Priority A | [esraaH2/DrowSim-FYP](https://github.com/esraaH2/DrowSim-FYP) | `main` | `b16531f7eb9f97964ca0f8d3b56c23aafafb12ce` | `2026-11-27T02:33:42Z` | **MIT** (`LICENSE`) | Python, OpenCV, MediaPipe `solutions.face_mesh`, PyTorch (BiLSTM-Attention), FastAPI, Pygame, Requests | `Client-side/C4F.py`, `server/server4.py`, `module/BiLSTM4FetCluResult.ipynb` |
| **B5** | Priority B | [Practical-CV/Drowsiness-detection-with-OpenCV](https://github.com/Practical-CV/Drowsiness-detection-with-OpenCV) | `master` | `e13910a60233243b0b298e74fc584c2d8dd6934e` | `2019-09-12T19:40:14Z` | **NONE** (thiếu file license; nguồn gốc PyImageSearch) | Python 3.7, OpenCV, dlib (68-pt), imutils, SciPy, playsound | `detect_drowsiness.py`, `detect_drowsiness_mine.py` |
| **B6** | Priority B | [kishore1035/Drowsiness-Detector](https://github.com/kishore1035/Drowsiness-Detector) | `main` | `960777e3489fa2a2dc731b6195aeb4ab13917232` | `2026-12-07T11:53:55Z` | **MIT** (`LICENSE`) | Python, OpenCV, dlib (68-pt), SciPy, Pygame, `logging` | `main.py`, `download_model.py` |
| **B7** | Priority B | [VEDANKAR/Drowsiness_Detection_final_yr_project](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project) | `main` | `26f25a1be8e4b87cddd7bf3cd20d4df744924ee8` | `2026-02-23T07:20:30Z` | **NONE** (thiếu file license) | Python, OpenCV, dlib (68-pt), imutils, SciPy, YOLOv8 (`ultralytics`), Pygame | `main.py` |
| **B8** | Priority B | [ANUBprad/No-Nap-Drive](https://github.com/ANUBprad/No-Nap-Drive) | `main` | `6931e9808e252d748a9b1cb26673f7452e0ef79a` | `2026-01-10T15:17:55Z` | **NONE** (README ghi "academic and educational use only") | Python, OpenCV, MediaPipe `solutions.face_mesh`, TensorFlow/Keras (LSTM), Streamlit, PyYAML, playsound | `app/app.py`, `notebooks/drowsiness_model.ipynb` |

---

## 5. Repository Comparison Matrix

Tất cả các cột dưới đây đều được kiểm chứng từ mã nguồn thực tế (`[VERIFIED]`), không dựa trên tuyên bố chưa xác thực trong README.

| Tiêu chí | A1 (`murugavel03`) | A2 (`imprvhub`) | A3 (`GeekySalami`) | A4 (`DrowSim-FYP`) | B5 (`Practical-CV`) | B6 (`kishore1035`) | B7 (`VEDANKAR`) | B8 (`No-Nap-Drive`) |
|---|---|---|---|---|---|---|---|---|
| **Face/Landmark Engine** | MediaPipe `solutions` (cũ) | MediaPipe `solutions` (cũ) | MediaPipe `solutions` (cũ) | MediaPipe `solutions` (cũ) | dlib 68-pt (HOG face) | dlib 68-pt (HOG face) | dlib 68-pt + YOLOv8 | MediaPipe `solutions` (cũ) |
| **Tương thích `mediapipe==1.3.0`** | Không | Không | Không | Không | N/A (dlib) | N/A (dlib) | N/A (dlib) | Không |
| **HOG+SVM phân loại mắt** | Không | Không | Không | Không | Không (HOG cho mặt) | Không (HOG cho mặt) | Không (HOG cho mặt) | Không |
| **EAR & Công thức** | 6-pt chuẩn (thiếu `eps`) | 6-pt chuẩn (`int` hóa tọa độ, thiếu `eps`) | 4-pt **đảo ngược** (dễ chia 0) | 4-pt chuẩn (`C4F.py`) + 5-pt proxy (`server4.py`) | 6-pt dlib chuẩn | 6-pt dlib chuẩn | 6-pt dlib chuẩn | 6-pt chuẩn (có `1e-6`) |
| **EAR Calibration** | Có (`mean * 0.75`, 3s) | Không (`0.25` cố định) | Không (`4.3` cố định) | Có (`median * 0.75`, ~2s) | Không (`0.30` cố định) | Không (`0.25` cố định) | Không (`0.25` cố định) | Không (LSTM trực tiếp) |
| **MAR / Yawn** | Có nhưng **lỗi landmark** (`39` vs `269` ngang) | Không | Không (README sai sự thật) | BiLSTM (5-pt proxy MAR) | Không | Có (3 cặp dọc ngoài môi, dùng chung counter với EAR) | Có (3 cặp dọc trong môi `60:68`) | Không |
| **Head Pose** | `solvePnP` + `decomposeProjectionMatrix` | Không | Không (README sai sự thật) | Chỉ `nose_angle`, `eye_angle` 2D | Không | Không | `solvePnP` + `rotationMatrixToEulerAngles` (chỉ lấy pitch) | Không |
| **Temporal Logic** | Đếm frame (`15/30/60`), head 1-frame | Đếm frame (`20`) | Đếm frame (`20`) | Hysteresis `+1/-2` theo `0.8*fps` + majority vote 9 frame | Đếm frame (`48`) | Đếm frame (`20`, chung EAR\|MAR) | Đếm frame (`20/15/15`) + cooldown log 5s | Sliding window 20 + `time.time()` (`2.0s`) |
| **Audio Alert** | `pygame` sine-wave (thread, cooldown 2s) | Không | `pygame` + `time.sleep(3)` chặn luồng | `pygame` sine-wave (edge-triggered) | `playsound` (thread, typo `deamon`) | `pygame.mixer.music` (loop không chặn) | `pygame.mixer.music` | `playsound` (file `.wav` rỗng 0 byte!) |
| **Input Sources** | Webcam + Video file (`--source`) | Chỉ Webcam `0` | Hardcode Webcam `2` | Chỉ Webcam `0`/`1` | Chỉ Webcam (`-w`) | Chỉ Webcam `0` | Hardcode Webcam `1` | Chỉ Webcam `0` |
| **Logging & Analytics** | CSV Logger + `analyze_session.py` + `demo_simulate.py` | Không | Không | Chỉ `print()` | Không | `RotatingFileHandler` | Tóm tắt console cuối phiên | Không |
| **Automated Tests** | Không (chỉ có `demo_simulate.py`) | Có `pytest` (nhưng 1 test tự mock vô nghĩa) | Không | Không có test script (chỉ bảng E2E trong README) | Không | Không | Không | Không |
| **License hợp lệ để tái sử dụng** | **MIT** | **MIT** | **Không** | **MIT** | **Không** | **MIT** | **Không** | **Không** |

---

## 6. Detailed Priority A Analysis

### 6.1. A1 — `murugavel03/AI-Driver-Drowsiness-Distraction-Monitor`

- **URL:** https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor
- **Commit:** `0863f68d29bc67cc84259d56567799db9bcac574` (`master`, 2026-09-30)
- **License:** MIT (`Copyright (c) 2026`, không ghi tên tác giả cụ thể trong file `LICENSE`; báo cáo ghi `Murugavel J`). `[VERIFIED]`
- **Dependencies (`requirements.txt`):** `mediapipe>=0.10.0`, `opencv-python>=4.8.0`, `numpy>=1.24.0`, `scipy>=1.11.0`, `pygame>=2.5.0`, `imutils>=0.5.4`, `pandas>=2.0.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`, `playsound>=1.3.0` (chú ý `imutils` và `playsound` thậm chí không được import trong code). `[VERIFIED]`
- **Cấu trúc dự án:** Tách module gọn giữa `monitor.py` (CLI + vòng lặp + HUD + calibration), `utils/face_metrics.py`, `utils/alert_system.py`, `utils/session_logger.py`, `utils/visualize_landmarks.py`, `analyze_session.py`, `demo_simulate.py`.

#### Phân tích kỹ thuật chi tiết (`[VERIFIED]`)

1. **Kiến trúc pipeline & Input (`monitor.py` L279-498):** Hỗ trợ CLI `--source` (chỉ số webcam hoặc đường dẫn file video), `--ear`, `--mar`, `--no-log`, `--calibrate`, kèm kiểm tra hợp lệ tham số CLI tốt (`L530-560`). Tuy nhiên `monitor.py` L340 luôn gọi `cv2.flip(frame, 1)` kể cả khi nguồn là video file, làm đảo trái/phải của video ghi sẵn.
2. **EAR Calibration (`monitor.py` L235-273):** Thu thập mẫu trong 3 giây (`time.time()`), lấy `np.mean(ears) * 0.75`. Điểm yếu: dùng `mean` thay vì `median` nên dễ bị kéo thấp nếu người dùng chớp mắt trong 3 giây; không kiểm tra số mẫu tối thiểu hay tư thế đầu thẳng; dùng `global EAR_THRESHOLD`.
3. **Lỗi nghiêm trọng trong MAR (`utils/face_metrics.py` L26, L70-85):**
   - `MOUTH_IDX = [61, 291, 39, 181, 0, 17, 269, 405]`
   - Dòng 82 tính `vertical = dist.euclidean(pts[2], pts[6])` -> tức là khoảng cách giữa landmark **`39` (môi trên trái)** và **`269` (môi trên phải)**! Đây là đoạn **nằm ngang** trên môi trên chứ không phải độ mở dọc miệng (đáng lẽ phải dùng cặp môi trên–dưới như `13–14` hoặc `0–17`). Do đó thuật toán MAR của `A1` bị sai về mặt hình học.
4. **Head Pose (`utils/face_metrics.py` L88-129):** Dùng `cv2.solvePnP` với 6 điểm chuẩn (`1, 152, 263, 33, 287, 57`) và `cv2.decomposeProjectionMatrix`. Các vấn đề:
   - Trên NumPy 2.x (như `numpy==2.5.5` của chúng ta), `euler_angles` có shape `(3, 1)` nên `float(euler_angles[0])` gây `TypeError` (phải dùng `float(euler_angles[0, 0])`).
   - `decomposeProjectionMatrix` nổi tiếng dễ bị nhảy góc ±180° quanh vị trí nhìn thẳng tùy hệ trục tọa độ.
   - `monitor.py` L417-438 kích hoạt `CAUTION` ngay lập tức khi `abs(yaw) > 35` hoặc `abs(pitch) > 20` trong **1 frame duy nhất**, không có debouncing thời gian nên liếc gương chiếu hậu 0.1 giây cũng báo động.
5. **Alert Management (`utils/alert_system.py` L18-90):** Dùng `threading.Lock` và luồng nền với cooldown `2.0s`, tự tổng hợp sóng sine không cần file `.wav`. Tuy nhiên có 3 lỗi: (a) phụ thuộc `pygame` chưa cài trong `.venv`; (b) khởi tạo `channels=1` (mono, L41) nhưng lại truyền mảng stereo 2 cột `np.column_stack([wave, wave])` vào `make_sound` (L58-59); (c) một biến `_last_alert` duy nhất chặn cả nâng cấp mức độ cảnh báo (nếu mức `CAUTION` vừa phát, mức `DANGER` sau 0.5 giây sẽ bị bỏ qua cho đến hết 2 giây cooldown!).
6. **Session Logging & Analysis (`utils/session_logger.py`, `analyze_session.py`, `monitor.py` L451):**
   - `SessionLogger` có cấu trúc CSV sạch, dễ đọc.
   - Tuy nhiên `monitor.py` L451 viết `if logger and int(elapsed := time.time() - session["start_time"]) % 1 == 0:` — mọi số nguyên chia lấy dư cho `1` đều bằng `0`, khiến hệ thống ghi và `flush()` file đĩa ở **mọi frame** (gây I/O bottleneck).
   - `analyze_session.py` vẽ dashboard 6 biểu đồ bằng `pandas` + `matplotlib` + `seaborn` rất trực quan (cả 3 thư viện đều đã cài sẵn trong `.venv`!), nhưng lại hardcode `EAR_THRESH = 0.25` thay vì đọc từ metadata phiên.
7. **Lỗi giao diện & hiệu năng (`monitor.py` L80-107):** `draw_metric_bar` tô `color_bad` khi `value >= threshold` — đúng cho MAR nhưng **ngược** cho EAR (mắt mở EAR cao bị tô màu đỏ!). `draw_filled_rect` gọi `img.copy()` toàn khung hình lặp đi lặp lại nhiều lần mỗi frame.
8. **Testing & Benchmark (`REPORT.md`):** Không có unit test. Kết quả "28.3 FPS" và "100% recall trên 42 blink / 8 yawn" trong `REPORT.md` là `[AUTHOR REPORTED]` và được đo trên dữ liệu tổng hợp của `demo_simulate.py` (sinh sóng sine nhân tạo), không phải dữ liệu tài xế thực tế.

---

### 6.2. A2 — `imprvhub/somnolence-detection`

- **URL:** https://github.com/imprvhub/somnolence-detection
- **Commit:** `a9172a13c993d551bf70c885bd2726cb7e069643` (`main`, 2024-11-25)
- **License:** MIT (`Copyright (c) 2024 Iván Luna`, `LICENSE.md`). `[VERIFIED]`
- **Dependencies:** `requirements.txt` chỉ liệt kê `numpy`, `opencv-python`, `mediapipe` — **thiếu `scipy`** dù `somnolence_detection.py` L2 import `from scipy.spatial import distance`! `requirements-dev.txt` thêm `pytest`, `pytest-mock`, `pytest-cov`. `[VERIFIED]`

#### Phân tích kỹ thuật chi tiết (`[VERIFIED]`)

1. **Eye Landmarks & EAR (`somnolence_detection.py` L8-27, L50-61):**
   - Dùng đúng bộ 6 điểm chuẩn MediaPipe: `LEFT_EYE = [362, 385, 387, 263, 373, 380]` và `RIGHT_EYE = [33, 160, 158, 133, 153, 144]`.
   - **Hạn chế:** Dòng 51 ép toàn bộ tọa độ landmark sang `int` (`.astype(int)`) trước khi tính EAR, làm mất độ chính xác sub-pixel (khi mắt mở cao chỉ 6–10 px ở độ phân giải 640×480, sai số làm tròn 1 px tạo nhiễu EAR ~10–15%). Công thức `calculate_EAR` cũng thiếu epsilon bảo vệ `C == 0`.
2. **Frame-based detection & Tracking Lost (`somnolence_detection.py` L49-81):**
   - Ngưỡng cố định `EAR_THRESH = 0.25`, `CLOSED_EYES_FRAME = 20`.
   - Khi không phát hiện khuôn mặt (`results.multi_face_landmarks` là `None`), nhánh `if` bị bỏ qua nhưng `self.counter` **không được đặt lại hay phân rã**, giữ nguyên giá trị cũ sang lần nhận diện sau.
   - Không có audio alert, không có MAR, không có Head Pose, không có calibration, không gọi `self.face_mesh.close()`.
   - Trộn lẫn inference + state + hiển thị OpenCV trong cùng hàm `process_frame(frame)`.
3. **Unit Testing (`tests/`):**
   - Là repository **duy nhất** trong 8 repo có bộ `pytest` tự động (`conftest.py`, `test_drowsiness_detector.py`, `test_robustness.py`).
   - **Điểm mạnh đáng học:** Mock `cv2.VideoCapture` để test lỗi mở camera (`test_camera_failure`), lỗi đọc frame và đảm bảo `cap.release()` được gọi (`test_frame_read_failure`), và kiểm tra nhiều độ phân giải (`320x240`, `640x480`, `1280x720`).
   - **Điểm yếu nghiêm trọng (`tests/test_drowsiness_detector.py` L35-48):** `test_drowsiness_threshold` mock luôn `process_frame` thành hàm rỗng rồi tự viết vòng lặp `if ear_value < detector.EAR_THRESH: detector.counter += 1` ngay trong file test! Tức là bài test chỉ kiểm tra lại chính logic viết trong test, không hề kiểm thử code thực của `DrowsinessDetector`. Ngoài ra fixture `detector()` khởi tạo thật `mp.solutions.face_mesh` khiến bộ test phụ thuộc nặng vào MediaPipe runtime.
4. **Khả năng chuyển từ đếm frame sang thời gian thực:** Cần tách hoàn toàn `EyeStateMonitor` / `TemporalDetector` thành class thuần nhận `(timestamp_sec, eye_closed_signal)` thay vì đếm `self.counter += 1`, cho phép bơm chuỗi timestamp nhân tạo (dependency injection) vào unit test để kiểm chứng chính xác ở 10 FPS, 15 FPS, 30 FPS và trường hợp rớt frame.

---

### 6.3. A3 — `GeekySalami/Rule-Based-Driver-Drowsiness-Detection`

- **URL:** https://github.com/GeekySalami/Rule-Based-Driver-Drowsiness-Detection
- **Commit:** `afab8e4d2ee184986da86f3502e8146eaa1b3e30` (`main`, 2025-11-06)
- **License:** **KHÔNG CÓ LICENSE** -> All Rights Reserved -> **KHÔNG ĐƯỢC TÁI SỬ DỤNG MÃ NGUỒN**. `[VERIFIED]`
- **Cấu trúc thực tế:** Chỉ gồm 3 file: `README.md`, `Finale_wth_mndppe.py` (188 dòng), `alarm-1-with-reverberation-30031.mp3`.

#### Phân tích kỹ thuật chi tiết (`[VERIFIED]`)

1. **Sai lệch nghiêm trọng giữa README và mã nguồn thực tế:** README mô tả hệ thống có "Yawning Recognition", "Head Pose Estimation", "Rule-Based Decision System" đa tín hiệu, thư mục `drowsiness/`, `config.py`, `requirements.txt`, hỗ trợ video file. **Toàn bộ các thành phần này không tồn tại trong repository.**
2. **Thuật toán EAR đảo ngược dễ crash (`Finale_wth_mndppe.py` L43-47, L66-84):**
   - Chỉ dùng 1 cặp điểm dọc cho mỗi mắt (`[386, 374]` và `[159, 145]`) và 1 cặp ngang (`[263, 362]` và `[133, 33]`), làm tròn sang `int` ở `euclidean_distance` (L31-32).
   - Tính `EAR = left_right_dis / top_bottom_dis` (ngược mẫu số) không có epsilon! Khi người dùng nhắm chặt mắt khiến `top_bottom_dis == 0`, chương trình **crash ngay lập tức với `ZeroDivisionError`**.
   - Ngưỡng `thresh = 4.3` (tương đương EAR chuẩn ~`0.233`), `frame_check = 20`.
3. **Lỗi Blocking & Concurrency (`Finale_wth_mndppe.py` L21-25, L91-188):**
   - `play_alarm_sound()` gọi `time.sleep(3)` trực tiếp trên luồng xử lý video, làm treo toàn bộ camera và cửa sổ hiển thị 3 giây mỗi khi báo động.
   - Nút Tkinter gọi trực tiếp `perform_detection()` chứa vòng `while True` trên main thread GUI, khiến cửa sổ Tkinter đơ hoàn toàn và biến `stop_detection_flag` không bao giờ có cơ hội được đặt thành `True`.
   - Hardcode `cv2.VideoCapture(2)` (L93), biến `global play` không hề được khởi tạo hay sử dụng.
   - Tóm lại: **REJECT** toàn bộ mã nguồn; chỉ dùng làm bài học tránh anti-pattern (đóng băng UI thread, chia cho 0 khi dùng tỷ lệ đảo, chênh lệch README-code).

---

### 6.4. A4 — `esraaH2/DrowSim-FYP`

- **URL:** https://github.com/esraaH2/DrowSim-FYP
- **Commit:** `b16531f7eb9f97964ca0f8d3b56c23aafafb12ce` (`main`, 2026-11-27)
- **License:** MIT (`Copyright (c) 2026 Esra Halboup`, `LICENSE`). `[VERIFIED]`
- **Lưu ý phạm vi:** Dự án `Giam_Sat_Tai_Xe` **không** tích hợp BiLSTM-Attention (PyTorch) hay kiến trúc Client–Server (FastAPI/AWS) của repo này; chỉ nghiên cứu phương pháp feature engineering, person-disjoint split, hybrid rule/model, calibration và hysteresis.

#### Phân tích kỹ thuật chi tiết (`[VERIFIED]`)

1. **Median-based EAR Calibration (`server/server4.py` L126-139):**
   - Thu thập `CALIB_FRAMES = max(20, int(2.0 * fps))` giá trị `true_ear`, tính `EAR_BASE = float(np.median(ear_calib))` và đặt `EAR_TH = EAR_BASE * 0.75`.
   - **Điểm mạnh:** Dùng **median** chống nhiễu ngoại lai (outlier) khi tài xế vô tình chớp mắt 1–2 lần trong giai đoạn hiệu chuẩn, vượt trội rõ rệt so với `np.mean` của `A1`.
2. **Hysteresis Counter cho Microsleep (`server/server4.py` L127, L141-149):**
   - Công thức: `closed_counter = closed_counter + 1 if te < EAR_TH else max(0, closed_counter - 2)`.
   - Khi `closed_counter >= max(3, int(0.8 * fps))` -> trả ngay `"microsleep"` với `source="RULE"` và xóa `pred_buffer`.
   - **Điểm mạnh:** Khắc phục tình trạng chỉ cần 1 frame nhiễu landmark làm `EAR >= EAR_TH` là reset toàn bộ bộ đếm về 0 (lỗi bỏ sót microsleep phổ biến ở `A1`, `A2`, `B5`, `B6`, `B7`). Đồng thời tốc độ giảm `-2` gấp đôi tốc độ tăng `+1` giúp chớp mắt tự nhiên nhanh chóng tan biến, không cộng dồn thành báo động giả.
3. **Hybrid Architecture (Rule-first Safety Override) (`server/server4.py` L141-177):**
   - Ý tưởng rất đáng giá về mặt an toàn: tác giả chủ động không cho mô hình học máy (BiLSTM) ghi đè phán quyết microsleep từ nhánh rule-based (`if raw_state == "microsleep": raw_state = "alert"`), vì nhận thấy F1 của BiLSTM cho microsleep chỉ đạt `0.8466` (`[AUTHOR REPORTED]`). Đồng thời làm mượt đầu ra mô hình bằng cửa sổ đa số 9 frame (`pred_buffer = deque(maxlen=9)`).
4. **Subject-Independent Splitting & Evaluation (`module/BiLSTM4FetCluResult.ipynb` Cells 4, 8, 10, 18-23):**
   - Dùng bộ dữ liệu FL3D (53,331 frame, 44 người). Tách rõ theo `person_id` (30 train / 7 val / 7 test) kèm 3 câu lệnh `assert` kiểm tra không trùng lặp chủ thể giữa train/val/test (`Cell 8`). **Đây là quy chuẩn bắt buộc chúng ta nên áp dụng cho MRL Eye Dataset (37 chủ thể).**
   - Tạo chuỗi theo từng `video_id` đã sắp xếp theo `frame_num` (`seq_len=32, stride=8`), gắn nhãn đa số (`Counter(...).most_common(1)`).
   - **Hạn chế của phương pháp đánh giá & chuỗi thời gian trong `A4`:**
     - Chỉ đánh giá ở mức sequence window (1,094 cửa sổ chồng lấp `stride=8`), **chưa có đánh giá event-level** (số sự kiện bỏ sót, FA/min, độ trễ phát hiện thực tế).
     - `FocalLoss` dùng `alpha=1, gamma=2` không cân bằng class weight dù `alert` (38,954) gấp ~7 lần `yawning` (5,497).
     - Mô hình chuỗi 32 frame tạo ra **độ trễ khởi động (buffering delay)** 32 frame (ở 5 FPS hiệu dụng là >6 giây!) và phụ thuộc cố định vào tần số lấy mẫu (FPS) lúc huấn luyện.
     - Kết quả 94.52% accuracy và 1.77 ms latency là `[AUTHOR REPORTED]` trên tập FL3D ban đêm (IR/night) với BiLSTM — không tương đương bài toán RGB webcam của nhóm.
5. **Lỗi thực tế phát hiện trong code `A4`:**
   - **Sai lệch FPS truyền lên server (`Client-side/C4F.py` L27-28, L140, L167):** Client chạy `TARGET_FPS = 10` và bỏ qua 1 nửa số frame (`PROCESS_EVERY = 2`), tức tần suất gửi thực tế là **5 FPS**, nhưng payload vẫn gửi `"fps": float(TARGET_FPS)` = `10.0`. Do đó `CALIB_FRAMES = 20` mất 4 giây (thay vì 2 giây) và `MICROSLEEP_FRAMES = 8` mất 1.6 giây (thay vì 0.8 giây)! Đây là bằng chứng trực quan nhất cho thấy **truyền tham số `fps` giả định là không an toàn — phải dùng timestamp thực**.
   - **Sai lệch README vs Code về "TrueEAR":** README L467 ghi `EAR = dist(left_eye, nose) / dist(left_eye, right_eye)` (đây thực chất là feature đầu tiên trong `compute_features_4` của `server4.py` L63 — một tỷ lệ hình học mắt–mũi, không đo độ mở mí mắt!), trong khi `compute_true_ear` trong `C4F.py` L38-43 thực chất là công thức 4 điểm dọc/ngang quanh mắt (`[159, 145]/[33, 133]` và `[386, 374]/[263, 362]`).
   - **Trạng thái toàn cục trên server (`server4.py` L99-106):** Dùng biến global cho buffer và `EAR_BASE`, không có cơ chế reset khi đổi tài xế hay khi mất tracking dài.
   - **Không tương thích MediaPipe 1.3.0:** `C4F.py` L89 dùng `mp.solutions.face_mesh`.

---

## 7. Priority B Analysis

### 7.1. B5 — `Practical-CV/Drowsiness-detection-with-OpenCV`
- **Commit:** `e13910a60233243b0b298e74fc584c2d8dd6934e` (`master`, 2019-09-12) | **License:** NONE. `[VERIFIED]`
- **Nội dung:** Bản triển khai kinh điển từ blog PyImageSearch (Adrian Rosebrock) sử dụng `dlib.get_frontal_face_detector()` (HOG+SVM phát hiện khuôn mặt) + `shape_predictor_68_face_landmarks.dat` (~99.7 MB commit trực tiếp vào repo — đã tránh tải) + EAR cố định (`0.30` / `0.26`) + đếm 48 frame + `playsound` trong `Thread` (còn giữ nguyên lỗi chính tả `t.deamon = True` ở L131 nên thread không thực sự là daemon!).
- **Giá trị tham khảo:** Chỉ ở mức lịch sử/tham khảo (`REFERENCE ONLY`) để minh họa rõ sự khác biệt giữa **dlib HOG+SVM cho face detection** và yêu cầu **HOG+SVM phân loại mắt** của nhóm.

### 7.2. B6 — `kishore1035/Drowsiness-Detector`
- **Commit:** `960777e3489fa2a2dc731b6195aeb4ab13917232` (`main`, 2026-12-07) | **License:** MIT (`Copyright (c) 2026 kishore1035`). `[VERIFIED]`
- **Giá trị tham khảo đáng chú ý:**
  - Thiết lập logging công nghiệp nhẹ nhàng bằng stdlib `logging.handlers.RotatingFileHandler` (`main.py` L13-22, giới hạn 1 MB, 3 backup) — không cần thư viện ngoài.
  - Mẫu dọn dẹp tài nguyên an toàn `try / except / finally` với `safe_release()` (`main.py` L80-90, L142-150).
  - Script `download_model.py` (tải file model lớn bằng `urllib.request` có progress bar, fallback mirror, dọn file nén tạm) là mẫu tốt (`ADAPT`) để tham khảo cho script hỗ trợ người dùng tải `face_landmarker.task` ở giai đoạn triển khai sau.
- **Hạn chế:** Phụ thuộc `dlib` + `pygame`; gộp chung 1 biến `counter` cho cả `EAR < 0.25 or MAR > 0.65` (`main.py` L119) khiến nói chuyện/ngáp và chớp mắt cộng dồn sai logic; lặp `for face in faces:` dùng chung 1 `counter` toàn cục.

### 7.3. B7 — `VEDANKAR/Drowsiness_Detection_final_yr_project`
- **Commit:** `26f25a1be8e4b87cddd7bf3cd20d4df744924ee8` (`main`, 2026-02-23) | **License:** NONE. `[VERIFIED]`
- **Giá trị tham khảo (`REFERENCE ONLY`):**
  - Công thức MAR 3 cặp dọc trên **vành môi trong** (`dlib` indices `60..67`, `utils/facial_features.py` L20-33) ít nhạy nhiễu độ dày môi hơn vành ngoài (đáng tham khảo ý tưởng khi chọn điểm môi trong trên MediaPipe).
  - Cơ chế cooldown riêng biệt theo từng loại sự kiện (`last_drowsy_log`, `last_yawn_log`, `last_distract_log`, `COOLDOWN = 5.0`, `main.py` L68-73) giúp tách độc lập tần suất ghi nhận từng cảnh báo.
  - `rotationMatrixToEulerAngles(R)` (`utils/facial_features.py` L45-64) dùng `atan2` trực tiếp từ ma trận xoay `R` (ổn định hơn `decomposeProjectionMatrix`), dù dòng 81-82 chỉ trích mỗi góc pitch (`[-180] - deg(x)`) và bỏ qua yaw.
- **Hạn chế:** Không license; kéo theo `ultralytics` YOLOv8 (ngoài phạm vi); hardcode `VideoCapture(1)`; sai lệch giữa `docs/facial_features.md` (MAR `0.79`, tilt `20°`) và `main.py` (MAR `0.65`, tilt `30°`).

### 7.4. B8 — `ANUBprad/No-Nap-Drive`
- **Commit:** `6931e9808e252d748a9b1cb26673f7452e0ef79a` (`main`, 2026-01-10) | **License:** NONE (README: *"academic and educational use only"*). `[VERIFIED]`
- **Giá trị tham khảo (`REFERENCE ONLY`):**
  - Tổ chức thư mục cực gọn, phân tách trách nhiệm rõ ràng (`config.yaml`, `features.py`, `model.py`, `state.py`, `alert.py`, `app.py`) — minh họa tốt nguyên tắc Separation of Concerns cho dự án nhỏ.
  - `features.py` L16 dùng `np.linalg.norm` thuần NumPy (không cần SciPy) kèm `+ 1e-6` tránh chia cho 0; `app.py` L44-60 áp dụng moving average 5 frame (`deque(maxlen=5)`) làm mượt EAR.
  - `state.py` sử dụng thời gian thực (`time.time()`) thay vì đếm frame để xác nhận trạng thái kéo dài `DROWSY_TIME = 2.0s`.
- **Hạn chế nghiêm trọng:**
  - `notebooks/drowsiness_model.ipynb` (Cells 3-4) huấn luyện LSTM trên **9,000 chuỗi EAR giả lập hoàn toàn bằng `np.random`**, tạo ra "100% accuracy" ảo (`[VERIFIED]`), không có giá trị tổng quát hóa thực tế.
  - `assets/alarm.wav` và `assets/beep.wav` là tệp rỗng **0 bytes** (`[VERIFIED]`).
  - `config.yaml` khai báo 8 tham số nhưng `app/app.py` chỉ đọc đúng 2 tham số (`SEQUENCE_LENGTH`, `DROWSY_TIME`), còn lại hardcode.
  - `app/features.py` L4-5 đảo nhãn `LEFT_EYE`/`RIGHT_EYE` so với quy ước giải phẫu của MediaPipe; `state.py` dùng `time.time()` (không monotonic) và không reset khi mất khuôn mặt hoặc chuyển từ `CRITICAL` sang `DROWSY`.
  - Phụ thuộc TensorFlow, Streamlit, PyYAML, `playsound==1.2.2`, `mp.solutions.face_mesh` (đều ngoài phạm vi hoặc không tương thích).

---

## 8. Source Code Reuse Map

> **Nguyên tắc:** Không sao chép bất kỳ dòng mã nguồn nào vào `D:\Giam_Sat_Tai_Xe` trong nhiệm vụ này. Mọi thành phần `ADAPT` chỉ được thực hiện sau khi Project Lead phê duyệt và tuân thủ đầy đủ nghĩa vụ ghi nhận giấy phép (Mục 9).

| # | Repository & Commit | File Path & Line Range | Class / Function | Permalink | Chức năng, Input -> Output | Dependencies | License | Điểm mạnh | Hạn chế & Thay đổi cần thiết | Phân loại |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `A1` `murugavel03` (`0863f68`) | `utils/session_logger.py` L17-66 | `SessionLogger` (`__init__`, `log`, `close`, `get_path`) | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/session_logger.py#L17-L66) | Ghi log phiên ra CSV. In: metrics + status + event. Out: tệp CSV `session_*.csv`. | Stdlib (`csv`, `os`, `time`, `datetime`) | MIT | Gọn, zero external deps, dễ đọc. | `flush()` mỗi dòng (nên buffer hoặc flush định kỳ); bổ sung cột `svm_prob/score`, `fusion_state`, `tracking_ok`, `source_ts_ms`, dùng `time.monotonic()` cho elapsed và hỗ trợ context manager (`__enter__`/`__exit__`). | **ADAPT** |
| 2 | `A1` `murugavel03` (`0863f68`) | `analyze_session.py` L45-214 | `load_log`, `get_latest_log`, `analyze` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/analyze_session.py#L45-L214) | Đọc CSV phiên và vẽ báo cáo 6 biểu đồ PNG. In: path CSV. Out: ảnh PNG + thống kê console. | `pandas`, `numpy`, `matplotlib`, `seaborn` (đều đã cài) | MIT | Tương thích 100% thư viện `.venv`, bố cục `GridSpec` đẹp cho báo cáo học phần. | Hardcode ngưỡng `EAR_THRESH=0.25`; cần đọc ngưỡng cá nhân hóa từ metadata/JSON phiên và bổ sung biểu đồ `svm_score` + event-level metrics. | **ADAPT** |
| 3 | `A1` `murugavel03` (`0863f68`) | `utils/face_metrics.py` L50-67 | `eye_aspect_ratio` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/face_metrics.py#L50-L67) | Tính EAR 6 điểm chuẩn MediaPipe. In: landmarks, indices, w, h. Out: `float`. | `numpy`, `scipy` | MIT | Giữ tọa độ `float64` (không mất độ chính xác như `A2`). | Thiếu guard `C < 1e-6` chống chia 0; nên dùng `np.linalg.norm` thuần NumPy cho nhẹ và tự triển khai sạch với type hints + validation. | **REIMPLEMENT** |
| 4 | `A1` `murugavel03` (`0863f68`) | `utils/face_metrics.py` L70-85 | `mouth_aspect_ratio` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/face_metrics.py#L70-L85) | Tính MAR. In: landmarks, w, h. Out: `float`. | `numpy`, `scipy` | MIT | Có `+ 1e-6`. | **Lỗi thuật toán**: đo `pts[2]` (`39`) tới `pts[6]` (`269`) là đoạn ngang môi trên, không phải độ mở dọc. | **REJECT** |
| 5 | `A1` `murugavel03` (`0863f68`) | `utils/face_metrics.py` L88-129 | `head_pose_angles` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/face_metrics.py#L88-L129) | Ước lượng pitch/yaw/roll bằng `solvePnP`. In: landmarks, w, h. Out: `(pitch, yaw, roll)`. | `numpy`, `cv2` | MIT | Minh họa đầy đủ pipeline `solvePnP` fallback. | Lỗi `float(euler_angles[0])` trên NumPy 2.x; `decomposeProjectionMatrix` hay nhảy ±180°; ưu tiên dùng `facial_transformation_matrixes` của MediaPipe Tasks API (và giữ `solvePnP` làm đối chiếu). | **REFERENCE ONLY** |
| 6 | `A1` `murugavel03` (`0863f68`) | `utils/alert_system.py` L18-90 | `AlertSystem` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/alert_system.py#L18-L90) | Quản lý cảnh báo đa mức + sóng sine không cần file `.wav`. In: `level`. Out: audio thread. | `pygame`, `numpy`, `threading` | MIT | Ý tưởng tổng hợp sóng sine NumPy tránh rắc rối bản quyền file `.wav`. | Phụ thuộc `pygame`; bug mono/stereo mismatch; cooldown chung chặn nâng cấp mức độ `CAUTION->DANGER`. Tự viết mới bằng `sounddevice` + `winsound` fallback với cooldown tách theo priority. | **REIMPLEMENT** |
| 7 | `A1` `murugavel03` (`0863f68`) | `monitor.py` L235-273 | `calibrate` | [Link](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/monitor.py#L235-L273) | Hiệu chuẩn EAR 3 giây. In: `cap`, `face_mesh`. Out: `float` threshold. | `cv2`, `numpy`, `mediapipe` (cũ) | MIT | UX đếm ngược trực quan. | Dùng `mean` (nhạy nháy mắt), dùng `mp.solutions`, dùng `time.time()`, không kiểm tra chất lượng mẫu. | **REFERENCE ONLY** |
| 8 | `A2` `imprvhub` (`a9172a1`) | `tests/conftest.py` L33-39 & `tests/test_robustness.py` L8-38 | `mock_video_capture`, `TestRobustness` | [Link](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/tests/test_robustness.py#L8-L38) | Khung unit test kiểm tra lỗi mở camera, lỗi đọc frame, giải phóng tài nguyên và đa độ phân giải. | `pytest`, `pytest-mock`, `numpy` | MIT | Repo duy nhất có ý thức kiểm thử lỗi I/O camera. | `pytest` chưa cài trong `.venv` (có thể dùng stdlib `unittest` + `unittest.mock` ngay lập tức, hoặc xin phê duyệt cài `pytest`). Cần tránh anti-pattern tự mock như `test_drowsiness_threshold`. | **ADAPT** |
| 9 | `A2` `imprvhub` (`a9172a1`) | `somnolence_detection.py` L6-103 | `DrowsinessDetector` | [Link](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/somnolence_detection.py#L6-L103) | Vòng lặp phát hiện ngủ gật đơn giản bằng EAR. | `cv2`, `mediapipe` (cũ), `scipy`, `numpy` | MIT | Ngắn gọn, dễ hiểu cho người mới. | Dùng `mp.solutions`, ép `int` landmark, đếm frame cố định, không reset counter khi mất mặt, trộn UI với logic. | **REJECT** |
| 10 | `A3` `GeekySalami` (`afab8e4`) | `Finale_wth_mndppe.py` L1-188 | `Eye_aspect_ratio`, `perform_detection`, `play_alarm_sound` | [Link](https://github.com/GeekySalami/Rule-Based-Driver-Drowsiness-Detection/blob/afab8e4d2ee184986da86f3502e8146eaa1b3e30/Finale_wth_mndppe.py#L1-L188) | Đo EAR ngược + cảnh báo + Tkinter UI. | `cv2`, `mediapipe` (cũ), `pygame`, `tkinter` | **NONE** | Không có. | Thiếu license; chia cho 0; `sleep(3)` treo luồng; treo Tkinter; README sai lệch hoàn toàn. | **REJECT** |
| 11 | `A4` `esraaH2` (`b16531f`) | `server/server4.py` L130-150 | `infer` (Phase 1 Median Calib & Phase 2 Hysteresis Rule) | [Link](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/server/server4.py#L130-L150) | Calibration bằng `np.median` + bộ đếm hysteresis (`+1` khi nhắm, `-2` khi mở) chống nhiễu 1 frame và lọc chớp mắt. | `numpy` | MIT | Hai ý tưởng thuật toán thực tế và có giá trị nhất trong toàn bộ 8 repo. | Cần bỏ FastAPI/BiLSTM/biến global và chuyển từ đếm frame phụ thuộc `fps` sang tích phân thời gian thực `dt` (leaky integrator tính bằng giây). | **ADAPT** (ý tưởng & logic) |
| 12 | `A4` `esraaH2` (`b16531f`) | `module/BiLSTM4FetCluResult.ipynb` Cell 8 | Person-disjoint split logic | [Link](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/module/BiLSTM4FetCluResult.ipynb) | Chia train/val/test theo `person_id` kèm `assert` không giao nhau. | `numpy`, `pandas` | MIT | Ngăn data leakage giữa cùng một người. | Áp dụng nguyên tắc cho `subject_id` của MRL Eye Dataset, nâng cấp thêm stratification theo tỷ lệ lớp và đeo kính. | **REFERENCE ONLY** |
| 13 | `A4` `esraaH2` (`b16531f`) | `server/server4.py` L23-41, `Client-side/C4F.py` | `BiLSTM_Attention`, client-server HTTP | [Link](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/server/server4.py#L23-L41) | Mô hình BiLSTM-Attention PyTorch và kiến trúc edge-cloud. | `torch`, `fastapi`, `requests` | MIT | Kiến trúc privacy-preserving thú vị. | Ngoài phạm vi đề tài `Giam_Sat_Tai_Xe`; bug truyền sai FPS hiệu dụng. | **REJECT** |
| 14 | `B5` `Practical-CV` (`e13910a`) | `detect_drowsiness.py` L1-160 | `eye_aspect_ratio`, main loop | [Link](https://github.com/Practical-CV/Drowsiness-detection-with-OpenCV/blob/e13910a60233243b0b298e74fc584c2d8dd6934e/detect_drowsiness.py#L1-L160) | Phát hiện buồn ngủ cổ điển bằng dlib 68-pt. | `dlib`, `imutils`, `playsound` | **NONE** | Chuẩn hóa lịch sử công thức EAR. | Thiếu license; công nghệ dlib cũ; typo `t.deamon`. | **REJECT** |
| 15 | `B6` `kishore1035` (`960777e`) | `main.py` L12-22, L80-90 | Rotating logger & `safe_release` | [Link](https://github.com/kishore1035/Drowsiness-Detector/blob/960777e3489fa2a2dc731b6195aeb4ab13917232/main.py#L12-L22) | Cấu hình `RotatingFileHandler` và giải phóng tài nguyên `try/finally`. | Stdlib `logging` | MIT | Không phụ thuộc thư viện ngoài, ổn định khi chạy dài. | Bọc thành module logging/context manager dùng chung, bỏ `bare except`. | **ADAPT** |
| 16 | `B6` `kishore1035` (`960777e`) | `download_model.py` L21-97 | `download_and_extract` | [Link](https://github.com/kishore1035/Drowsiness-Detector/blob/960777e3489fa2a2dc731b6195aeb4ab13917232/download_model.py#L21-L97) | Tải tệp model lớn bằng `urllib.request` có progress bar & dọn dẹp lỗi. | Stdlib (`urllib`, `os`, `time`) | MIT | Hữu ích cho script setup tải `face_landmarker.task` sau này. | Bỏ phần giải nén `bz2`, bổ sung kiểm tra SHA-256 checksum cho `face_landmarker.task`. | **ADAPT** (cho phase triển khai sau) |
| 17 | `B7` `VEDANKAR` (`26f25a1`) | `utils/facial_features.py` L20-64 | `mouth_aspect_ratio` (inner lip), `rotationMatrixToEulerAngles` | [Link](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project/blob/26f25a1be8e4b87cddd7bf3cd20d4df744924ee8/utils/facial_features.py#L20-L64) | MAR 3 cặp dọc môi trong; chuyển ma trận xoay `R` -> góc Euler. | `numpy`, `scipy`, `math` | **NONE** | Môi trong phản ánh mở miệng chính xác hơn; công thức Euler từ `R` chuẩn toán học. | Không có license -> tuyệt đối không sao chép code; chỉ tham khảo công thức toán chuẩn (Slabaugh / OpenCV) để tự viết mới cho MediaPipe. | **REFERENCE ONLY** |
| 18 | `B8` `ANUBprad` (`6931e98`) | `config.yaml`, `app/features.py`, `app/state.py` | Cấu trúc tách module + `DrowsyState` | [Link](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/app/state.py#L1-L29) | Tách config/features/state/alert và kiểm tra độ bền theo giây. | `time`, `numpy`, `pyyaml` | **NONE** | Gọn gàng, dễ giải thích khi bảo vệ báo cáo. | Không có license; dùng `time.time()` không monotonic; không reset khi mất mặt; dùng JSON/dataclass stdlib thay PyYAML. | **REFERENCE ONLY** |

---

## 9. License and Attribution

### 9.1. Kiểm toán giấy phép các Repository (`[VERIFIED]`)

| Repository | File License tại commit | Loại giấy phép | Quyền sao chép / chỉnh sửa mã nguồn | Nghĩa vụ nếu tái sử dụng |
|---|---|---|---|---|
| `A1` `murugavel03` | `LICENSE` | **MIT** | Được phép (kể cả chỉnh sửa) | Giữ nguyên copyright notice & toàn văn giấy phép MIT |
| `A2` `imprvhub` | `LICENSE.md` | **MIT** | Được phép | Giữ nguyên `Copyright (c) 2024 Iván Luna` & toàn văn MIT |
| `A3` `GeekySalami` | *Không có* | **All Rights Reserved** (mặc định) | **CẤM sao chép** | Chỉ tham khảo ý tưởng (`REJECT`/`REFERENCE ONLY`) |
| `A4` `esraaH2` | `LICENSE` | **MIT** | Được phép | Giữ nguyên `Copyright (c) 2026 Esra Halboup` & toàn văn MIT |
| `B5` `Practical-CV` | *Không có* | **All Rights Reserved** (nguồn PyImageSearch) | **CẤM sao chép** | Chỉ tham khảo lý thuyết (`REJECT`/`REFERENCE ONLY`) |
| `B6` `kishore1035` | `LICENSE` | **MIT** | Được phép | Giữ nguyên `Copyright (c) 2026 kishore1035` & toàn văn MIT |
| `B7` `VEDANKAR` | *Không có* | **All Rights Reserved** | **CẤM sao chép** | Chỉ tham khảo công thức chuẩn (`REFERENCE ONLY`) |
| `B8` `ANUBprad` | *Không có* (chỉ 1 dòng README) | **Custom/Missing** ("academic and educational use only", không cấp quyền phái sinh rõ ràng) | **KHÔNG sao chép** | Phân loại `REFERENCE ONLY` |

### 9.2. Giấy phép thư viện, model, dataset và tài sản âm thanh

- **Thư viện trong `.venv` (`[VERIFIED]` từ `importlib.metadata`):**
  - `opencv-contrib-python` (`5.1.0.95`), `mediapipe` (`1.3.0`): **Apache-2.0**.
  - `numpy`, `scipy`, `scikit-learn`, `scikit-image`, `joblib`, `pandas`, `seaborn`, `psutil`, `ipykernel`: **BSD-3-Clause** (hoặc BSD tương thích; NumPy kèm các thành phần MIT/0BSD/Zlib/CC0).
  - `matplotlib`: **Matplotlib License** (PSF-based, permissive).
  - `sounddevice` (`0.5.6`): **MIT**.
  - Tất cả đều tương thích tốt cho dự án học phần và phân phối mã nguồn mở permissive.
- **Model MediaPipe (`face_landmarker.task`):** Phân phối bởi Google AI Edge / MediaPipe dưới giấy phép **Apache-2.0** (`[VERIFIED]` theo tài liệu chính thức Google/MediaPipe). Cần ghi nhận nguồn Google MediaPipe và Apache-2.0 notice khi sử dụng.
- **MRL Eye Dataset:** Phát triển bởi Media Research Lab (VSB-Technical University of Ostrava, Radovan Fusek) cho mục đích **nghiên cứu và học thuật** (`[VERIFIED]` theo thông tin công bố; một số bản đóng gói lại trên Kaggle gắn nhãn MIT nhưng cần dẫn nguồn học thuật gốc của VSB-TUO và **không commit dữ liệu ảnh gốc vào Git**).
- **Audio assets:** Các tệp `.mp3`/`.wav` trong `A3`, `B5`, `B6`, `B7` **không ghi rõ nguồn bản quyền âm thanh** (`[UNVERIFIED]`), còn trong `B8` là file rỗng. **Khuyến nghị:** Không lấy bất kỳ tệp âm thanh nào từ các repo trên; tự tổng hợp âm báo (sine/square beep bằng NumPy + `sounddevice`, hoặc `winsound.Beep`) để đạt **0% rủi ro bản quyền âm thanh**.

### 9.3. Đề xuất nội dung cho `THIRD_PARTY_NOTICES.md` (tạo ở giai đoạn triển khai sau) (`[PROPOSED]`)

Trong giai đoạn implementation (chưa tạo trong nhiệm vụ này), tệp `THIRD_PARTY_NOTICES.md` cần bao gồm:
1. Danh sách thư viện cốt lõi và giấy phép (OpenCV Apache-2.0, MediaPipe & `face_landmarker.task` Apache-2.0, scikit-learn / scikit-image / SciPy / NumPy / Pandas / Seaborn / psutil BSD, Matplotlib PSF, sounddevice MIT).
2. Trích dẫn học thuật cho **MRL Eye Dataset** (VSB-TUO, Fusek 2018) và các bài báo thuật toán (Soukupová & Čech 2016 cho EAR; Abtahi et al. 2014 cho MAR).
3. Chỉ liệt kê các repo MIT (`murugavel03`, `imprvhub`, `esraaH2`, `kishore1035`) **nếu và chỉ nếu** nhóm thực sự kế thừa mã nguồn từ chúng, kèm nguyên văn copyright header và bản sao giấy phép MIT + ghi rõ những phần nhóm đã chỉnh sửa.

---

## 10. Dependency Compatibility

| Thư viện / Thành phần | Trong `.venv` hiện tại | Tương thích Python 3.12.8 & Windows | Rủi ro tương thích cần lưu ý (`[VERIFIED]`) |
|---|---|---|---|
| `mediapipe==1.3.0` | Có | Tốt (Tasks API) | **Breaking change:** Không có `mp.solutions`. Bắt buộc dùng `mediapipe.tasks.python.vision.FaceLandmarker` với `RunningMode.VIDEO` (cung cấp `timestamp_ms` tăng nghiêm ngặt) hoặc `IMAGE`. |
| `opencv-contrib-python==5.1.0.95` | Có | Tốt | Đầy đủ `VideoCapture`, `solvePnP`, `Rodrigues`, `RQDecomp3x3`, `cvtColor`, `CLAHE`. Lưu ý không gọi `cv2.imshow` từ luồng phụ. |
| `numpy==2.5.5` | Có | Tốt | NumPy 2.x cấm ép mảng 1D/2D 1 phần tử sang scalar bằng `float(arr)` (phải dùng `.item()` hoặc indexing đầy đủ `arr[0, 0]`). |
| `scikit-learn==1.10.0` | Có | Tốt | `LinearSVC(dual='auto')` sẵn sàng; chú ý tương thích phiên bản khi `joblib.load()` (lưu kèm metadata `sklearn.__version__`). |
| `scikit-image==0.26.0` | Có | Tốt | `hog(..., channel_axis=None)` cho ảnh xám 2D (tham số cũ `multichannel` đã bị loại bỏ từ lâu). |
| `sounddevice==0.5.6` | Có | Tốt | Phụ thuộc PortAudio (đã đóng gói sẵn wheel Windows); cần `try/except` fallback sang `winsound` hoặc silent mode nếu máy không có thiết bị audio. |
| `psutil==7.2.2` | Có | Tốt | Đo CPU% và RSS memory dễ dàng cho thực nghiệm. |
| `pytest` / `pyyaml` / `pygame` / `dlib` | **Không có** | N/A | **Không cần cài** `pygame`, `playsound`, `dlib`, `pyyaml` (dùng `json`/`dataclasses` + `sounddevice`/`winsound` + MediaPipe Tasks). Riêng `pytest` có thể thay bằng stdlib `unittest` hoặc đề xuất Project Lead cho phép thêm vào dev-dependencies ở giai đoạn sau. |

---

## 11. Eye State Classification Research

### 11.1. Phân biệt rõ hai bài toán dùng HOG + Linear SVM (`[VERIFIED]`)

Một nhầm lẫn rất phổ biến trong các dự án sinh viên (thấy rõ ở `B5`, `B6`, `B7`) là đánh đồng hai ứng dụng hoàn toàn khác nhau của HOG + Linear SVM:

| Đặc điểm | HOG + Linear SVM cho **Face Detection** (như `dlib`) | HOG + Linear SVM cho **Eye State Classification** (yêu cầu của `Giam_Sat_Tai_Xe`) |
|---|---|---|
| **Mục tiêu** | Định vị hộp giới hạn (bounding box) khuôn mặt trên toàn khung hình (sliding window + image pyramid). | Phân loại nhị phân ảnh ROI 1 mắt đã cắt sẵn: `Open (1)` vs `Closed (0)`. |
| **Nguồn gốc** | Pretrained sẵn trong `dlib.get_frontal_face_detector()`. | **Nhóm tự huấn luyện** trên MRL Eye Dataset bằng `skimage.feature.hog` + `sklearn.svm.LinearSVC`. |
| **Vai trò trong dự án** | **KHÔNG dùng** (MediaPipe Face Landmarker đã đảm nhận định vị khuôn mặt & 478 điểm mốc nhanh và bền vững hơn nhiều). | **Thành phần ML cốt lõi bắt buộc** của đề tài. |

### 11.2. Thiết kế Pipeline Eye ROI -> HOG -> Linear SVM tích hợp với MediaPipe (`[PROPOSED]`)

1. **Chọn tập landmark mắt (`[VERIFIED]` từ `FaceLandmarksConnections`):**
   - Mắt trái giải phẫu (Subject Left): 16 điểm `FACE_LANDMARKS_LEFT_EYE` (góc trong `362`, góc ngoài `263`, đỉnh trên `386`, đáy dưới `374`, cùng cụm EAR `[362, 385, 387, 263, 373, 380]`).
   - Mắt phải giải phẫu (Subject Right): 16 điểm `FACE_LANDMARKS_RIGHT_EYE` (góc ngoài `33`, góc trong `133`, đỉnh trên `159`, đáy dưới `145`, cùng cụm EAR `[33, 160, 158, 133, 153, 144]`).
   - **Quy ước nhất quán:** Luôn chạy MediaPipe trên **khung hình gốc chưa lật (`unflipped`)** để nhãn trái/phải giải phẫu và hướng góc yaw khớp hoàn toàn với `eyeBlinkLeft`/`eyeBlinkRight` và tài xế thực tế; chỉ lật ảnh ở bước hiển thị cuối cùng nếu cần (mirror view).
2. **Trích xuất Eye ROI chuẩn hóa kích thước & xoay (Eye ROI Extraction):**
   - **Bài toán nhạy cảm nhất khi tích hợp MediaPipe + MRL Eye Dataset:** Nếu chỉ lấy tight bounding box quanh 16 điểm mí mắt, khi mắt nhắm chiều cao hộp tiến gần về 0 -> ảnh bị kéo giãn biến dạng hoàn toàn!
   - **Giải pháp chuẩn (`[PROPOSED]`):** Tính tâm mắt $c = \frac{1}{2}(p_{\text{outer}} + p_{\text{inner}})$ và bề rộng mắt $w_{\text{eye}} = \|p_{\text{outer}} - p_{\text{inner}}\|_2$. Cắt **hình vuông** quanh tâm $c$ với cạnh $S = \alpha \cdot w_{\text{eye}}$ (đề xuất thử nghiệm $\alpha \in [1.5, 1.8]$ để khớp tỷ lệ khuôn cắt của MRL Eye Dataset, bao gồm cả mí trên, lông mi và một phần chân mày/hốc mắt).
   - **Chuẩn hóa góc nghiêng (Roll alignment):** Nếu đầu nghiêng (`|roll| > 10°`), xoay nhẹ vùng cắt theo góc đường nối hai góc mắt (`atan2(dy, dx)`) để đặc trưng hướng gradient của HOG (mí mắt nằm ngang khi nhắm vs tròng đen cong khi mở) không bị trôi hướng.
   - Kiểm tra biên khung hình (`clip` hợp lệ) và đánh dấu chất lượng tracking kém nếu $w_{\text{eye}} < 16\text{ px}$ hoặc ROI bị cắt quá 20% ngoài khung ảnh.
3. **Tiền xử lý ảnh mắt (Preprocessing):**
   - Chuyển sang ảnh xám (grayscale) 1 kênh (từ khung ảnh gốc BGR -> Gray một lần duy nhất cho cả hai mắt).
   - Resize cố định về kích thước chuẩn `img_size` (đề xuất thử nghiệm `48x48` hoặc `64x64` — phù hợp kích thước trung bình ảnh mắt MRL ~60–100 px và giữ đủ chi tiết tròng đen/mí mắt mà vẫn nhẹ CPU).
   - Chuẩn hóa độ sáng/tương phản: thử nghiệm so sánh giữa không chuẩn hóa, chuẩn hóa min-max/z-score, và **CLAHE** (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))`) để giảm sai khác ánh sáng giữa ảnh hồng ngoại MRL và webcam RGB.
4. **Trích xuất đặc trưng HOG (`skimage.feature.hog`):**
   - Tham số ứng viên cần thử nghiệm trên tập validation: `orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm='L2-Hys'`, `transform_sqrt=True` (gamma normalization giúp bền sáng hơn).
   - Ví dụ với ảnh `48×48`, cell `8×8` -> lưới `6×6` cell -> `5×5` block `2×2` -> vector dài $5 \times 5 \times 4 \times 9 = 900$ chiều (rất nhẹ cho `LinearSVC`, suy luận < 0.2 ms trên CPU).
5. **Phân loại Linear SVM, Decision Score và Độ tin cậy:**
   - Huấn luyện `Pipeline([('scaler', StandardScaler()), ('svm', LinearSVC(C=..., class_weight='balanced'))])` (hoặc thử không scaler vì HOG đã `L2-Hys` normalized — kiểm chứng trên validation).
   - **Không chỉ lấy nhãn nhị phân `predict()` (0/1):** Luôn trích xuất **`decision_function(x)`** (khoảng cách có dấu tới siêu phẳng phân tách $s \in \mathbb{R}$, với $s > 0$ nghiêng về Open và $s < 0$ nghiêng về Closed).
   - Độ lớn $|s|$ phản ánh **biên độ tin cậy (margin confidence)**: khi $|s|$ nhỏ (gần siêu phẳng, ví dụ $|s| < 0.3$), mẫu rơi vào vùng mơ hồ (híp mắt, nheo mắt, lóa kính). Có thể hiệu chuẩn sang xác suất hậu nghiệm $P(\text{closed} \mid x)$ bằng `CalibratedClassifierCV` (Platt scaling / sigmoid) trên tập **validation** (tuyệt đối không dùng test set).
6. **Xử lý hai mắt trái/phải (`Left/Right Eye Handling`):**
   - Chạy HOG + SVM độc lập cho từng mắt -> thu được $(s_L, q_L)$ và $(s_R, q_R)$ (với $q$ là cờ chất lượng ROI).
   - Khi quay đầu nhẹ (yaw 15–30°), một mắt bị co phối cảnh hoặc khuất một phần mũi/gọng kính: mắt có bề rộng $w_{\text{eye}}$ lớn hơn và nằm trọn trong khung hình sẽ có chất lượng $q$ cao hơn -> ưu tiên mắt chất lượng tốt hoặc tính trung bình có trọng số thay vì trung bình mù quáng hai mắt.
   - Cần đối chiếu lật ngang (horizontal flip) hoặc huấn luyện augmentation lật ngang để bộ phân loại đối xứng tốt giữa mắt trái và mắt phải.

---

## 12. Blink/Squint/Yawn Analysis

Đây là **vấn đề kỹ thuật ưu tiên cao nhất** nhằm giảm báo động giả (false alarms) mà **không đánh đổi bằng việc bỏ sót nhắm mắt kéo dài (missed microsleep)**.

### 12.1. Giá trị và giới hạn thực tế của các tín hiệu

| Tín hiệu | Ý nghĩa vật lý | Điểm mạnh | Giới hạn thực tế (`[VERIFIED]` / `[PROPOSED]`) |
|---|---|---|---|
| **EAR** | Tỷ lệ mở dọc/ngang mí mắt từ 6 landmark. | Tính cực nhanh (<0.05 ms), liên tục, mượt. | Phụ thuộc mạnh kích thước mắt bẩm sinh, góc ngẩng/cúi đầu (pitch làm giảm EAR biểu kiến ngay cả khi mắt mở!), và gọng kính che landmark. |
| **HOG + Linear SVM (`score`)** | Phân tích trực tiếp cấu trúc gradient/texture bên trong mắt (tròng đen, lòng trắng, nếp mí). | Nhìn thấy **nội dung pixel thật** (phân biệt tốt hơn giữa mắt nhỏ vẫn thấy đồng tử vs mắt nhắm hoàn toàn). | Nhạy với domain shift (IR MRL -> RGB webcam), ánh sáng yếu/ngược sáng, phản chiếu lóa trên mắt kính. |
| **MAR** | Tỷ lệ mở dọc/ngang vành môi trong (ví dụ MediaPipe inner lips: ngang `78–308`, dọc `13–14`, `82–87`, `312–317`). | Dễ phát hiện mở miệng kéo dài (ngáp). | Nhầm với nói chuyện, hát, cười to, uống nước nếu không kiểm tra thời lượng (ngáp thường kéo dài 2–5 giây, đỉnh mở mượt) và tỷ lệ mở lớn. |
| **Eye Closure Duration ($T_{\text{closed}}$)** | Thời gian mắt duy trì trạng thái nhắm liên tục (có hysteresis). | Tín hiệu quyết định để tách chớp mắt tự nhiên (100–400 ms) khỏi nhắm mắt kéo dài ($\ge 1.5\text{–}2.0\text{ s}$). | Cần đo bằng đồng hồ monotonic/timestamp chuẩn, không đếm frame. |
| **Blink Duration & Frequency** | Độ dài mỗi lần chớp và số lần chớp/phút. | Chớp mắt chậm dần (>400–500 ms) là dấu hiệu sớm của buồn ngủ. | Tần suất chớp biến thiên rất mạnh theo cá nhân, khô mắt, điều hòa -> chỉ nên là chỉ số phụ trợ/logging, không dùng đơn lẻ để báo động đỏ. |
| **PERCLOS** | Tỷ lệ phần trăm thời gian mắt nhắm $\ge 80\%$ trong cửa sổ trượt (thường 60s). | Chỉ số chuẩn công nghiệp (NHTSA/Wierwille) phản ánh buồn ngủ tích lũy (mắt lim dim, chớp liên tục). | Độ trễ phản hồi chậm hơn phát hiện microsleep tức thời -> phù hợp làm cảnh báo sớm mức `CAUTION/WARNING`, không thay thế bộ phát hiện microsleep tức thời. |
| **Face Blendshapes (`eyeBlinkLeft/Right`, `eyeSquintLeft/Right`, `jawOpen`)** | Điểm số biểu cảm 0..1 từ mô hình MediaPipe Face Landmarker. | Đã chuẩn hóa sẵn phần nào theo giải phẫu khuôn mặt từ mạng học sâu của MediaPipe; tính kèm trong cùng 1 lượt inference. | **Giới hạn lớn:** (1) `eyeBlink` phản ánh độ khép mí tức thời (kể cả khi chớp mắt bình thường, nhìn xuống dưới, hoặc mắt nhỏ) -> **KHÔNG phải bằng chứng trực tiếp của ngủ gật**; (2) `eyeSquint` thường tăng đồng thời khi người dùng nhắm chặt mắt, cười hoặc ngáp -> **KHÔNG phải bằng chứng chắc chắn rằng người dùng đang tỉnh táo**; (3) Đây là hộp đen pretrained -> chỉ dùng làm hướng nghiên cứu bổ trợ nếu thực nghiệm chứng minh cải thiện được FA/min mà không làm tăng tỷ lệ bỏ sót. |

### 12.2. Ma trận phân biệt 11 tình huống hành vi (`[PROPOSED]`)

| # | Tình huống | EAR (so với $T_{\text{close}}$ cá nhân) | SVM `score` (Open > 0 / Closed < 0) | MAR / `jawOpen` | Thời lượng đóng mắt | Nguy cơ nhầm lẫn & Chiến lược xử lý đề xuất |
|---|---|---|---|---|---|---|
| 1 | **Mắt mở bình thường** | Cao ($\ge T_{\text{open}}$) | Dương rõ (`Open`) | Thấp | 0 s | Trạng thái `ALERT`. Cập nhật thống kê nền nếu ổn định. |
| 2 | **Chớp mắt tự nhiên** | Giảm sâu rất nhanh | Âm ngắn (`Closed`) | Thấp | **0.1 – 0.4 s** | Lọc tự nhiên nhờ ngưỡng thời gian kéo dài ($T_{\text{warn}} \ge 1.0\text{–}1.5\text{ s}$) và bộ tích phân hysteresis phân rã nhanh khi mở lại. |
| 3 | **Chớp mắt liên tục (rapid/heavy blinking)** | Giảm sâu lặp lại nhiều lần | Âm lặp lại | Thấp | Mỗi lần 0.2–0.5s nhưng tổng % đóng tăng | Bộ đếm microsleep ngắn không kích hoạt `DANGER`, nhưng **PERCLOS** (cửa sổ 30–60s) hoặc tần suất slow-blink tăng -> có thể đưa ra cảnh báo sớm `CAUTION` (kiểm chứng thực nghiệm). |
| 4 | **Híp mắt (mắt nhỏ bẩm sinh / cười)** | Giảm vừa (gần $T_{\text{close}}$ nếu không calibrate) | Dương nhẹ hoặc sát biên (`Open` vì vẫn thấy tròng đen) | Có thể tăng nhẹ khi cười | Kéo dài | **EAR cá nhân hóa** giải quyết mắt nhỏ bẩm sinh. Với cười/híp mắt, SVM vẫn thấy đồng tử (score dương) -> giảm báo động giả so với EAR đơn lẻ. |
| 5 | **Nheo mắt do ánh sáng chói** | Giảm vừa (thấp hơn baseline ~15–25%) | Dương nhẹ / sát biên (`eyeSquint` cao) | Thấp | Có thể nhiều giây | Không dùng `eyeSquint` để "vô hiệu hóa" cảnh báo ngủ gật! Thay vào đó dựa vào độ sâu khép mắt (EAR giảm >30–35% và SVM chắc chắn `Closed`) để tách nheo mắt một phần khỏi nhắm hẳn. |
| 6 | **Ngáp nhưng mắt vẫn mở** | Bình thường | Dương (`Open`) | Cao kéo dài (2–5 s) | 0 s | Ghi nhận sự kiện `YAWN` (cảnh báo nhẹ/nhắc nhở nếu ngáp lặp lại nhiều lần trong cửa sổ 3–5 phút), **không** báo `MICROSLEEP`. |
| 7 | **Ngáp kết hợp híp mắt** | Giảm nhẹ–vừa (cơ má đẩy mí dưới lên) | Dương yếu hoặc mơ hồ (`|score|` nhỏ) | Cao (2–5 s) | 1–3 s | Đây là nguyên nhân gây false alarm microsleep phổ biến nhất! Trong lúc MAR cao, có thể nâng yêu cầu xác nhận độ chắc chắn của SVM (chỉ tính đóng mắt khi SVM xác nhận `Closed` rõ rệt) **nhưng KHÔNG ĐƯỢC tắt hẳn phát hiện nhắm mắt kéo dài**. |
| 8 | **Ngáp kết hợp nhắm mắt hoàn toàn** | Giảm sâu | Âm rõ (`Closed`) | Cao | $\ge 2.0\text{ s}$ | **Quy tắc an toàn bắt buộc:** Không bỏ qua nhắm mắt kéo dài chỉ vì đang phát hiện ngáp! Nếu nhắm mắt hoàn toàn vượt ngưỡng an toàn (ví dụ $\ge 2.0\text{ s}$), vẫn kích hoạt cảnh báo ngủ gật ưu tiên cao hơn ngáp. |
| 9 | **Nhắm mắt kéo dài (Microsleep)** | Giảm sâu kéo dài | Âm rõ kéo dài | Thấp hoặc bất kỳ | $\ge 1.5\text{–}2.0\text{ s}$ | Kích hoạt `WARNING` -> `DANGER` (ưu tiên cao nhất, phát âm thanh khẩn cấp). |
| 10 | **Gật đầu (Head Nodding)** | Giảm mạnh (hoặc mất landmark mắt) | Âm hoặc ROI kém | Bất kỳ | Kèm pitch cúi sâu (>20–25°) | Kết hợp pitch cúi sâu kéo dài + nhắm mắt/mất mắt -> cảnh báo `DROWSINESS / HEAD NOD` mức cao (không để mất landmark mắt khi cúi gục mặt vô tình reset bộ đếm về `ALERT`!). |
| 11 | **Mất khả năng theo dõi khuôn mặt** | N/A | N/A | N/A | N/A | Chuyển trạng thái `TRACKING_LOST` sau grace period ngắn (ví dụ 0.5–1.0s), hiển thị thông báo rõ ràng; **không** giả định tài xế đang tỉnh táo và cũng **không** phát còi microsleep ngay nếu mới quay ra khỏi khung hình (trừ trường hợp vừa nhắm mắt kéo dài rồi gục đầu ra ngoài khung hình -> giữ mức cảnh báo ngắn hạn). |

---

## 13. EAR Calibration Research

Không tồn tại một ngưỡng EAR cố định duy nhất (như `0.25` ở `A1`/`A2`/`B6`/`B7` hay `0.30` ở `B5`) phù hợp cho mọi tài xế. Người có mắt nhỏ tự nhiên có thể có EAR mở mắt chỉ `0.20–0.23` (báo động giả liên tục nếu dùng `0.25`), trong khi người có mắt to có EAR mở `0.36–0.42` (khi mắt lim dim còn `0.26` vẫn bị bỏ sót!).

### 13.1. Công thức và Chiến lược Calibration đề xuất (`[PROPOSED]`)

1. **Công thức EAR chuẩn an toàn (float64, chống chia 0):**
   $$\text{EAR} = \frac{\|p_2 - p_6\|_2 + \|p_3 - p_5\|_2}{2 \cdot \|p_1 - p_4\|_2 + \epsilon}, \quad \epsilon = 10^{-6}$$
   Tính riêng $\text{EAR}_L$, $\text{EAR}_R$ bằng tọa độ thực (`float`) chưa làm tròn sang `int`.
2. **Median-based Calibration có lọc chất lượng (cải tiến từ `A4`):**
   - Thời lượng đề xuất: **3.0 – 5.0 giây** (yêu cầu ít nhất `N >= 45` khung hình hợp lệ — ưu tiên đếm theo thời gian + số mẫu tối thiểu, không chỉ đếm frame).
   - **Điều kiện chấp nhận mẫu calibration (Calibration Quality Gating):** Chỉ đưa frame vào tập mẫu calibration khi:
     - Phát hiện khuôn mặt ổn định;
     - Hướng đầu nhìn thẳng (`|yaw| < 15°`, `|pitch| < 15°`, `|roll| < 15°`);
     - Không có biểu hiện ngáp (`MAR < 0.5`) và không đang chớp mắt: áp dụng **trimmed median** (ví dụ lấy median của **60%–70% giá trị cao nhất**, hoặc lọc các mẫu nhỏ hơn `0.8 * P75`) để loại bỏ hoàn toàn các frame chớp mắt trong cửa sổ 3–5 giây!
   - Kiểm tra độ ổn định: Nếu `IQR` hoặc `MAD` quá lớn (người dùng cử động mạnh/nhắm mắt suốt lúc calibration) -> yêu cầu hiệu chuẩn lại hoặc cảnh báo chất lượng calibration thấp.
3. **Ngưỡng cá nhân hóa kèm Hysteresis (Hai ngưỡng chống rung):**
   - Từ baseline $\text{EAR}_{\text{base}}$ (tính riêng cho mắt trái $\text{EAR}_{L,\text{base}}$, mắt phải $\text{EAR}_{R,\text{base}}$ và trung bình):
     - Ngưỡng đóng mắt: $T_{\text{close}} = k_{\text{close}} \cdot \text{EAR}_{\text{base}}$ (ứng viên thực nghiệm $k_{\text{close}} \in [0.65, 0.78]$, khởi điểm thử nghiệm `0.72`–`0.75`).
     - Ngưỡng mở lại mắt (Hysteresis): $T_{\text{open}} = k_{\text{open}} \cdot \text{EAR}_{\text{base}}$ với $k_{\text{open}} > k_{\text{close}}$ (ví dụ $k_{\text{open}} = k_{\text{close}} + 0.05$). Khi mắt đã ở trạng thái `CLOSED`, EAR phải vượt qua $T_{\text{open}}$ mới tính là mở lại -> triệt tiêu dao động chập chờn quanh ngưỡng!
   - Làm mượt tín hiệu: **EMA** ($\alpha \in [0.3, 0.5]$) hoặc **median filter 3 frame** (giảm nhiễu 1 frame nhưng không làm trễ cạnh chớp mắt quá nhiều như cửa sổ quá dài).
4. **Adaptive Threshold (Thận trọng):** Không tự động hạ $\text{EAR}_{\text{base}}$ liên tục trong quá trình lái (nguy cơ nghiêm trọng: nếu tài xế buồn ngủ dần khiến mắt lim dim kéo dài, thuật toán thích nghi chậm có thể nhầm mắt lim dim là "baseline mới" và ngừng cảnh báo!). Nếu có cập nhật thích nghi, chỉ cho phép hiệu chuẩn thủ công lại bằng phím tắt hoặc cập nhật cực chậm chỉ trên các frame chắc chắn tỉnh táo (SVM `Open` độ tin cậy cao + đầu thẳng).

### 13.2. Phân tích 6 trường hợp biên (`[PROPOSED]`)

| Trường hợp biên | Ảnh hưởng tới EAR | Giải pháp đề xuất |
|---|---|---|
| **Mắt nhỏ tự nhiên** | $\text{EAR}_{\text{base}}$ thấp (`0.18–0.23`), biên độ mở–đóng hẹp hơn. | Calibration cá nhân hóa tỷ lệ theo $\text{EAR}_{\text{base}}$ kết hợp SVM phân loại pixel mắt (không phụ thuộc tuyệt đối vào ngưỡng `0.25`). |
| **Mắt to tự nhiên** | $\text{EAR}_{\text{base}}$ cao (`0.35–0.42`), ngưỡng cố định `0.25` gây bỏ sót lim dim. | Tỷ lệ $0.72\text{–}0.75 \times \text{EAR}_{\text{base}}$ tự nâng ngưỡng lên `~0.27–0.31`, phát hiện sớm trạng thái sụp mí. |
| **Hai mắt độ mở khác nhau (bất đối xứng)** | Trung bình 2 mắt bị kéo lệch hoặc 1 mắt luôn thấp hơn ngưỡng chung. | Lưu baseline riêng $\text{EAR}_{L,\text{base}}, \text{EAR}_{R,\text{base}}$ và chuẩn hóa về **tỷ lệ mở tương đối** $r_L = \text{EAR}_L / \text{EAR}_{L,\text{base}}$, $r_R = \text{EAR}_R / \text{EAR}_{R,\text{base}}$ trước khi tổng hợp! |
| **Đeo kính** | Gọng kính dày hoặc ánh lóa làm landmark mí mắt rung nhẹ, giảm độ chính xác cục bộ. | Lọc nhiễu median 3 frame + theo dõi độ ổn định landmark + tập validation riêng có đeo kính cho HOG+SVM. |
| **Thay đổi khoảng cách camera** | Về lý thuyết EAR là tỷ lệ bất biến theo tỷ lệ phóng đại (scale-invariant); tuy nhiên khi quá xa ($w_{\text{eye}} < 16\text{ px}$), độ phân giải giảm làm nhiễu tăng. | Giám sát chất lượng kích thước mắt $w_{\text{eye}}$; báo cảnh báo chất lượng tracking nếu người dùng quá xa camera. |
| **Thay đổi góc khuôn mặt (yaw/pitch)** | Quay ngang (yaw > 25°) làm mắt phía xa bị co bề rộng mạnh -> EAR biến dạng; cúi đầu (pitch > 15°) làm EAR giảm biểu kiến. | Khi `|yaw| > 20°`, chỉ trọng số cao cho mắt gần camera hơn; khi `|yaw| > 35°` chuyển sang nhánh theo dõi Head Pose distraction thay vì tin tưởng tuyệt đối vào EAR. |

---

## 14. Hybrid Detection Alternatives

Không mặc định rằng hệ thống hybrid luôn tốt hơn phương pháp đơn lẻ; toàn bộ 4 phương án sau cần được so sánh định lượng bằng thực nghiệm (ablation study).

### 14.1. Bốn phương án kiến trúc phát hiện cần kiểm thử (`[PROPOSED]`)

- **Phương án A (Baseline Hình học):** Personalized EAR + Temporal Detector.
- **Phương án B (Baseline Học máy):** Self-trained HOG + Linear SVM + Temporal Detector.
- **Phương án C (Hybrid Cốt lõi — Ưu tiên thực nghiệm chính):** Self-trained HOG + Linear SVM + Personalized EAR + Temporal Detector.
- **Phương án D (Hybrid Mở rộng — Chỉ giữ nếu có bằng chứng):** Phương án C + MediaPipe Face Blendshapes (`eyeBlinkLeft/Right`, `eyeSquintLeft/Right`, `jawOpen`) trong tầng phân tích phụ trợ / trọng tài.

### 14.2. Ma trận phân tích tình huống đồng thuận & xung đột (EAR vs HOG+SVM) (`[PROPOSED]`)

| Trạng thái đầu vào | Giải thích vật lý thường gặp | Nguy cơ nếu xử lý sai | Hướng xử lý thử nghiệm |
|---|---|---|---|
| **EAR = Open, SVM = Open** | Mắt mở rõ ràng | Thấp | `EYE_OPEN` (độ tin cậy cao). |
| **EAR = Closed, SVM = Closed** | Mắt nhắm chắc chắn | Thấp | `EYE_CLOSED` (độ tin cậy cao). |
| **EAR thấp, SVM = Open (`score` dương rõ)** | Híp mắt, cười, mắt nhỏ, nheo mắt, cúi nhẹ đầu (vẫn lộ tròng đen) | Nếu dùng luật **OR** đơn giản -> **False Alarm** cao. | Nếu SVM tin cậy cao (`score > +m_high`) và EAR chỉ giảm mức trung bình (không chạm đáy nhắm hẳn) -> ưu tiên `OPEN / SQUINT` (giảm FA). Tuy nhiên nếu EAR giảm cực sâu (gần 0) kéo dài -> xem xét SVM bị lóa kính/domain shift! |
| **EAR cao, SVM = Closed (`score` âm rõ)** | Gọng kính làm landmark mí mở ảo, hoặc ánh sáng tối/bóng đổ làm mắt đen thẫm khiến SVM tưởng nhắm | Nếu dùng luật **AND** -> có thể bỏ sót khi landmark kẹt ở gọng kính; nếu dùng **OR** -> dễ báo động giả trong phòng tối. | Kiểm tra độ lớn `|score|` và độ ổn định landmark; log sự kiện xung đột để phân tích lỗi trong ablation study. |
| **SVM `|score|` thấp (gần siêu phẳng)** | Vùng chuyển tiếp (lim dim 50%, chuyển trạng thái chớp, nhiễu ánh sáng) | Quyết định nhị phân của SVM dao động liên tục | **Confidence-gated arbitration:** Khi `|score| < margin_tau`, giảm trọng số SVM và dựa nhiều hơn vào $r_{\text{EAR}} = \text{EAR} / \text{EAR}_{\text{base}}$ (đã làm mượt). |
| **Landmark không ổn định (jitter lớn)** | Chuyển động nhanh, mờ nhòe (motion blur), tay che mặt | Cả EAR và vùng cắt Eye ROI đều lệch vị trí mắt | Bỏ qua cập nhật trạng thái trong frame lỗi (hold trạng thái trước trong giới hạn ngắn), giảm độ tin cậy tracking. |
| **1 mắt mất theo dõi / khuất góc nghiêng** | Quay đầu nhẹ, tóc/tay che một bên | Trung bình 2 mắt bị hỏng hoàn toàn | Tự động chuyển sang đánh giá trên **mắt còn lại có chất lượng tốt** (kèm hạ nhẹ mức tin cậy). |
| **Cả 2 mắt không theo dõi được** | Quay đầu sâu, gục mặt, rời khung hình, tối hoàn toàn | Reset counter sai lúc gục đầu gây bỏ sót tai nạn | Chuyển sang `TRACKING_LOST` (nếu trước đó đang tỉnh) hoặc giữ cảnh báo ngắn hạn nếu chuyển trực tiếp từ `EYE_CLOSED` + `pitch` cúi sâu. |

### 14.3. Phân tích đặc biệt: Nguy cơ bỏ sót của luật `AND` giữa EAR và SVM (`[PROPOSED]`)

Một cạm bẫy kinh điển khi kết hợp `EAR_closed AND SVM_closed` là **suy giảm Recall nghiêm trọng (False Negative — bỏ sót microsleep)**:
- Giả sử độ nhạy (Recall) của EAR là $R_{\text{EAR}} = 0.90$ và của SVM là $R_{\text{SVM}} = 0.88$. Nếu lỗi phần nào độc lập (ví dụ tài xế đeo kính có ánh lóa nhẹ làm SVM đôi khi dự đoán nhầm `Open`, hoặc góc camera hơi cao làm EAR giảm chưa đủ sâu qua ngưỡng), xác suất cả hai **cùng** báo `Closed` ở mọi frame liên tục trong 2 giây có thể tụt xuống dưới $0.80$, khiến bộ đếm bị gián đoạn và **bỏ sót hoàn toàn cơn ngủ gật nguy hiểm**!
- **Các cơ chế Fusion thay thế đáng kiểm thử (chưa chốt cứng phương án cuối):**
  1. **Fusion F1 — Score-level Weighted Fusion:** Chuẩn hóa cả hai tín hiệu về điểm xác suất nhắm mắt $p_{\text{EAR}} \in [0, 1]$ (từ tỷ lệ $\text{EAR}/\text{EAR}_{\text{base}}$ qua hàm sigmoid/piecewise linear) và $p_{\text{SVM}} \in [0, 1]$ (từ Platt-calibrated `decision_function`), tính $p_{\text{closed}} = w \cdot p_{\text{SVM}} + (1 - w) \cdot p_{\text{EAR}}$ (thử $w \in \{0.3, 0.5, 0.7\}$ trên validation set).
  2. **Fusion F2 — Confidence-Gated Fusion:** Mặc định dùng đồng thuận/trọng số, nhưng nếu **một trong hai** nguồn báo đóng mắt với độ chắc chắn cực cao (ví dụ $r_{\text{EAR}} < 0.50$ hoặc $p_{\text{SVM}} > 0.90$) thì vẫn ghi nhận `CLOSED` để bảo toàn Recall an toàn (tránh kẹt do luật `AND` cứng).
  3. **Fusion F3 — Asymmetric Dual-Threshold (Safety-First):** Dùng đồng thuận (`EAR + SVM`) để kích hoạt cảnh báo sớm mức `CAUTION` (giữ FA/min thấp), nhưng cho phép tín hiệu đóng mắt cực sâu bền bỉ kích hoạt `DANGER` ở mức an toàn.

---

## 15. Head Pose Research

### 15.1. So sánh hai phương pháp ước lượng tư thế đầu (Yaw, Pitch, Roll)

| Tiêu chí | Phương pháp 1: MediaPipe `facial_transformation_matrixes` (`[VERIFIED]` có trong API 1.3.0) | Phương pháp 2: OpenCV `cv2.solvePnP` từ 6 điểm 2D (`A1`, `B7`) |
|---|---|---|
| **Nguồn dữ liệu** | Ma trận biến đổi đồng nhất $4 \times 4$ tính sẵn từ mạng 3D canonical face model của MediaPipe Tasks. | Khớp 6 điểm 2D với mô hình 3D cố định tự khai báo + ma trận nội tại camera xấp xỉ (`f = frame_w`). |
| **Chi phí tính toán** | Gần như **0 ms** thêm (tính cùng lượt inference Face Landmarker). | Rất nhẹ (~0.1 ms), nhưng phải quản lý thêm hệ tọa độ và `MODEL_POINTS_3D`. |
| **Độ ổn định góc** | Ổn định hơn vì dựa trên toàn bộ lưới mặt 3D chuẩn hóa, không bị sai lệch do tỷ lệ 3D tùy tiện như `MODEL_POINTS_3D` ở `A1`/`B7` (cằm cách mũi 330mm!). | Dễ bị sai tỷ lệ pitch/yaw nếu tỷ lệ khuôn mặt lệch mô hình 3D hoặc `decomposeProjectionMatrix` bị nhảy dấu ±180°. |
| **Cách trích xuất Euler** | Trích ma trận xoay $R = M[:3, :3]$, chuẩn hóa trực giao (nếu có scale) rồi phân rã bằng `cv2.RQDecomp3x3(R)` hoặc `atan2` nhất quán. | `cv2.Rodrigues(rvec)` -> `cv2.RQDecomp3x3` hoặc `atan2` (không dùng `decomposeProjectionMatrix` như `A1`). |
| **Khuyến nghị (`[PROPOSED]`)** | **Ưu tiên chính** (cần kiểm chứng quy ước dấu trục X/Y/Z thực tế ngay khi có `face_landmarker.task`). | Giữ làm **phương án đối chiếu / fallback** nếu ma trận biến đổi vắng mặt. |

### 15.2. Hiệu chuẩn tư thế đầu & Góc tương đối (Head Pose Calibration) (`[PROPOSED]`)

Camera đặt trên bàn học, trên laptop hay taplo xe hiếm khi ngang chính diện tầm mắt (thường thấp hơn tầm mắt 10°–20°, tạo ra góc pitch nền khác 0° ngay cả khi nhìn thẳng!). Do đó **bắt buộc phải dùng góc tương đối**:
$$\Delta\text{yaw}(t) = \text{yaw}(t) - \text{yaw}_{\text{base}}, \quad \Delta\text{pitch}(t) = \text{pitch}(t) - \text{pitch}_{\text{base}}, \quad \Delta\text{roll}(t) = \text{roll}(t) - \text{roll}_{\text{base}}$$
trong đó $(\text{yaw}_{\text{base}}, \text{pitch}_{\text{base}}, \text{roll}_{\text{base}})$ là **median** thu được đồng thời trong bước calibration nhìn thẳng 3–5 giây lúc đầu phiên.

### 15.3. Phân tích 8 kịch bản hướng đầu & Giới hạn khái niệm (`[PROPOSED]`)

| Kịch bản | Đặc trưng góc tương đối & thời lượng | Xử lý đề xuất |
|---|---|---|
| **1. Nhìn thẳng** | $\|\Delta\text{yaw}\| < 20°$, $\|\Delta\text{pitch}\| < 15°$ | Bình thường (`ALERT`). |
| **2. Quay đầu nhanh** | $\|\Delta\text{yaw}\| > 25°$ trong `< 1.0 s` | **Không cảnh báo** (lọc bằng thời lượng tối thiểu). |
| **3. Liếc gương chiếu hậu / đồng hồ** | $\|\Delta\text{yaw}\| \approx 20\text{–}35°$ hoặc cúi nhẹ trong `0.5 – 1.5 s` | **Không cảnh báo**; đề xuất ngưỡng thời gian mất tập trung quay đầu thử nghiệm từ `2.0 – 3.0 s` (giống hướng dẫn NHTSA về khoảng nhìn rời đường >2 giây, sẽ kiểm chứng thực nghiệm). |
| **4. Quay đầu kéo dài** | $\|\Delta\text{yaw}\| > \theta_{\text{yaw}}$ (thử nghiệm $25°\text{–}35°$) kéo dài $\ge T_{\text{distract}}$ (`2.0–3.0 s`) | Kích hoạt cảnh báo `DISTRACTION (LOOKING AWAY)`. |
| **5. Cúi đầu ngắn** | $\Delta\text{pitch}$ cúi xuống `< 1.5 s` (nhìn bảng điều khiển) | Không cảnh báo. |
| **6. Cúi đầu kéo dài** | $\Delta\text{pitch}$ cúi xuống $> \theta_{\text{pitch}}$ (thử nghiệm $18°\text{–}25°$) kéo dài $\ge 2.0\text{ s}$ | Cảnh báo `DISTRACTION / LOOKING DOWN` (nếu kèm nhắm mắt hoặc mất landmark mắt -> nâng mức cảnh báo `DROWSINESS`). |
| **7. Gật đầu (Head Nodding)** | $\Delta\text{pitch}$ lao xuống nhanh theo chu kỳ hoặc cúi sâu kèm nhắm mắt | Dấu hiệu buồn ngủ nặng -> ưu tiên cảnh báo `DROWSINESS / HEAD NOD`. |
| **8. Mất khuôn mặt** | Không có face landmarks (do quay quá 50–60° hoặc gục đầu hẳn) | Nếu ngay trước khi mất mặt góc yaw/pitch đang lệch mạnh -> duy trì trạng thái `DISTRACTION` hoặc `DROWSINESS` ngắn hạn rồi chuyển `TRACKING_LOST` rõ ràng. |

> **Giới hạn nhận thức bắt buộc nêu rõ trong báo cáo bảo vệ:**
> 1. **Head direction $\neq$ Eye gaze:** Tài xế có thể giữ đầu thẳng nhưng đảo mắt nhìn sang điện thoại hoặc nhìn gương; ngược lại có thể xoay đầu nhẹ nhưng vẫn liếc mắt về phía trước.
> 2. **Head direction $\neq$ Cognitive attention:** Hướng đầu nhìn thẳng vào đường **không chứng minh** tài xế đang tập trung nhận thức (ví dụ trạng thái "nhìn mà không thấy" — highway hypnosis / mind wandering). Do đó hệ thống chỉ phát hiện **dấu hiệu mất tập trung thị giác dựa trên tư thế đầu (head-pose-based visual distraction proxy)**, không khẳng định đo được sự tập trung nhận thức của con người.

---

## 16. Temporal Detection and Alert Strategy

### 16.1. So sánh cơ chế phân tích thời gian (`[VERIFIED]` qua khảo sát 8 repo + `[PROPOSED]`)

| Cơ chế | Đại diện trong 8 repo | Ưu điểm | Nhược điểm & Ảnh hưởng FPS/Drop | Khuyến nghị cho `Giam_Sat_Tai_Xe` |
|---|---|---|---|---|
| **Frame counting thuần** | `A1`, `A2`, `A3`, `B5`, `B6`, `B7` | Dễ viết (`counter += 1`). | **Phụ thuộc hoàn toàn vào FPS:** 30 frame ở 30 FPS là 1.0s nhưng ở 10 FPS thành 3.0s (bỏ sót nguy hiểm!). | **LOẠI BỎ.** |
| **Timestamp-based duration** | `B8` (`time.time()`) | Bất biến theo FPS. | `time.time()` có thể nhảy lùi/nhảy cóc khi đồng bộ NTP; reset tức thời khi 1 frame nhiễu. | **DÙNG LÀM NỀN TẢNG**, nâng cấp bằng `time.monotonic()` / video timestamp. |
| **Leaky Integrator + Hysteresis theo thời gian** | Ý tưởng từ `A4` (`+1/-2`) chuyển sang đơn vị giây `dt` | Bất biến theo FPS, **chống 1–2 frame nhiễu reset bộ đếm**, tự tan nhanh sau chớp mắt bình thường. | Cần chặn trần `dt` (ví dụ `dt = min(dt, 0.25s)`) để 1 lần lag/freeze không cộng dồn giả. | **KHUYẾN NGHỊ CHÍNH** cho phát hiện nhắm mắt kéo dài & quay đầu kéo dài. |
| **Sliding Window (PERCLOS / Blink rate)** | `A4` (pred buffer 9 frame) | Đánh giá xu hướng buồn ngủ tích lũy (30–60s). | Phản hồi chậm hơn microsleep tức thời. | Dùng làm chỉ số bổ trợ (`CAUTION` sớm & logging). |
| **State Machine + Debouncing + Cooldown** | `A1` (4 mức), `B7` (cooldown riêng) | Chuyển trạng thái rõ ràng, dễ kiểm thử, tránh nhấp nháy cảnh báo. | Thiết kế sai làm chặn leo thang mức độ (lỗi ở `A1`). | **KHUYẾN NGHỊ CHÍNH**, cho phép mức ưu tiên cao hơn **ngắt/vượt cooldown** của mức thấp hơn. |

### 16.2. Xử lý nguồn thời gian cho Webcam vs Video file & Sự cố luồng (`[PROPOSED]`)

- **Chế độ Live Webcam:** Sử dụng **`time.monotonic()`** (bất biến trước chỉnh giờ hệ thống/NTP). `timestamp_ms = int((t_now - t_start) * 1000)` đảm bảo tăng nghiêm ngặt cho `FaceLandmarker.detect_for_video(mp_image, timestamp_ms)` (nếu `timestamp_ms <= prev_ts_ms`, đặt `timestamp_ms = prev_ts_ms + 1`).
- **Chế độ Recorded Video File:** **Không** dùng wall-clock `time.monotonic()` vì tốc độ đọc/xử lý file video có thể nhanh hơn hoặc chậm hơn thời gian thực (playback speed skew)! Thay vào đó dùng timestamp của video: ưu tiên `frame_idx / video_fps` (nếu `CAP_PROP_FPS` hợp lệ trong `[5, 120]`) hoặc `CAP_PROP_POS_MSEC` với bộ kiểm tra tăng đơn điệu (nếu có timestamp discontinuity / nhảy cóc bất thường -> kẹp `dt` về `1 / nominal_fps`).
- **Ảnh hưởng của Frame Drops / Webcam Latency / Tracking Interruption:**
  - Kẹp `dt_effective = min(dt, MAX_DT_STEP)` (ví dụ `MAX_DT_STEP = 0.25 s`) để một cú giật máy 2 giây không lập tức kích hoạt microsleep giả.
  - Khi mất tracking khuôn mặt trong `< 0.5 s`: tạm giữ (freeze) bộ tích phân, chưa reset ngay; nếu mất `>= 0.5 s`: chuyển sang `TRACKING_LOST` (ngoại lệ: nếu ngay trước đó đang `DANGER` hoặc `EYE_CLOSED` kéo dài kèm cúi đầu sâu -> duy trì cảnh báo thêm một khoảng hold ngắn trước khi chuyển `TRACKING_LOST`).
- **Lưu ý ngưỡng thời gian:** Mọi giá trị như `1.5s`, `2.0s`, `2.5s` trong các repository đều là giả định chưa được kiểm chứng trên môi trường của nhóm -> cần ghi cấu hình tham số hóa và tinh chỉnh trên tập **validation** của nhóm, không sao chép mù quáng.

### 16.3. Chiến lược Cảnh báo (Alert Management) tương thích Windows (`[VERIFIED]` + `[PROPOSED]`)

1. **Phân cấp ưu tiên (Alert Priority):**
   - `P0 — DANGER` (Microsleep / Nhắm mắt kéo dài nghiêm trọng hoặc gật đầu kéo dài): Banner đỏ nổi bật + âm báo khẩn cấp tần số cao ngắt quãng.
   - `P1 — WARNING` (Mắt nhắm quá ngưỡng cảnh báo sớm hoặc Mất tập trung quay/cúi đầu kéo dài): Banner cam + âm báo cảnh báo trung bình.
   - `P2 — CAUTION` (Ngáp lặp lại nhiều lần / PERCLOS tăng cao): Banner vàng + âm báo nhẹ (tùy chọn tắt/bật).
   - `P3 — TRACKING_LOST`: Banner xám/vàng nhạt hiển thị rõ *"NO FACE / TRACKING LOST"* (không phát còi ngủ gật gây khó chịu).
   - `P4 — ALERT / CALIBRATING`: Trạng thái bình thường / đang hiệu chuẩn.
2. **Chống trùng lặp & Phục hồi (Cooldown & Recovery):**
   - Cooldown theo từng mức cảnh báo, nhưng **luôn cho phép nâng cấp ưu tiên** (`P2 -> P1 -> P0` phát ngay lập tức không bị kẹt bởi cooldown của mức thấp hơn).
   - **Alert Recovery:** Phải duy trì trạng thái bình thường liên tục tối thiểu `0.5 s` (hysteresis recovery) trước khi hạ hoàn toàn trạng thái báo động và tắt âm thanh, tránh hiện tượng âm báo bật–tắt chập chờn liên tục.
3. **Giải pháp âm thanh Non-blocking trên Windows (không cài thêm thư viện):**
   - **Phương án 1 (Khuyến nghị chính — `sounddevice==0.5.6`, đã cài sẵn trong `.venv`, giấy phép MIT):** Tổng hợp sẵn 2–3 mảng sóng sine ngắn trong bộ nhớ bằng NumPy (ví dụ 880 Hz cho Warning, 1400 Hz nhịp đôi cho Danger) lúc khởi tạo -> gọi `sd.play(wave, samplerate=44100, blocking=False)`! **Ưu điểm:** Không chặn vòng lặp video, không cần sinh nhiều `threading.Thread`, dừng tức thời bằng `sd.stop()`, và không phụ thuộc bất kỳ tệp `.wav/.mp3` bên ngoài nào.
   - **Phương án 2 (Fallback — `winsound`, stdlib Windows):** Nếu `sounddevice` lỗi thiết bị, rơi về `winsound.Beep(freq, dur)` chạy trong 1 worker thread duy nhất có `queue`/`Event` (không tạo vô hạn thread mỗi frame), hoặc chế độ `visual-only` (graceful degradation) nếu chạy trên máy không có loa.

---

## 17. Dataset and Training Strategy

### 17.1. Đặc tả MRL Eye Dataset (`[VERIFIED]` theo nguồn VSB-TUO)

- **Quy mô:** **84,898 ảnh** vùng mắt đơn sắc (grayscale từ camera hồng ngoại), thu thập từ **37 chủ thể** (33 nam, 4 nữ) trong nhiều điều kiện ánh sáng, kính và phản xạ khác nhau.
- **Định dạng tên file chứa toàn bộ nhãn & metadata:**
  `[subject_id]_[image_id]_[gender]_[glasses]_[eye_state]_[reflections]_[lighting]_[sensor_id].png`
  - `subject_id`: `s0001` .. `s0037` (chìa khóa bắt buộc để chia tập độc lập chủ thể).
  - `gender`: `0` (nam), `1` (nữ).
  - `glasses`: `0` (không kính), `1` (có kính).
  - `eye_state`: `0` (**Closed**), `1` (**Open**) — **nhãn mục tiêu**.
  - `reflections`: `0` (không), `1` (nhỏ), `2` (lớn).
  - `lighting`: `0` (xấu), `1` (tốt).
  - `sensor_id`: `01` (Intel RealSense RS300), `02` (IDS Imaging), `03` (Aptina).

### 17.2. Chiến lược chia dữ liệu & Chống rò rỉ dữ liệu (Data Leakage Prevention) (`[PROPOSED]`)

1. **Subject-Independent Split (Bắt buộc):**
   - Chia **37 chủ thể** thành 3 tập hoàn toàn tách biệt theo `subject_id` (ví dụ: **25 Train / 6 Validation / 6 Test**, xấp xỉ 68% / 16% / 16%), kết hợp `StratifiedGroupKFold` trên tập Train+Val (5-fold CV theo `subject_id`) để chọn siêu tham số HOG và `C` của `LinearSVC`.
   - Khẳng định tự động bằng `assert`: giao tập `subject_id` giữa Train–Val, Train–Test, Val–Test phải bằng $\emptyset$ (kế thừa kỷ luật tốt từ `A4`).
   - Cân bằng phân bố metadata giữa các tập: đảm bảo cả 3 tập đều có mẫu đeo kính (`glasses=1`), phản xạ lớn (`reflections=2`), ánh sáng kém (`lighting=0`) và cả nam/nữ (vì chỉ có 4 chủ thể nữ, nên phân bổ chủ động ít nhất 1 nữ ở Val và 1 nữ ở Test).
2. **Các bẫy Data Leakage cần tuyệt đối tránh:**
   - **Bẫy 1 (Frame-level random split):** Chia ngẫu nhiên 84,898 ảnh khiến các frame liên tiếp gần như y hệt nhau của cùng 1 người rơi vào cả Train và Test -> tạo Accuracy ảo ~99% nhưng thất bại trên người lạ!
   - **Bẫy 2 (Preprocessing leakage):** Fit `StandardScaler` trên toàn bộ dataset trước khi split -> bắt buộc chỉ `.fit()` trên tập Train (hoặc bên trong `sklearn.pipeline.Pipeline`).
   - **Bẫy 3 (Test set contamination):** Dùng tập Test 6 chủ thể cuối cùng để chọn tham số HOG, `C`, hay chọn ngưỡng quyết định/trọng số fusion -> **CẤM**. Mọi tinh chỉnh chỉ được thực hiện trên Train/Val; tập Test chỉ được đánh giá **một lần duy nhất** để báo cáo.

### 17.3. IR-to-RGB Domain Shift & Khả năng tổng quát hóa lên Webcam (`[PROPOSED]`)

MRL Eye Dataset được chụp bằng cảm biến **cận hồng ngoại (Near-IR)**, trong khi hệ thống của nhóm chạy trên **webcam RGB thông thường**. Sự khác biệt miền (domain shift) bao gồm:
- Trong ảnh IR, đồng tử và tròng đen có độ tương phản rõ hơn dưới ánh sáng yếu, ít nhiễu màu da, và ánh sáng phản xạ trên kính có dạng đốm trắng gọn hơn; ngược lại ảnh RGB webcam chịu ảnh hưởng mạnh của nhiệt độ màu, bóng hốc mắt, nhiễu ISO trong phòng thiếu sáng và lóa màn hình lên tròng kính.
- **Chiến lược giảm thiểu domain shift:**
  1. **Tiền xử lý thống nhất miền:** Chuyển ảnh RGB webcam sang luminance grayscale (hoặc kiểm thử kênh đỏ/xám + CLAHE cục bộ + `transform_sqrt=True` trong HOG) vì HOG dựa trên **hướng gradient cường độ sáng** chứ không dựa vào giá trị pixel tuyệt đối hay màu sắc -> vốn có độ bền với domain shift cao hơn pixel thô.
  2. **Data Augmentation có kiểm soát trên tập Train MRL:** Lật ngang (horizontal flip), xoay nhỏ ($\pm 10°$), thay đổi độ sáng/tương phản/gamma, thêm nhẹ Gaussian blur/noise mô phỏng webcam độ phân giải thấp, cắt dịch tâm nhẹ ($\pm 5\text{–}10\%$) mô phỏng sai số định vị landmark MediaPipe.
  3. **Thu thập tập dữ liệu Webcam bổ sung (RGB Validation/Test Set của nhóm):**
     - **Bắt buộc cho đánh giá thực tế** (nhưng không thu thập trong nhiệm vụ nghiên cứu này).
     - Quy mô khuyến nghị khả thi cho dự án học phần: **5–8 tình nguyện viên** (thành viên nhóm và bạn bè, ngồi an toàn tại bàn, có văn bản đồng thuận nội bộ, ẩn danh mã `w01..w08`), quay các đoạn video ngắn 60–90 giây ở 2 điều kiện ánh sáng (đủ sáng & hơi thiếu sáng) bao gồm các tình huống khó: (a) mắt mở nhìn thẳng, (b) chớp mắt bình thường, (c) mắt nhỏ tự nhiên / híp mắt / cười, (d) nheo mắt, (e) ngáp (mở mắt & nhắm mắt), (f) nhắm mắt kéo dài giả lập (2–3 giây), (g) đeo kính, (h) quay đầu / cúi đầu.
     - Dùng 1 phần chủ thể webcam cho **validation/threshold calibration** (và thử nghiệm tùy chọn domain adaptation / fine-tune bổ sung nếu gap IR->RGB lớn) và giữ riêng 2–3 chủ thể webcam **chưa từng thấy** làm **RGB generalization test set**.

### 17.4. Serialization & Reproducibility (`[PROPOSED]`)

- Lưu toàn bộ `sklearn.pipeline.Pipeline` bằng `joblib.dump()` kèm tệp `model_metadata.json` ghi rõ: `random_seed`, danh sách `train/val/test subject_id`, tham số HOG (`img_size`, `orientations`, `pixels_per_cell`, `cells_per_block`, `block_norm`, `roi_scale`), siêu tham số `LinearSVC`, phiên bản `scikit-learn`/`scikit-image`/`numpy`, và kết quả Validation.

---

## 18. Experimental Evaluation Plan

> **Nguyên tắc học thuật bắt buộc:** Báo cáo phải phân tách rạch ròi 3 nhóm số liệu: (1) `[AUTHOR REPORTED]` từ các repo/bài báo ngoài (như 94.52% BiLSTM của `A4` hay 28.3 FPS của `A1`), (2) kết quả tái kiểm chứng (nếu có), và (3) **kết quả thực nghiệm tương lai của nhóm `Giam_Sat_Tai_Xe`**. Tuyệt đối không lấy số liệu từ repo khác làm kết quả của nhóm.

### 18.1. Bộ chỉ số đánh giá 3 tầng (`[PROPOSED]`)

| Tầng đánh giá | Chỉ số định lượng | Mục tiêu & Ý nghĩa |
|---|---|---|
| **1. Frame-level** (trên MRL Test set & RGB Webcam Test set có gán nhãn frame) | Accuracy, Precision, Recall (đặc biệt Recall lớp `Closed`), F1-score, ROC-AUC / PR-AUC (dựa trên `decision_function`), Confusion Matrix (phân rã thêm theo nhóm: có kính vs không kính, ánh sáng tốt vs xấu). | Đánh giá chất lượng phân loại mắt thuần túy của HOG+Linear SVM và so sánh với EAR đơn lẻ. |
| **2. Event-level** (trên chuỗi video kịch bản có gán mốc thời gian `[t_start, t_end]` từng sự kiện) | - **Correctly Detected Events (TP events)** & Event Recall<br>- **Missed Events (FN events)** — chỉ số an toàn quan trọng nhất!<br>- **False Alarms per Minute (FA/min)** trên kịch bản tỉnh táo + híp mắt + ngáp + liếc gương<br>- **Detection Latency (s):** $t_{\text{alert}} - t_{\text{event\_onset}}$<br>- **Tracking Availability (%):** tỷ lệ frame có face landmarks hợp lệ. | Phản ánh đúng trải nghiệm và độ tin cậy thực tế (Accuracy mức frame 95% vẫn có thể gây 3 báo động giả/phút hoặc bỏ sót microsleep!). |
| **3. System Performance** (đo trên máy tính phổ thông của nhóm bằng `time.perf_counter()` và `psutil`) | - **End-to-end FPS** (mean, P5/min)<br>- **Per-stage latency (ms):** Capture, MediaPipe FaceLandmarker, Eye ROI + HOG + SVM, EAR/MAR/HeadPose + Temporal, HUD Rendering<br>- **CPU usage (%)** & **Memory RSS (MB)** (đo qua `psutil.Process()`). | Chứng minh hệ thống chạy mượt thời gian thực trên CPU phổ thông, không rò rỉ bộ nhớ. |

### 18.2. Thiết kế Ablation Study (So sánh có kiểm soát) (`[PROPOSED]`)

Thực hiện so sánh công bằng trên **cùng bộ video test ẩn danh** theo 4 cấu hình:
1. **Exp-1 (A):** Personalized EAR + Temporal (không SVM).
2. **Exp-2 (B):** HOG + Linear SVM + Temporal (không EAR).
3. **Exp-3 (C):** Hybrid HOG + Linear SVM + Personalized EAR + Temporal (so sánh các biến thể fusion F1/F2/F3 và luật AND/OR để chứng minh định lượng rủi ro của luật AND).
4. **Exp-4 (D — Tùy chọn):** Exp-3 + Face Blendshapes (`eyeBlink`/`eyeSquint`/`jawOpen`) -> chỉ giữ lại trong phiên bản cuối nếu cải thiện rõ rệt FA/min mà **không** làm tăng Missed Events.
5. **Exp-5 (Calibration Ablation):** So sánh Fixed EAR `0.25` vs Median Personalized EAR trên nhóm người mắt nhỏ tự nhiên.

### 18.3. Quy trình thử nghiệm an toàn (`[PROPOSED]`)

- **TUYỆT ĐỐI KHÔNG** thử nghiệm hệ thống khi đang điều khiển ô tô/xe máy thực tế trên đường công cộng hoặc khu vực có phương tiện lưu thông.
- Toàn bộ video kiểm thử được ghi nhận trong **phòng/ghế ngồi cố định tại chỗ (stationary seated setup)**, mô phỏng có kiểm soát các hành vi: nhìn thẳng, chớp mắt bình thường, chớp nhanh, híp mắt/cười, nheo mắt dưới đèn bàn, ngáp, nhắm mắt giả lập 2–3 giây, liếc trái/phải nhanh (<1s) và quay đầu kéo dài (3s), cúi đầu ngắn và kéo dài, đeo kính cận/kính râm trong suốt.

---

## 19. Performance Considerations

Mục tiêu khả thi trên laptop/PC phổ thông (CPU không GPU rời): **≥ 20–30 FPS** (tức tổng thời gian xử lý mỗi frame **≤ 33–50 ms**).

### 19.1. Ngân sách độ trễ dự kiến & Điểm nghẽn tiềm năng (`[PROPOSED]`)

| Giai đoạn | Ước lượng chi phí CPU (640×480) | Nguồn lãng phí phổ biến thấy ở các repo | Biện pháp tối ưu sạch (không over-engineering) |
|---|---|---|---|
| **Capture & Resize** | ~2–5 ms | Đọc độ phân giải 1080p/4K không cần thiết; buffer webcam bị ứ đọng frame cũ. | Đặt độ phân giải mục tiêu `640×480` (hoặc `800×600` nếu cần ROI mắt rõ hơn); đặt `CAP_PROP_BUFFERSIZE = 1` nếu driver hỗ trợ (`A4`). |
| **Chuyển đổi không gian màu** | ~1–2 ms | Chuyển BGR->RGB->Gray lặp lại nhiều lần ở các module khác nhau. | Thực hiện **1 lần `BGR -> RGB`** cho MediaPipe và **1 lần `BGR -> Gray`** (chỉ cắt ROI rồi mới chuyển Gray trên patch nhỏ ~80×80 px thay vì toàn ảnh 640×480!). |
| **MediaPipe Face Landmarker** | ~15–25 ms (ước lượng, cần đo thực tế khi có `.task`) | Vẽ toàn bộ lưới 468 điểm tesselation mỗi frame (`A1`, `A3`). | Tắt vẽ mesh mặc định (chỉ bật khi debug); dùng `RunningMode.VIDEO` để tận dụng tracking giữa các frame thay vì chạy face detector lại từ đầu mỗi frame! |
| **Eye ROI + HOG + LinearSVC (2 mắt)** | ~1–4 ms (ước lượng với patch `48×48` / `64×64`) | Cắt/resize lại không cần thiết hoặc gọi inference khi không có khuôn mặt. | Chỉ chạy HOG+SVM khi phát hiện khuôn mặt và kích thước mắt đạt tối thiểu; dùng `LinearSVC` (phép nhân vô hướng vector $w^\top x + b$, tốc độ micro-giây). |
| **HUD Rendering & Logging** | ~2–5 ms | `A1` gọi `img.copy()` toàn khung hình 5–6 lần/frame trong `draw_filled_rect` và `flush()` CSV mỗi frame. | Vẽ trực tiếp hoặc chỉ blend trên **vùng ROI nhỏ** của banner thay vì `img.copy()` toàn ảnh; ghi log CSV theo bộ đệm (flush mỗi 1–2 giây hoặc khi có sự kiện). |
| **Resource Cleanup** | N/A | `A2`, `A3` không đóng `face_mesh` hoặc không giải phóng camera khi có exception. | Bọc toàn bộ vòng lặp trong `try ... finally` + context manager (`with FaceLandmarker...`) giải phóng `VideoCapture`, `FaceLandmarker`, `sd.stop()`, `SessionLogger.close()`, `cv2.destroyAllWindows()`. |

> **Nguyên tắc chống tối ưu sớm:** Không xây dựng kiến trúc đa tiến trình (multiprocessing) hay bất đồng bộ phức tạp ngay từ đầu; trước tiên triển khai pipeline đồng bộ sạch, đo profiler từng bước bằng `time.perf_counter()`, chỉ tối ưu đúng điểm nghẽn có bằng chứng đo đạc.

---

## 20. Proposed Architecture

Kiến trúc đề xuất áp dụng **KISS, DRY, YAGNI, Separation of Concerns** và **Dependency Inversion** ở mức tối giản — đủ sạch để kiểm thử đơn vị mà không gây quá tải cho thành viên mới học CV/ML. **Chưa tạo bất kỳ module nào trong nhiệm vụ này và chưa chốt cứng GUI framework** (giao diện ban đầu chỉ nên là một `DisplayAdapter` nhẹ dùng OpenCV HUD, tách rời hoàn toàn khỏi lõi xử lý để sau này có thể đổi sang Tkinter/khác nếu cần).

### 20.1. Luồng dữ liệu & Hướng phụ thuộc (`[PROPOSED]`)

```mermaid
flowchart LR
    Config["config (Dataclasses / JSON)"] --> App["orchestrator / pipeline"]
    VideoIn["video_input (Webcam / Video + Timestamp)"] --> App
    App --> Tracker["face_tracker (MediaPipe Tasks FaceLandmarker)"]
    Tracker --> Metrics["geometry_metrics (EAR, MAR, HeadPose, Blendshapes)"]
    Tracker --> EyeROI["eye_roi_extractor (Square Crop + Roll Align + Quality)"]
    EyeROI --> EyeClf["eye_classifier (HOG + LinearSVC + Calibrated Score)"]
    Metrics --> Calib["calibrator (Median EAR & Neutral Head Pose)"]
    Metrics --> Fusion["fusion_temporal (Fusion + Leaky Hysteresis + State Machine)"]
    EyeClf --> Fusion
    Calib --> Fusion
    Fusion --> Alert["alert_manager (Priority + Cooldown + sounddevice/winsound)"]
    Fusion --> Logger["session_logger (Buffered CSV + Metadata JSON)"]
    Fusion --> UI["ui_adapter (OpenCV HUD — Decoupled)"]
    Logger --> Eval["evaluation (Frame/Event Metrics + Plots)"]
```

**Hướng phụ thuộc (Dependency Direction):**
- Các module lõi (`geometry_metrics`, `eye_roi_extractor`, `eye_classifier`, `calibrator`, `fusion_temporal`) **chỉ phụ thuộc vào `config` và cấu trúc dữ liệu thuần (`dataclasses` / NumPy)** — KHÔNG phụ thuộc vào OpenCV window, camera hay audio.
- Nhờ đó, toàn bộ logic nghiệp vụ có thể kiểm thử đơn vị nhanh, xác định (deterministic) mà không cần webcam hay file `.task`.

### 20.2. Ranh giới và Trách nhiệm từng Module (`[PROPOSED]`)

| Module đề xuất | Trách nhiệm duy nhất (Single Responsibility) | Đầu vào -> Đầu ra chính |
|---|---|---|
| `config` | Định nghĩa dataclass cấu hình (ngưỡng, thời gian, tham số HOG, đường dẫn model), đọc/ghi JSON, kiểm tra hợp lệ tham số. | JSON/CLI args -> `AppConfig` |
| `video_input` | Bọc `cv2.VideoCapture` cho cả webcam và video file; cung cấp `FramePacket(frame, timestamp_sec, timestamp_ms, is_live, frame_idx)`; xử lý mất kết nối & giải phóng an toàn. | Source index/path -> `FramePacket` |
| `face_tracker` | Bọc `mediapipe.tasks.python.vision.FaceLandmarker` (`RunningMode.VIDEO`); trả về `FaceObservation(landmarks, blendshapes, transform_matrix, has_face)`. | `FramePacket` -> `FaceObservation` |
| `eye_roi_extractor` | Trích xuất ROI vuông chuẩn hóa góc roll cho mắt trái & mắt phải + điểm chất lượng (`roi_left, roi_right, quality_left, quality_right`). | `frame, landmarks` -> `EyeROIPair` |
| `eye_classifier` | Tiền xử lý ảnh mắt + trích HOG + suy luận `LinearSVC` (`decision_function`, xác suất hiệu chuẩn); tách riêng script huấn luyện offline (`training/`). | `EyeROIPair` -> `EyeClassificationResult` |
| `geometry_metrics` | Tính `EAR_L/R`, `MAR` (inner lips), trích `yaw/pitch/roll` từ `facial_transformation_matrixes` (có tùy chọn `solvePnP` đối chiếu) và đọc blendshapes chọn lọc. | `FaceObservation` -> `GeometricMetrics` |
| `calibrator` | Hiệu chuẩn đầu phiên 3–5s theo trimmed median (EAR riêng từng mắt + góc đầu trung tính) có kiểm tra chất lượng mẫu. | Chuỗi `GeometricMetrics` -> `CalibrationProfile` |
| `fusion_temporal` | Kết hợp tín hiệu (cấu hình chọn được giữa Mode A/B/C/D để chạy ablation), bộ tích phân thời gian hysteresis (`dt`), bộ đếm blink/yawn/PERCLOS, và State Machine (`CALIBRATING`, `ALERT`, `CAUTION`, `WARNING`, `DANGER`, `TRACKING_LOST`). | `Metrics + EyeClf + Calib + dt` -> `DriverStateSnapshot` |
| `alert_manager` | Ánh xạ `DriverStateSnapshot` -> tín hiệu cảnh báo ưu tiên, quản lý cooldown cho phép leo thang mức độ, phát âm thanh non-blocking (`sounddevice` -> fallback `winsound` -> silent). | `DriverStateSnapshot` -> Audio/Event trigger |
| `session_logger` | Ghi chuỗi trạng thái ra CSV có buffer + file JSON metadata phiên (chứa `CalibrationProfile` & cấu hình). | `DriverStateSnapshot` -> CSV + JSON |
| `ui_adapter` | Vẽ HUD trực quan (thanh trạng thái, EAR/SVM score, góc đầu, trạng thái tracking/calibration); không chứa logic phát hiện. | `frame + DriverStateSnapshot` -> Annotated frame |
| `evaluation` | Scripts đánh giá offline: tính Frame-level metrics, Event-level metrics (TP/FN/FA per min/Latency), so sánh Ablation và vẽ biểu đồ báo cáo. | CSV logs + Ground-truth JSON -> Bảng & PNG |

### 20.3. Xử lý lỗi & Chiến lược kiểm thử (`[PROPOSED]`)

- **Error Handling & Tracking Lost:** Mọi thành phần I/O (camera, audio, file model) thất bại có kiểm soát với thông báo lỗi rõ ràng; nếu thiếu thiết bị audio -> tự động chạy chế độ cảnh báo hình ảnh; nếu mất frame tạm thời -> retry có giới hạn; nếu mất khuôn mặt -> kích hoạt trạng thái `TRACKING_LOST` minh bạch.
- **Testing Strategy:**
  - **Unit Tests (không cần webcam/model):** Kiểm tra `EAR`/`MAR` trên tọa độ chuẩn hóa & trường hợp biên chia 0; kiểm tra `calibrator` với chuỗi có chớp mắt & đầu quay; kiểm tra `fusion_temporal` với kịch bản tổng hợp thời gian thực ở 10 FPS, 30 FPS, rớt frame 0.5s, chớp mắt 0.3s, ngáp 3s, microsleep 2.0s, mất tracking sau cúi đầu; kiểm tra `alert_manager` nâng cấp ưu tiên vượt cooldown.
  - **Integration Tests:** Chạy pipeline end-to-end trên một đoạn video ngắn cố định (headless mode, không mở cửa sổ) để đảm bảo không crash và ghi đủ log CSV.

---

## 21. Proposed Development Roadmap

Lộ trình 5 giai đoạn theo hướng tăng dần giá trị và có bằng chứng thực nghiệm ở từng bước (`[PROPOSED]`):

1. **Giai đoạn 1 — Dữ liệu & Mô hình HOG + Linear SVM (ML Core):**
   - Chuẩn bị bộ loader phân tích tên file MRL Eye Dataset và tạo subject-independent split (Train/Val/Test cố định theo `subject_id`).
   - Huấn luyện & tinh chỉnh `HOG + LinearSVC` trên tập Train/Val (CV theo `subject_id`), hiệu chuẩn xác suất trên Val, đánh giá 1 lần trên MRL Test Set và lưu model + metadata.
2. **Giai đoạn 2 — Pipeline MediaPipe Tasks API & Calibration:**
   - Tải và xác minh `face_landmarker.task` (sau khi được phê duyệt), kiểm chứng quy ước dấu `facial_transformation_matrixes` và blendshapes thực tế trên `mediapipe==1.3.0`.
   - Xây dựng `video_input`, `face_tracker`, `geometry_metrics`, `eye_roi_extractor`, `calibrator` và kiểm thử đơn vị toàn bộ module toán học.
3. **Giai đoạn 3 — Temporal State Machine, Head Pose & Alerting:**
   - Triển khai `fusion_temporal` (hỗ trợ bật/tắt 4 chế độ A/B/C/D qua config), `alert_manager` (`sounddevice`/`winsound`), `session_logger`, và `ui_adapter` cơ bản.
   - Viết đầy đủ unit test kiểm chứng bất biến theo FPS, xử lý tracking-lost và tình huống biên.
4. **Giai đoạn 4 — Thu thập tập Webcam RGB & Thực nghiệm Ablation:**
   - Thu thập tập video kiểm thử an toàn tại chỗ (có mắt nhỏ, đeo kính, híp mắt, ngáp, nhắm mắt kéo dài, quay/cúi đầu) và gán nhãn mốc sự kiện.
   - Chạy thực nghiệm so sánh A vs B vs C vs D, cố định EAR vs Personalized EAR, và đánh giá hiệu năng CPU/RAM/FPS; chốt phương án fusion tốt nhất dựa trên số liệu thực nghiệm.
5. **Giai đoạn 5 — Hoàn thiện, Tài liệu & Chuẩn bị Bảo vệ:**
   - Tinh chỉnh UX hiển thị, hoàn thiện `THIRD_PARTY_NOTICES.md`, biểu đồ phân tích hậu kỳ và báo cáo thực nghiệm cho buổi bảo vệ nhóm 13.

---

## 22. Risks and Limitations

| # | Rủi ro / Hạn chế | Mức độ | Nguyên nhân | Biện pháp giảm thiểu |
|---|---|---|---|---|
| 1 | **IR-to-RGB Domain Shift (MRL -> Webcam)** | **Cao** | MRL Eye Dataset là ảnh hồng ngoại đơn sắc, khác phân bố ánh sáng/tương phản so với webcam RGB phổ thông. | Chuẩn hóa ảnh mắt (grayscale + CLAHE + HOG `transform_sqrt`), augmentation ánh sáng/blur, đánh giá sớm trên tập webcam RGB thực tế và chuẩn bị phương án fine-tune/calibration nếu Recall/Precision giảm mạnh. |
| 2 | **Chưa kiểm thử inference thực tế `face_landmarker.task`** | **Trung bình–Cao** | Chưa có tệp `.task` trong workspace; quy ước dấu góc của `facial_transformation_matrixes` và tốc độ CPU thực tế của `mediapipe==1.3.0` chưa được đo. | Thực hiện smoke test & kiểm chứng dấu trục X/Y/Z ngay bước đầu Giai đoạn 2 trước khi viết logic Head Pose. |
| 3 | **Híp mắt / Ngáp / Kính gây cảnh báo nhầm hoặc bỏ sót** | **Cao** | Gọng kính che landmark và phản chiếu lóa trên ROI; ngáp làm co cơ má kéo híp mắt. | Cá nhân hóa EAR riêng từng mắt, dùng score liên tục của SVM (tránh luật `AND` cứng), thực nghiệm định lượng trên kịch bản đeo kính & ngáp. |
| 4 | **Đánh đổi giữa Recall (an toàn) và FA/min** | **Trung bình–Cao** | Hạ ngưỡng để giảm báo động giả dễ làm tăng bỏ sót microsleep. | Đánh giá đồng thời cả `Missed Events` và `FA/min`; ưu tiên bảo toàn Event Recall cho microsleep ở mức `DANGER`. |
| 5 | **Thiếu Git & Version Control hiện tại** | **Trung bình** | `D:\Giam_Sat_Tai_Xe` chưa khởi tạo `.git`; nhóm khó theo dõi lịch sử thay đổi và tái lập thực nghiệm. | Đề xuất Project Lead phê duyệt khởi tạo `.git` + `.gitignore` chuẩn (loại trừ `.venv/`, datasets, models lớn, logs) trước khi bắt đầu code. |
| 6 | **Giới hạn bản chất của thị giác máy tính đơn camera RGB** | **Cố hữu** | Không hoạt động tốt trong bóng tối hoàn toàn (không có đèn IR); hướng đầu không đo trực tiếp eye gaze hay tập trung nhận thức; đeo kính râm tối màu che hoàn toàn mắt. | Khai báo trung thực trong phạm vi và phần hạn chế của báo cáo học phần. |
| 7 | **Rủi ro tuân thủ giấy phép nếu sao chép nhầm** | **Thấp–Trung bình** | 4/8 repo tham khảo không có license (`A3`, `B5`, `B7`, `B8`). | Chỉ `ADAPT` có kiểm soát từ các repo MIT (`A1`, `A2`, `A4`, `B6`) hoặc tự triển khai sạch (`REIMPLEMENT`), lập `THIRD_PARTY_NOTICES.md`. |

---

## 23. Open Questions

1. **Tải `face_landmarker.task`:** Nhóm sẽ lưu tệp model chính thức của Google ở thư mục cục bộ nào (ví dụ `models/face_landmarker.task`, không commit vào Git) và có cần một script tải có kiểm tra SHA-256 checksum không?
2. **Dữ liệu MRL Eye Dataset & Tập RGB bổ sung:** Nhóm đã có sẵn bản tải cục bộ MRL Eye Dataset chưa? Có chấp thuận kế hoạch tự quay tập video kiểm thử ngồi tại chỗ (5–8 người, ẩn danh, không đưa lên repo công khai) để đánh giá IR-to-RGB domain shift và event-level metrics không?
3. **Domain Adaptation cho SVM:** Nếu kết quả thực nghiệm cho thấy HOG + Linear SVM chỉ huấn luyện trên MRL (IR) có suy giảm mạnh trên webcam RGB (ví dụ F1 < 0.80), Project Lead có cho phép bổ sung một tập nhỏ ảnh mắt RGB đã gán nhãn (tách chủ thể hoàn toàn khỏi tập test) vào tập huấn luyện không?
4. **Framework kiểm thử (`unittest` vs `pytest`):** Có sử dụng sẵn `unittest` (stdlib, không cài thêm thư viện) hay phê duyệt cài thêm `pytest` cho mục đích kiểm thử?
5. **Giao diện người dùng (UI):** Giao diện OpenCV HUD (cửa sổ hiển thị trực tiếp + phím tắt `q`/`c`/`r`/`s`) đã đủ cho mục tiêu bảo vệ học phần chưa, hay nhóm muốn có một wrapper GUI tối giản (ví dụ `tkinter` stdlib) để chọn nguồn webcam/video file?
6. **Quy trình Git:** Project Lead có phê duyệt khởi tạo Git repository tại `D:\Giam_Sat_Tai_Xe` ở nhiệm vụ tiếp theo không?

---

## 24. Recommended Decisions for Project Lead

Đề xuất ChatGPT (Project Lead) review và người dùng phê duyệt các quyết định sau trước khi chuyển sang giai đoạn thiết kế chi tiết / triển khai:

1. **D1 — Chuẩn hóa nền tảng MediaPipe Tasks API:** Phê duyệt sử dụng độc quyền `mediapipe.tasks.python.vision.FaceLandmarker` (`RunningMode.VIDEO`, bật `output_facial_transformation_matrixes=True`, thử nghiệm `output_face_blendshapes=True`), loại bỏ hoàn toàn mọi mẫu mã `mp.solutions` cũ.
2. **D2 — Chiến lược tái sử dụng mã nguồn (Clean-room + Selective MIT Adapt):** Không sao chép pipeline từ bất kỳ repo nào; chỉ tái sử dụng/chuyển thể có ghi nguồn các mẫu tiện ích nhỏ từ repo MIT (`SessionLogger` & biểu đồ `analyze_session` từ `A1`, cấu trúc mock test từ `A2`, ý tưởng median calibration + hysteresis từ `A4`, `RotatingFileHandler` + pattern tải model từ `B6`) và tự triển khai mới toàn bộ lõi CV/ML.
3. **D3 — Giữ nguyên stack thư viện hiện có trong `.venv`:** Không cài `pygame`, `playsound`, `dlib`, `pyyaml`, `torch`, `tensorflow`, `ultralytics`, `streamlit`, `fastapi`. Sử dụng `sounddevice` (đã cài) + `winsound` (stdlib) cho cảnh báo âm thanh không chặn luồng; `json` + `dataclasses` (stdlib) cho cấu hình; `psutil` (đã cài) cho đo hiệu năng.
4. **D4 — Giữ mở lựa chọn phương án Hybrid Fusion cho tới khi có kết quả thực nghiệm:** Phê duyệt triển khai kiến trúc hỗ trợ cấu hình chạy ablation cho cả 4 phương án A / B / C / D và các biến thể fusion (trọng số điểm số, confidence-gated, safety-first), **tránh khóa cứng luật `AND`**.
5. **D5 — Áp dụng bắt buộc thời gian thực (Timestamp-based) & Calibration theo Trimmed Median:** Cấm đếm frame cố định; dùng `time.monotonic()` cho webcam và timestamp video cho file ghi sẵn; dùng góc đầu tương đối và EAR chuẩn hóa riêng cho từng mắt.
6. **D6 — Phê duyệt kế hoạch đánh giá 3 tầng & An toàn thực nghiệm:** Đánh giá bắt buộc cả Frame-level (subject-independent trên MRL + RGB webcam), Event-level (`Missed Events`, `FA/min`, `Detection Latency`) và System Performance trên kịch bản ngồi tại chỗ an toàn.

---

## 25. Evidence and References

### 25.1. Bằng chứng kiểm toán cục bộ (`[VERIFIED]` ngày 2026-12-14)

- Workspace & Git: `Get-ChildItem -Force D:\Giam_Sat_Tai_Xe`, `git --version` (`2.52.0.windows.1`), xác nhận chưa có `.git`, chưa có `*.task`, `D:\Giam_Sat_Tai_Xe\requirements.txt` (57 packages).
- Môi trường Python: `D:\Giam_Sat_Tai_Xe\.venv\Scripts\python.exe --version` (`Python 3.12.8`), `pip check` (`No broken requirements found.`), `pip list`.
- Introspection MediaPipe & ML APIs: Xác nhận `hasattr(mp, 'solutions') == False`, `mediapipe.tasks.python.vision.FaceLandmarkerOptions` chứa đầy đủ `output_face_blendshapes` và `output_facial_transformation_matrixes`, `FaceLandmarksConnections` chứa chính xác 16 điểm mỗi mắt và 40 điểm môi, `skimage.feature.hog`, `sklearn.svm.LinearSVC`, `cv2.solvePnP`/`Rodrigues`/`RQDecomp3x3`, `sounddevice==0.5.6`, `psutil==7.2.2`, `winsound`, `tkinter`.
- Metadata giấy phép thư viện: Kiểm tra qua `importlib.metadata` trên `.venv`.

### 25.2. Bằng chứng mã nguồn 8 Repository (Permalink cố định theo Commit SHA)

1. **A1 (`murugavel03/AI-Driver-Drowsiness-Distraction-Monitor`)** — Commit `0863f68d29bc67cc84259d56567799db9bcac574`:
   - [LICENSE](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/LICENSE) | [monitor.py](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/monitor.py) | [utils/face_metrics.py](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/face_metrics.py) | [utils/alert_system.py](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/alert_system.py) | [utils/session_logger.py](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/utils/session_logger.py) | [analyze_session.py](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/analyze_session.py) | [REPORT.md](https://github.com/murugavel03/AI-Driver-Drowsiness-Distraction-Monitor/blob/0863f68d29bc67cc84259d56567799db9bcac574/REPORT.md)
2. **A2 (`imprvhub/somnolence-detection`)** — Commit `a9172a13c993d551bf70c885bd2726cb7e069643`:
   - [LICENSE.md](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/LICENSE.md) | [somnolence_detection.py](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/somnolence_detection.py) | [tests/conftest.py](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/tests/conftest.py) | [tests/test_drowsiness_detector.py](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/tests/test_drowsiness_detector.py) | [tests/test_robustness.py](https://github.com/imprvhub/somnolence-detection/blob/a9172a13c993d551bf70c885bd2726cb7e069643/tests/test_robustness.py)
3. **A3 (`GeekySalami/Rule-Based-Driver-Drowsiness-Detection`)** — Commit `afab8e4d2ee184986da86f3502e8146eaa1b3e30`:
   - [README.md](https://github.com/GeekySalami/Rule-Based-Driver-Drowsiness-Detection/blob/afab8e4d2ee184986da86f3502e8146eaa1b3e30/README.md) | [Finale_wth_mndppe.py](https://github.com/GeekySalami/Rule-Based-Driver-Drowsiness-Detection/blob/afab8e4d2ee184986da86f3502e8146eaa1b3e30/Finale_wth_mndppe.py)
4. **A4 (`esraaH2/DrowSim-FYP`)** — Commit `b16531f7eb9f97964ca0f8d3b56c23aafafb12ce`:
   - [LICENSE](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/LICENSE) | [README.md](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/README.md) | [Client-side/C4F.py](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/Client-side/C4F.py) | [server/server4.py](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/server/server4.py) | [module/BiLSTM4FetCluResult.ipynb](https://github.com/esraaH2/DrowSim-FYP/blob/b16531f7eb9f97964ca0f8d3b56c23aafafb12ce/module/BiLSTM4FetCluResult.ipynb)
5. **B5 (`Practical-CV/Drowsiness-detection-with-OpenCV`)** — Commit `e13910a60233243b0b298e74fc584c2d8dd6934e`:
   - [README.md](https://github.com/Practical-CV/Drowsiness-detection-with-OpenCV/blob/e13910a60233243b0b298e74fc584c2d8dd6934e/README.md) | [detect_drowsiness.py](https://github.com/Practical-CV/Drowsiness-detection-with-OpenCV/blob/e13910a60233243b0b298e74fc584c2d8dd6934e/detect_drowsiness.py) | [detect_drowsiness_mine.py](https://github.com/Practical-CV/Drowsiness-detection-with-OpenCV/blob/e13910a60233243b0b298e74fc584c2d8dd6934e/detect_drowsiness_mine.py)
6. **B6 (`kishore1035/Drowsiness-Detector`)** — Commit `960777e3489fa2a2dc731b6195aeb4ab13917232`:
   - [LICENSE](https://github.com/kishore1035/Drowsiness-Detector/blob/960777e3489fa2a2dc731b6195aeb4ab13917232/LICENSE) | [main.py](https://github.com/kishore1035/Drowsiness-Detector/blob/960777e3489fa2a2dc731b6195aeb4ab13917232/main.py) | [download_model.py](https://github.com/kishore1035/Drowsiness-Detector/blob/960777e3489fa2a2dc731b6195aeb4ab13917232/download_model.py)
7. **B7 (`VEDANKAR/Drowsiness_Detection_final_yr_project`)** — Commit `26f25a1be8e4b87cddd7bf3cd20d4df744924ee8`:
   - [main.py](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project/blob/26f25a1be8e4b87cddd7bf3cd20d4df744924ee8/main.py) | [utils/facial_features.py](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project/blob/26f25a1be8e4b87cddd7bf3cd20d4df744924ee8/utils/facial_features.py) | [utils/object_detection.py](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project/blob/26f25a1be8e4b87cddd7bf3cd20d4df744924ee8/utils/object_detection.py) | [docs/facial_features.md](https://github.com/VEDANKAR/Drowsiness_Detection_final_yr_project/blob/26f25a1be8e4b87cddd7bf3cd20d4df744924ee8/docs/facial_features.md)
8. **B8 (`ANUBprad/No-Nap-Drive`)** — Commit `6931e9808e252d748a9b1cb26673f7452e0ef79a`:
   - [README.md](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/README.md) | [config.yaml](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/config.yaml) | [app/app.py](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/app/app.py) | [app/features.py](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/app/features.py) | [app/state.py](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/app/state.py) | [notebooks/drowsiness_model.ipynb](https://github.com/ANUBprad/No-Nap-Drive/blob/6931e9808e252d748a9b1cb26673f7452e0ef79a/notebooks/drowsiness_model.ipynb)

### 25.3. Tài liệu chính thức & Nguồn học thuật

1. Google AI Edge / MediaPipe Face Landmarker Guide (Tasks API, Blendshapes, Transformation Matrixes, Apache-2.0): https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
2. Media Research Lab (VSB-TUO) — MRL Eye Dataset (Radovan Fusek, 2018): http://mrl.cs.vsb.cz/eyedataset
3. Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks*. 21st Computer Vision Winter Workshop (CVWW).
4. Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. IEEE CVPR.
5. Abtahi, S., Omidyeganeh, M., Shirmohammadi, S., & Hariri, B. (2014). *YawDD: A Yawning Detection Dataset*. ACM MMSys.
6. scikit-image `hog` documentation & scikit-learn `LinearSVC` / `CalibratedClassifierCV` / `StratifiedGroupKFold` documentation.
