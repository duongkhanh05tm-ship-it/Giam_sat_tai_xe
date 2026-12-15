# DMS-HANDOVER-QA-01 · Bàn giao kiểm thử Nhóm 13

Ngày 15/12/2026 · Báo cáo kết thúc học phần Học máy · `DMS_HANDOVER_QA_01_READY_FOR_REVIEW`

**Kết luận · WARNING**. Đã sửa hai nhóm lỗi P0 và tám nhóm P1, chưa còn blocker tái hiện được. Hồi quy đạt 152/152, bộ kiểm tra đóng băng khớp 13/13 và hai đường chạy khớp 88.861/88.861 khung hình. Mục tiêu 30 FPS đạt ở 12/16 cấu hình. Cần theo dõi thêm thời gian khởi động trên Windows và số handle sau phiên. Chưa nghiệm thu camera, loa hoặc môi trường lái xe thực. Không dùng kết quả để tuyên bố phát hiện giấc ngủ hay đánh giá chú ý nhận thức.

## 1. Baseline và bảo vệ dữ liệu

- `MEASURED` · Git lúc tiếp quản sạch trên `dms-ui-01`, HEAD `cb494aced397117887a98d0d95cecbe23c7dc473`, cha `96a5f98eec73bf4c99d9cedf2f5ca7d135bff71c`. Tạo nhánh cục bộ `dms-handover-qa-01`. Không merge hoặc push.
- Dùng đúng `D:\Giam_Sat_Tai_Xe\.venv\Scripts\python.exe` 3.12.8. Khớp 63/63 pin. OpenCV 5.1.0.95, MediaPipe 1.3.0, NumPy 2.5.5, scikit-learn 1.10.0, scikit-image 0.26.0, sounddevice 0.5.6, PySide6 6.12.1. Giữ nguyên môi trường. Sau benchmark, chạy discovery toàn bộ 152/152 trong 70,550 s, không bỏ qua test (128 cũ + 24 mới). Nhật ký cục bộ `logs/qa01_final_suite.err` kết thúc bằng `OK`. `python -m pip check` trả về `No broken requirements found`. Kiểm tra độc lập 13/13 SHA-256 theo giá trị lấy trực tiếp từ commit `cb494ac`. Git theo dõi đúng hai launcher.
- **Regression đầu vào** · 128/128 trong 53,843 s, thay đúng hai đường dẫn fixture trong bộ nhớ trước discovery. Sandbox ban đầu từ chối ghi trong thư mục tạm (30 lỗi). Chạy lại ngoài sandbox với TMP/TEMP trong logs. Không coi đây là bản phát lại nguyên xi kết quả cũ. Hai test cũ và hai script benchmark tham chiếu Eyeblink8 số 8 hoặc P1043089 (Locked) dù benchmark UI ghi Dev. Đã đổi sang số 1 và P1042787. Không lấy kết quả cũ làm bằng chứng QA.
- **Đóng băng** · Đọc byte thực và so SHA-256 với 13 giá trị có sẵn tại [test UI](../../tests/test_dms_ui_01.py). Ba JSON baseline, eye, head, hai tệp mô hình SVM, Face Landmarker và bảy module eye_roi, eye_preprocessing, calibration, eye_fusion, temporal_detector, svm_eye_classifier, head_pose. SVM `db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5`, Face Landmarker `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. Không sửa manifest, huấn luyện hay tinh chỉnh.
- Manifest lịch sử trong [kết quả Locked](../../artifacts/evaluation/locked_rgb_evaluation.json) lưu kiểm định trước và sau đạt yêu cầu tại thời điểm DMS-EVAL-01. Danh sách cũ gồm 11 mục, 10 mục vẫn khớp trên đĩa. `pipeline.py` đã thay đổi từ khi tách MonitoringEngine trước bàn giao (SHA đầu vào `58ebc78e…` thay cho `f9ef0d3a…`). Đây là adapter CLI ngoài danh sách 13 mục hiện tại. Trong QA chỉ thay đổi việc đóng tài nguyên ở đó. Không cập nhật lại bằng chứng gốc. Trường pending trong manifest mắt phản ánh thời điểm trước đánh giá.
- MRL · 5/5 fingerprint CSV khớp [model_freeze](../../artifacts/ml/model_freeze.json). Đủ 84.898 đường dẫn, 71 loại, train/val/test 59.506/12.654/12.667 ảnh, 24/8/5 người riêng biệt. Không decode lại ảnh test. AFLW2000-3D đủ 2.000 JPG, chia theo ảnh 1.181/788 trong ±99°, loại 31. SHA-256 ZIP cục bộ `97b7b410…` không có trong hai provenance RGB, xác thực độc lập file này `NOT_VERIFIED`.
- RGB · Đủ video và đường dẫn annotation của 53/53 mục registry. Không giao chủ thể giữa Dev/Test trong từng registry. Đối chiếu 5/5 SHA-256 ZIP với `provenance.json` và `supplementary_provenance.json` cục bộ (Blinking Matters GPL-3.0, Kaggle NITYMED CC BY-ND, FL3D CC BY-SA, Simuletic CC BY-NC-SA). Đây là dấu vân tay lưu lúc tải. Không tải thêm hay phân phối video.

## 2. Ma trận video và bằng chứng

| Nguồn trong data/external_rgb | Hiện có | Phạm vi QA | Khung giải mã tham chiếu |
|---|---:|---|---:|
| Eyeblink8 | 8 | 4 Dev của EB8_S1, EB8_S2. 4 Locked loại | 41.587 |
| Talking Face | 1 | 1 Dev TF_S1 | 5.000 |
| NITYMED + FL3D | 44 | 25 Dev, 11 người. 19 Held-out, 8 người loại | 41.420 |
| NITYMED ngoài registry | 82 | 79 Yawning và 3 trong thư mục Microsleep. Không có split tin cậy, loại để bảo vệ Held-out | — |
| Simuletic DMS | 6 | 6 MP4 minh họa có lớp vẽ sẵn, chỉ kiểm tra runtime. Dữ liệu ảnh riêng có 168 mẫu trong 6 chuỗi | 854 |
| Tổng | 141 | 30 Dev thật + 6 minh họa. Loại 23 Locked và 82 chưa phân tập | 88.861 |

**Đối chiếu tích hợp** · `MEASURED`. [Harness](../../src/evaluation/run_handover_parity.py) chạy `main.main(argv)` qua CLI headless và `run_baseline_monitor`, sau đó chạy QThread `MonitoringWorker.start()` mở lại cùng tệp. Quan sát kết quả trả về ở vòng CLI và packet Desktop ngay trước khi ghi vào LatestFrameSlot. Không ghi ảnh hoặc dùng cache suy luận. Kiểm số lần gọi MediaPipe cho từng đường bằng số frame, nạp bundle đúng một lần mỗi phiên, thứ tự frame, PTS tăng, số packet, kết thúc EOF. Không tiêu thụ slot hiển thị trong phép thử này. Số frame vẽ đo ở phép thử khác.

Cùng Hybrid + compare, C1, P2 opt-in, tắt audio và log. So sánh chính xác từng trường của snapshot mắt, đầu, trọng tài, profile và tiến độ hiệu chuẩn. Bao gồm timestamp, tracking, EAR, SVM trái/phải/tổng hợp và margin, quyết định Hybrid (`eye_state`), alert level, blink, episode, thời lượng quan sát, evidence, orientation, head calibration/distraction và nguồn alert. Loại duy nhất thời gian đo `svm_infer_ms` trong snapshot. Không đặt dung sai. [Kết quả từng tệp](../../artifacts/evaluation/handover_dev.json).

**Kết quả lượt cuối trên mã đã sửa** · Hoàn tất 36/36 tệp trong 3.521,03 s. Cả 88.007 khung Dev và 854 khung minh họa đều khớp chính xác. Không thiếu khung suy luận. Phiên `nit_s08_2787` chạy theo tốc độ nguồn, tạm dừng ít nhất 750 ms khi bằng chứng nhắm mắt đạt 0,5 s. Số packet không tăng trong khoảng kiểm tra. Sau tiếp tục, 3.288 khung khớp CLI chạy nhanh đến PTS 131,48 s, kể cả bằng chứng nhắm mắt. Các tệp khác chạy nhanh. Kết quả này đo sự nhất quán tích hợp, không cho biết độ chính xác nhận diện.

**Đối soát số khung** · Lượt đầu dùng số frame trong header làm điều kiện, đã lưu 8/36 tệp hoàn tất (56.552 frame, 0 sai khác, 2.246,97 s, gồm 5 tệp ban ngày và nit_s01_2751, nit_s02_2756, nit_s03_2757). Đã dừng lượt cũ theo điều chỉnh phạm vi khi tệp thứ 9 đang chạy. **PARTIAL**, không chấm PASS và không cộng vào lượt cuối. Bản thô cục bộ trong `logs/qa01_baseline_parity.json`. `ffprobe -count_frames` quét độc lập toàn bộ 36 tệp. Eyeblink8 1–4 lần lượt có 15.833/11.231/9.265/5.454 trong header, thực tế 15.784/11.182/9.216/5.405. Mỗi tệp chênh 49, trùng cache Dev lịch sử. Harness cuối quét thêm bằng `grab()` khi metadata lệch, vẫn yêu cầu khớp số khung giải mã và mọi packet. 32 tệp còn lại khớp header.

### Bằng chứng khoa học

[Locked RGB đã lưu](../../artifacts/evaluation/locked_rgb_summary.csv) · Hybrid H3a + C1 trên Eyeblink8 có Macro F1 phạt UNKNOWN 0,8448 và Blink F1 0,9231. NITYMED Held-out có Macro F1 phạt UNKNOWN 0,9431, phát hiện 64/70 sự kiện kéo dài và 5 báo động trên OPEN đã xác nhận. Số frame GT-known sau hiệu chuẩn lần lượt 28.420 và 16.171. MRL IR lưu Accuracy 0,85032 và Macro F1 0,850032. Method A trên ảnh ±35° lưu MAE 3,078° Dev và 3,256° Test. Không suy rộng sang video head distraction. Không chạy lại Locked.

Đối chiếu Dev bằng nhãn gốc theo chỉ số frame 0-based, chỉ giữ OPEN/CLOSED có nhãn và `calibration_info is None` (loại cả khung kết thúc hiệu chuẩn). Báo cáo ma trận đếm theo modality, giữ UNKNOWN. Timestamp nguồn OpenCV có thể khác file thời gian .txt của quy trình khoa học. Không tính lại F1 sự kiện từ số lần cảnh báo.

| Nguồn Dev | Nhãn gốc | Dự đoán OPEN | CLOSED | UNKNOWN | Tổng |
|---|---|---:|---:|---:|---:|
| Eyeblink8 | OPEN | 38.444 | 228 | 225 | 38.897 |
| Eyeblink8 | CLOSED | 24 | 1.000 | 9 | 1.033 |
| Talking Face | OPEN | 4.396 | 57 | 0 | 4.453 |
| Talking Face | CLOSED | 0 | 153 | 0 | 153 |
| NITYMED + FL3D | OPEN | 22.600 | 1.097 | 603 | 24.300 |
| NITYMED + FL3D | CLOSED | 138 | 4.241 | 102 | 4.481 |

Tổng 73.317 khung Dev thỏa điều kiện. Có 939 dự đoán UNKNOWN trong tập này. NITYMED có 1.097 khung OPEN được dự đoán CLOSED. Cần phân biệt lỗi theo khung với báo động theo sự kiện. Không thay ngưỡng từ các kết quả này. Các số đếm runtime dưới đây bao gồm toàn bộ 30 video Dev, kể cả các khung chưa có nhãn.

### Tình huống

| Trường hợp | Bằng chứng và giới hạn |
|---|---|
| Mở mắt, nhắm mắt, chớp nhanh/chậm | 283 blink theo TAG, 265 hoàn chỉnh và 18 không hoàn chỉnh. 10 khoảng ≤150 ms và 27 khoảng 400–600 ms theo timestamp annotation. Đây là kiểm kê GT. Độ nhạy riêng cho mắt nhỏ/híp `NOT_COVERED`. |
| Kéo dài và phục hồi | FL3D có 64 sự kiện nhắm kéo dài và 56 lần ngáp được gán nhãn. Runtime Dev ghi nhận 810 blink, 93 episode mắt, 1.507/678/13 khung L1/L2/L3 và 108 lần chuyển từ cảnh báo sang L0 kèm OPEN. Một episode có thể chứa nhiều lần chuyển. |
| Ánh sáng yếu, kính, phản xạ, ngáp | Xem định tính 21 khung từ 7 clip Dev. Ví dụ S05 2767 khung 100/1590/2591 có kính, ngáp và cúi đầu. S08 2787 khung 100/1375/3102 có quay đầu, nhắm mắt và ngáp. S13 3076 có phản sáng trên kính. Không lưu ảnh khuôn mặt. FL3D coi ngáp là ngữ cảnh UNKNOWN. Nhãn mắt mở/nhắm trong lúc ngáp và độ phản xạ `NOT_VERIFIED`. |
| Hướng đầu | 2.397 khung trái, 583 phải, 1.442 cúi, 479 ngẩng, 49 nghiêng. Có 12 episode hướng đầu và 62 khung chọn nguồn HEAD. Đây là đầu ra runtime. GT sự kiện mất tập trung, gaze và chú ý nhận thức `NOT_COVERED`. |
| Mất/kết nối lại tracking, đồng thời | 446 khung TRACKING_LOST, 44 lần lấy lại tracking. 130 khung có đồng thời cảnh báo mắt và lệch đầu. Ưu tiên L3 > L2 > L1 > Head được kiểm bằng test xác định. |
| Hiệu chuẩn | C1 thành công 29/30, ngoại lệ `nit_s09_2793`. Hiệu chuẩn đầu OK 28/30, UNRELIABLE ở `nit_s01_2751` và `nit_s11_3066`. CLI và Desktop đồng nhất ở các trường hợp này. |

## 3. Kiến trúc, chức năng, lỗi và hồi quy

`main.py → pipeline` và `MainWindow → Live/Video → MonitoringWorker` dùng chung MonitoringEngine. Chỉ engine điều phối FaceLandmarker Tasks VIDEO, ROI R0, HOG, SVM, C1, H3a, thời gian, Method A/P2 và AlertArbitrator. Không nhân bản thuật toán trong UI. Cấu hình phiên là bản sao. Qt chỉ nhận QImage sở hữu dữ liệu qua `.copy()`. Slot khóa giữ tối đa một packet, chỉ báo khi chuyển từ rỗng. QThread làm I/O, inference và logging. QWidget và Matplotlib ở luồng GUI. Timer preview một lần gắn với Settings. Dừng hợp tác, không terminate. Giới hạn một phiên áp dụng trong một cửa sổ, không khóa toàn máy. Các tiến trình đo tải là độc lập.

| Màn hình | Kiểm tra | Kết quả và giới hạn |
|---|---|---|
| Live | Chọn camera 2 giả lập, Start/Stop, video Dev thay camera, Basic/Technical, overlay, R05, hiệu chuẩn lại, mất dấu, ảnh đen, lỗi mở/đọc, thu hồi capture, F11/Esc | `MEASURED_OFFSCREEN_QT`. Webcam vật lý `NOT_VERIFIED`. |
| Video | Nút Start thật, Unicode và khoảng trắng, AVI lỗi, FPS/độ dài NaN, đổi tệp, Pause/Resume, Stop, chuyển trang và đóng đang chạy, tốc độ thực và nhanh, EOF | `MEASURED_OFFSCREEN_QT`. Fallback 30 FPS khi metadata FPS vô hiệu. Video nhanh không phát audio. OpenCV không luôn phân biệt được file hỏng giữa chừng với EOF sau nhiều frame hợp lệ. |
| History | Đọc CSV thiếu cột, rỗng/lỗi, Unicode, metadata hỏng, phiên ghi, nhiều phiên, xuất TXT qua dialog giả, tải nền và hủy | 100 tệp mới nhất, đọc tuần tự, giới hạn 600 điểm mỗi phiên. Phiên mở chỉ hiện phần đã flush. CSV không có nhãn hợp lệ vẫn có thể có dòng với giá trị mặc định. |
| Statistics | Không có dữ liệu, một/nhiều phiên, NaN, 1.199 dòng L2 của một episode, nhãn giây/độ, trục đếm, khoảng trống dữ liệu | Dùng một FigureCanvas, clear figure trước vẽ. Biểu đồ cột là mẫu log của mọi phiên, đường là phiên được chọn. Tỷ lệ tracking theo dòng log lấy mẫu, không phải phần trăm thời gian. Không đưa Accuracy/F1 vào phiên chưa gán nhãn. |
| Settings | Roundtrip JSON, sai kiểu và miền, R05 mặc định tắt, trần biên độ 0,45, reset, nghe thử và xung đột phiên | Giao diện chỉ đọc cấu hình khoa học. `ui_preferences.json` riêng. Không tự ghi tùy chọn cá nhân khi QA. |

**Audio** · `MEASURED` bằng mock/instrumentation. Hướng đầu → L1 → L2 → L3 → hướng đầu, hồi phục từng nguồn, clear giữa lúc play, tắt/bật, stop, đóng cửa sổ, preview thay mẫu, thiết bị không có sẵn, sounddevice, winsound và visual_only. Một worker cho mỗi bộ phát đang hoạt động, lệnh mới nhất và generation token. Winsound chỉ ngắt tại biên lát ≤150 ms. Kiểm soát biên độ waveform áp dụng sounddevice, Beep dùng âm lượng hệ thống. Loa, driver thực sự treo và độ trễ nghe được `NOT_VERIFIED`.

### Nhật ký lỗi

Các bước tái hiện và kỳ vọng nằm trong [test tiếp quản](../../tests/test_handover_qa.py). Cột cuối ghi cách sửa và hành vi cần giữ. Đã xử lý các lỗi trong bảng. Các thay đổi P2 và giao diện đã có trước khi thu hẹp phạm vi. Không triển khai thêm tối ưu hay thay đổi bố cục ở bước chốt.

Nhật ký RED cục bộ của 13 test đầu ghi 11 thất bại và 2 lỗi, gồm cả lỗi khi dọn tài nguyên. Hai lượt trung gian còn timeout ở Start và tệp hỏng, sau đó 17/17 đạt. Nhóm UI và trùng tên CSV chuyển từ 4 lỗi sang 4/4 đạt. Hồi quy trung gian đạt 149/149. Hai test bổ sung tái hiện lỗi đóng logger CLI và cooldown, sau sửa nhóm liên quan đạt 35/35. Hồi quy cuối đạt 152/152. Các kiểm tra bổ sung về timestamp metadata, phát theo PTS, bật lại audio và bố cục không có log RED riêng cho từng hành vi.

| Mức | Tái hiện và nguyên nhân | Sửa và kiểm tra |
|---|---|---|
| P0 | Hai logger cùng mili giây mở cùng tên bằng w, mất CSV trước | Tạo độc quyền, chọn hậu tố khi trùng, giữ nguyên byte cũ và thời điểm tạo metadata. |
| P0 | Chuyển Live → Video khi wait hết hạn vẫn mở nguồn thứ hai, đóng khi QThread còn chạy | Kiểm tra kết quả wait, chặn Start và từ chối close khi chưa giải phóng. Test giả lập timeout, không hủy cưỡng bức. |
| P1 | Nhấn Start video truyền clicked(False) vào max_frames, EOF 0 khung. Stop nhận nhầm wait_ms | Nối nút không truyền bool. Test Unicode 25/25 frame và 0,96 s PTS cuối sau pause. |
| P1 | Restart trước khi xử lý tín hiệu cũ làm mất tham chiếu worker mới | So sender, thu hồi QObject bằng finished/deleteLater, kiểm tra phiên mới không bị xóa. |
| P1 | CSV flush lỗi chặn release ở CLI, worker che lỗi cleanup | ExitStack CLI, Desktop tiếp tục dọn từng tài nguyên và trả ERROR. Test lỗi giả lập và kiểm tra handle. |
| P1 | Camera mất kết nối hoặc không giải mã được frame nào bị coi như EOF, NaN frame count gây lỗi | Báo lỗi nguồn, phân tách frame_count khỏi FPS, kiểm timestamp và release. |
| P1 | Preview tạo luồng mỗi lần nhấn và có thể giành thiết bị, chime đầu dừng ngay sau dispatch | Một preview có timer, thay mẫu hoặc dừng khi bắt đầu phiên, chặn khi đang chạy, đóng khi thoát. |
| P1 | Eye hồi phục nhưng head còn hoạt động, hoặc episode mới sau clear, bị cooldown cũ chặn. Khởi động audio tắt không có worker khi bật lại | Vô hiệu lệnh cũ, đổi nguồn ngay, reset cooldown khi clear và khởi tạo backend khi cần. Test chuyển nguồn, thêm test bật lại. |
| P1 | JSON ghi R05 bằng chuỗi "false" thành truthy | Xác thực kiểu trước khi áp dụng. Dữ liệu không hợp lệ trả về mặc định an toàn có cảnh báo. |
| P1 | Video phát chậm vì cộng trọn khoảng PTS sau mỗi lượt inference | Lập lịch theo mốc PTS, đặt lại mốc khi resume. Kiểm thực nghiệm bằng phiên paced và parity. |
| P2 | Đổi video vẫn mang kết quả phiên cũ, ROI Live giữ ảnh sau dừng, thanh điều khiển bị ép ở cửa sổ hẹp | Xóa số liệu khi đổi tệp và xóa ROI sau phiên. Chia hàng khi thiếu chỗ. Kiểm bằng test và ảnh thực. |
| P2 | CSV 1.199 dòng sinh 1.199 điểm, giữ toàn bộ rows, NaN/Inf và sidecar dạng list gây lỗi, không hủy giữa file | Bộ đếm streaming, lấy mẫu giới hạn kèm điểm cuối, kiểm số hữu hạn, dùng CSV khi metadata lỗi, kiểm interruption từng dòng. |
| P2 | Biểu đồ trống có số âm và đường nối vượt vùng thiếu dữ liệu. Chữ L3 3,76:1 | Trục đếm nguyên từ 0, giữ khoảng trống, nền cảnh báo đục, tăng tương phản và bọc dòng. |
| P3 | Tài liệu menu, số test, mặc định Hybrid và mô tả video Dev cũ sai | Đồng bộ README, PROGRESS và thay fixture Locked. Giữ nguyên biểu đồ và artifact lịch sử. |

## 4. Hiệu năng và ổn định

### Chạy bền và tài nguyên

`MEASURED_OFFSCREEN_QT` · [Mẫu 15 giây và kết quả từng phiên](../../artifacts/evaluation/handover_soak.json). Mốc 30 phút theo phạm vi đã điều chỉnh có dữ liệu đến 1.826,42 s. Tiến trình khởi chạy với mục tiêu 60 phút đã được dừng từ ngoài sau khi ghi nhận EOF thứ 16. **Không hoàn thành 60 phút**, không tính lần dừng tiến trình này là bằng chứng tự đóng ứng dụng. Soak bắt đầu trước những sửa đổi cuối về CLI, âm thanh, logging và giao diện. Kết quả phản ánh phiên bản đang chạy lúc đó. Có tải parity song song nên không dùng lượt này để chứng nhận FPS. Benchmark và hồi quy cuối dùng mã đã sửa.

- 20 lần Start/Stop bằng yêu cầu dừng worker, mỗi lần chuyển qua 5 màn hình, tạo lại cửa sổ sau lần 10 và 20. 538 frame. Tiếp theo là 16 phiên Dev P1042787 đến EOF (8 Live thay camera bằng video và 8 Video paced). Mỗi phiên tạo engine mới, đủ 3.288 frame. Tổng 53.146 frame, bộ đếm bỏ hiển thị bằng 0, không ghi nhận crash, deadlock hay exception trong các phiên đã lưu.
- 122 mẫu. Sau 3 mẫu đầu, RSS đang chạy trung vị 358,14 MiB, đỉnh lấy mẫu 395,49 MiB. CPU tiến trình trung vị 161,1% (100% tương đương một CPU logic), OS thread trung vị 104 trong khi giải mã. RSS sau dừng 20 vòng đầu 282,20–297,14 MiB. Trung vị RSS sau phiên của các nhóm 21–24, 25–30, 31–36 lần lượt 269,66 / 274,85 / 269,57 MiB. Cả ba nhóm có trung vị 32 luồng. Chưa thấy xu hướng tăng bền vững của RSS hoặc luồng.
- Sau mỗi phiên không còn MonitoringWorker con. Có tối đa một loader lịch sử ngay sau khi hoàn tất. Trung vị handle sau phiên tăng 768 → 771,5 → 779. Chưa đủ căn cứ quy kết rò rỉ hoặc khẳng định sạch mọi handle. Chuyển theo dõi dài hạn sang lần đánh giá sau.

### Bộ đọc lịch sử

`MEASURED` · Cùng 50.000 dòng CSV giả lập 6 cột, `tracemalloc` đỉnh 21.264.792 → 172.493 byte, 603 → 392 điểm hiển thị, 1,062 → 1,636 s. Hai lần đo có tải nền, mỗi bản một lượt. Giảm bộ nhớ Python với chi phí đọc tăng ở mẫu này. Không suy rộng sang RSS hoặc tốc độ inference. Baseline kỹ thuật 1366×768 trước sửa (180 frame, có tải đồng thời) 41,20 FPS 480p và 30,80 FPS 720p. Không kết luận tăng tốc từ hai điều kiện tải khác nhau. Không thêm cache hoặc thread cho tối ưu.

### Benchmark độc lập

Đo tuần tự sau khi kết thúc soak và parity, trước hồi quy cuối. Không chạy đồng thời tác vụ QA khác. Không có số đo riêng cho toàn bộ tải nền của hệ điều hành. Mỗi cấu hình chạy một lần, 180 khung đầu Eyeblink8 số 1 hoặc P1042787, Hybrid, R05 bật, overlay bật, tắt log và âm thanh, không giới hạn tốc độ phát. Cửa sổ tính theo pixel logic.

- [Qt offscreen](../../artifacts/evaluation/handover_offscreen.json) · `MEASURED_OFFSCREEN_QT`, hệ số 1,00. Đạt 30 FPS ở 7/8 cấu hình. Vẽ đủ 1.440 khung, trong đó 1.082 khung có độ trễ vượt 33,33 ms.
- [Qt Windows](../../artifacts/evaluation/handover_windows.json) · `MEASURED_NATIVE_QT`, hệ số 1,25. Đạt 30 FPS ở 5/8 cấu hình. Suy luận đủ 1.440 khung, vẽ 1.424, trong đó 1.153 khung vượt 33,33 ms. Slot sâu tối đa 1 ở cả hai backend. 16 khung bị thay trước khi vẽ trên Windows.
- **Chưa đạt toàn bộ mục tiêu**. Bốn cấu hình dưới 30 FPS đều dùng 720p. Mức thấp nhất là 27,43 FPS ở Windows 1920×1080 Kỹ thuật. Hai lần chờ packet đầu trên Windows kéo dài 10.255,8 ms (480p Cơ bản 1366×768) và 7.350,8 ms (720p Kỹ thuật 1366×768). Sáu lần còn lại mất 89,1–96,3 ms. Chưa xác định nguyên nhân. Không tính khởi động vào FPS và không suy ra chênh lệch do backend riêng lẻ khi hệ số DPI khác nhau.

FPS tính từ packet hiển thị đầu tiên đến khi worker kết thúc, trừ khung đầu. E2E đo từ trước khi đọc khung đến khi gọi vẽ lại canvas đồng bộ xong, chỉ tính khung đã hiển thị. Chưa đo độ trễ vật lý của màn hình. Lag là phần vượt chu kỳ timer 16 ms. RSS ổn định là trung vị nửa sau, đỉnh RSS và số luồng lấy mẫu khi vẽ. CPU tính theo tiến trình, với 100% cho mỗi CPU logic. Các độ trễ trong bảng tính bằng ms. JSON lưu thêm phân vị render, lag và độ trễ suy luận.

| Qt | Nguồn · cửa sổ · chế độ | FPS suy luận / vẽ | E2E p50 / p95 / p99 | Vẽ p50 | Lag p95 | Bỏ vẽ | RSS ổn định / đỉnh (MiB) | Luồng đỉnh | CPU % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| offscreen | 480p · 1366×768 · Cơ bản | 33,78 / 33,78 | 33,40 / 45,19 / 50,27 | 4,88 | 11,26 | 0 | 326,18 / 326,19 | 101 | 125,90 |
| offscreen | 480p · 1366×768 · Kỹ thuật | 34,15 / 34,15 | 33,94 / 42,48 / 46,65 | 5,89 | 9,96 | 0 | 346,31 / 348,34 | 101 | 139,90 |
| offscreen | 480p · 1920×1080 · Cơ bản | 36,22 / 36,22 | 32,68 / 39,95 / 44,22 | 6,21 | 10,79 | 0 | 362,20 / 362,21 | 101 | 135,00 |
| offscreen | 480p · 1920×1080 · Kỹ thuật | 33,31 / 33,31 | 35,92 / 45,02 / 64,87 | 7,54 | 13,23 | 0 | 379,30 / 379,43 | 102 | 141,00 |
| offscreen | 720p · 1366×768 · Cơ bản | 31,49 / 31,49 | 34,53 / 43,50 / 47,94 | 4,52 | 9,15 | 0 | 423,75 / 425,23 | 110 | 197,50 |
| offscreen | 720p · 1366×768 · Kỹ thuật | 30,33 / 30,33 | 38,16 / 43,97 / 48,61 | 5,73 | 10,25 | 0 | 435,68 / 435,78 | 110 | 179,10 |
| offscreen | 720p · 1920×1080 · Cơ bản | 32,97 / 32,97 | 34,79 / 37,94 / 39,32 | 4,85 | 9,67 | 0 | 452,30 / 452,32 | 110 | 179,60 |
| offscreen | 720p · 1920×1080 · Kỹ thuật | **29,12 / 29,12** | 40,36 / 44,58 / 46,82 | 6,39 | 11,29 | 0 | 467,68 / 467,93 | 110 | 169,70 |
| windows | 480p · 1366×768 · Cơ bản | 33,05 / 32,13 | 31,61 / 49,65 / 63,93 | 5,73 | 12,50 | 5 | 383,41 / 383,43 | 102 | 132,40 |
| windows | 480p · 1366×768 · Kỹ thuật | 33,17 / 33,17 | 34,99 / 41,07 / 51,06 | 7,26 | 11,88 | 0 | 413,97 / 414,17 | 103 | 132,40 |
| windows | 480p · 1920×1080 · Cơ bản | 34,89 / 34,89 | 32,81 / 39,45 / 44,27 | 6,30 | 10,73 | 0 | 428,38 / 428,40 | 103 | 130,80 |
| windows | 480p · 1920×1080 · Kỹ thuật | 31,96 / 30,88 | 38,89 / 46,01 / 50,17 | 8,64 | 13,64 | 6 | 443,63 / 443,68 | 105 | 136,20 |
| windows | 720p · 1366×768 · Cơ bản | 30,86 / 30,00 | 35,69 / 43,03 / 49,31 | 5,25 | 10,26 | 5 | 490,50 / 491,66 | 112 | 170,90 |
| windows | 720p · 1366×768 · Kỹ thuật | **28,60 / 28,60** | 39,70 / 46,51 / 50,98 | 7,10 | 11,98 | 0 | 505,10 / 505,11 | 111 | 177,80 |
| windows | 720p · 1920×1080 · Cơ bản | **29,69 / 29,69** | 37,29 / 48,23 / 52,98 | 6,05 | 10,62 | 0 | 520,52 / 520,59 | 110 | 179,30 |
| windows | 720p · 1920×1080 · Kỹ thuật | **27,43 / 27,43** | 42,06 / 48,37 / 50,84 | 7,99 | 12,59 | 0 | 537,25 / 537,30 | 109 | 185,40 |

## 5. Rà soát giao diện và hướng DMS-UI-02

Ảnh chụp thật bằng `MainWindow.grab()` trên Qt offscreen 1366×768. [Live](../../artifacts/ui_screenshots/handover/live.png) · [Video](../../artifacts/ui_screenshots/handover/video.png) · [History](../../artifacts/ui_screenshots/handover/history.png) · [Statistics](../../artifacts/ui_screenshots/handover/stats.png) · [Settings](../../artifacts/ui_screenshots/handover/settings.png). Live ở trạng thái chờ, Video đã chọn tệp. History và Statistics dùng CSV thật từ 420 frame đầu của Dev P1042787. Không có ảnh cá nhân, không dùng mockup.

- Camera và cảnh báo ở vùng chính, trạng thái cơ bản bên phải. Số thời gian monospace và chữ Việt đọc được. ROI 76×76 có nhãn giải phẫu và margin trong Kỹ thuật. Mục kỹ thuật phải cuộn, nhiều chuỗi chuyên môn 11 px. Dòng tên phiên và tiêu đề biểu đồ khá dài. Sidebar và khoảng cách nhất quán. Nút được chọn, nút tắt và viền focus cần tiếp tục kiểm bằng bàn phím trên Windows.
- Đã thử Tab, F11/Esc, maximize, các cửa sổ 1024×640 và 1366×768 với `QT_SCALE_FACTOR` 1/1,25/1,5. Trước sửa Live yêu cầu tối thiểu 1.149 px ngang trong vùng 819 px, sau sửa 705 px tại cửa sổ nhỏ. Video với tên dài từ 1.385 xuống 677 px. DPI Qt mô phỏng, không chứng nhận DPI vật lý hoặc đa màn hình. 1920×1080 trong benchmark.
- Tương phản theo độ chói sRGB. Chữ/nền cảnh báo L1 8,31:1, L2 6,37:1, L3 6,47:1, badge từ 6,38:1, chữ phụ trên nền nâng 5,71:1. Phân biệt bằng chữ, cấp và ký hiệu. Chỉ có dark theme. Trạng thái rỗng và lỗi nguồn có hướng dẫn, đang tải có badge. Không khẳng định đạt mọi tiêu chí accessibility.
- **Đề xuất cho DMS-UI-02** · Giữ một khung camera lớn, một thao tác chính, một dải cảnh báo có hành động rõ, nhóm điều khiển chung cho Live và Video. Đặt hướng đầu cạnh trạng thái theo dõi và ghi rõ tùy chọn cảnh báo thử nghiệm. Đưa margin, nguyên nhân fusion, ROI và timing vào vùng kỹ thuật có thể mở rộng. Tăng cỡ nhãn nhỏ, thêm dấu chọn cho checkbox, rút gọn nhãn kỹ thuật ở chế độ cơ bản. Căn chỉnh các trục thời gian, dùng kiểu nét khác nhau cho yaw/pitch, tách mẫu log và episode. Kiểm focus, lối thoát fullscreen, đọc màn hình và DPI thật. Chưa triển khai redesign.

## 6. Bàn giao

- **Owner UAT** tại bàn an toàn. Xác nhận camera thật, độ trễ live, ánh sáng và kính, loa và mức âm lượng từng cấp, thiết bị mặc định/fallback, Windows DPI, chuyển màn hình, F11/Esc và đóng khi driver bận. Không cần quay hoặc gán nhãn video cá nhân.
- **Claude** · Không có P0/P1 tái diễn sau giới hạn sửa để chuyển riêng. Nếu handle tiếp tục tăng khi mọi loader đã dừng, có thể kiểm tra độc lập vòng đời QThread và handle Windows theo loại.
- Chỉ import trực tiếp QtCore, QtGui, QtWidgets trong src. Kích thước theo RECORD cài đặt, Essentials 212,1 MiB, Addons 101,0 MiB, WebEngine 333,4 MiB, Pdf 5,7 MiB. Có thể khảo sát Essentials trong môi trường riêng sau phê duyệt, kiểm Matplotlib QtAgg, plugin Windows và đóng gói trước quyết định. Không gỡ gói.
- Kiểm tra tái lập theo [README](../../README.md). Giữ hai launcher `setup.bat` và `run.bat`. Setup yêu cầu xác nhận trước cài đặt, không chạy cài đặt trong QA. Đã chạy run.bat với Qt Windows tự đóng sau 1 s. Không merge master, không push GitHub, chờ Project Lead và Owner.

### Tệp thay đổi so với cb494ac

- Tài liệu · `PROGRESS.md`, `README.md`, `docs/evaluation/HANDOVER_QA_01.md`
- Runtime · `src/alert_system.py`, `src/pipeline.py`, `src/session_logger.py`, `src/video_source.py`
- Desktop · `src/ui/main_window.py`, `src/ui/preferences.py`, `src/ui/theme.py`, `src/ui/views_analytics.py`, `src/ui/views_monitoring.py`, `src/ui/views_settings.py`, `src/ui/widgets.py`, `src/ui/worker.py`
- Công cụ QA · `src/evaluation/run_handover_parity.py`, `src/evaluation/run_runtime_verification.py`, `src/evaluation/run_ui_benchmark.py`, `src/evaluation/run_ui_soak.py`
- Hồi quy · `tests/test_dms_pose_01.py`, `tests/test_dms_ui_01.py`, `tests/test_handover_qa.py`
- Kết quả · `artifacts/evaluation/handover_dev.json`, `artifacts/evaluation/handover_offscreen.json`, `artifacts/evaluation/handover_soak.json`, `artifacts/evaluation/handover_windows.json`
- Ảnh chụp · `artifacts/ui_screenshots/handover/history.png`, `artifacts/ui_screenshots/handover/live.png`, `artifacts/ui_screenshots/handover/settings.png`, `artifacts/ui_screenshots/handover/stats.png`, `artifacts/ui_screenshots/handover/video.png`
