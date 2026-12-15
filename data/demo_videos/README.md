# Sáu video trình diễn · Nhóm 13

Mở `run.bat` → **Phân tích video** → **Chọn video** → `data/demo_videos/`. Bật **Phát theo thời gian thực** để dễ quan sát. Cả bộ dài khoảng 9 phút 53 giây. Nếu cần trình bày nhanh, xem 15 giây đầu của 01, 10 giây đầu của 02, rồi chiếu 04 và 05.

| Tệp | Mốc gợi ý theo video | Điều cần quan sát |
|---|---|---|
| `01_mat_mo_chop_mat_binh_thuong_EB8_04.avi` | Khoảng 6, 9 và 12 giây | Chớp mắt ngắn, viền giữ màu. Lượt Dev trước đếm 27 lần so với 31 lần có nhãn, không báo nhắm mắt kéo dài. |
| `02_nham_mat_keo_dai_cui_dau_P1043115.mp4` | 4,32–7,36 giây | Nhắm mắt kéo dài kèm cúi đầu. Từng có cảnh báo mắt cấp 1 và 2. |
| `03_canh_bao_tang_cap_P1042793.mp4` | 27,16–30,52 giây là một đợt nhắm mắt dài | C1 từng từ chối hiệu chuẩn và dùng ngưỡng mặc định. Toàn tệp từng có cấp 1, 2 và 3. Cấp 3 chỉ xuất hiện 4 khung, không bảo đảm thấy tại mốc này. |
| `04_ngap_ban_dem_P1043120.mp4` | 1–4, 7–9 và 13–14 giây | Ba đợt ngáp. Lượt trước không báo nhắm mắt kéo dài. |
| `05_deo_kinh_khi_ngap_P1043080.mp4` | 3,56–6,84 và 10,44–13,44 giây | Quan sát theo dõi mắt qua kính khi ngáp. Lượt trước không có sự kiện cảnh báo mắt. |
| `06_quay_dau_anh_sang_yeu_P1042777.mp4` | 11,52–14,16 giây và 01:03–01:06 | Nhắm mắt rồi quay đầu ở đoạn sau. Muốn minh họa cảnh báo hướng đầu, bật tùy chọn thử nghiệm R05, mặc định tắt. |

Mốc mắt và ngáp lấy từ nhãn nguồn. Mốc hướng đầu dựa vào góc ước lượng đã lưu. Kết quả tham khảo từ [lượt Dev trước](../../artifacts/evaluation/handover_dev.json), có thể khác khi trình diễn. Ngáp không phải nhãn nhắm mắt. Cảnh báo không xác nhận người trong hình đã ngủ.

## Nguồn và giấy phép

- **01** · Eyeblink8, Drutarovsky & Fogelton, bản [Blinking Matters](https://www.blinkingmatters.com/research), [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.html). Tệp gốc `26122013_230654_cam.avi`.
- **02–06** · [NITYMED HDTV720](https://www.kaggle.com/datasets/nikospetrellis/nitymed), Nikos Petrellis, [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/). Nhãn tham khảo [FL3D](https://www.kaggle.com/datasets/matjazmuc/frame-level-driver-drowsiness-detection-fl3d), Matjaz Muc, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Chỉ dùng bản sao Dev cục bộ, đổi tên và giữ nguyên từng byte. Không cắt ghép, sửa nhãn hoặc đưa video vào Git. Xem [đường dẫn gốc và SHA-256](../../artifacts/evaluation/demo_01/videos.json).
