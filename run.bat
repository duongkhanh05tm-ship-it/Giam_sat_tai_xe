@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
set "MP_MODEL=models\face_landmarker.task"
set "SVM_MODEL=models\eye_state_svm.joblib"
set "SVM_META=models\eye_state_svm.metadata.json"

if not exist "%VENV_PY%" (
    echo ============================================================
    echo   [LỖI] Không tìm thấy môi trường ảo Python: "%VENV_PY%"
    echo   Vui lòng chạy setup.bat trước để thiết lập môi trường.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

if not exist "main.py" (
    echo [LỖI] Không tìm thấy main.py trong thư mục dự án.
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

:MENU
echo.
echo ============================================================
echo   GIÁM SÁT TÀI XẾ — NHÓM 13 (HỌC MÁY)
echo ============================================================
echo   [1] Giám sát trực tiếp bằng camera
echo   [2] Phân tích video có sẵn
echo   [3] Nghe thử âm thanh cảnh báo
echo   [0] Thoát
echo ============================================================
choice /C 0123 /N /M "Chọn chức năng [0-3]: "
if errorlevel 4 goto :OPT_AUDIO
if errorlevel 3 goto :OPT_VIDEO
if errorlevel 2 goto :OPT_CAMERA
if errorlevel 1 goto :EXIT_OK
goto :MENU

:OPT_CAMERA
call :CHECK_UNIFIED_MODELS
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
echo [Khởi chạy] Giám sát trực tiếp (EAR + SVM, hiển thị vùng ảnh mắt)...
echo             Phím tắt: Q/ESC Thoát, C Hiệu chuẩn lại, F Toàn màn hình, V Viền mắt
"%VENV_PY%" main.py --source 0 --mode ear --calibrate --compare --debug-roi
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:OPT_VIDEO
call :CHECK_UNIFIED_MODELS
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
echo [Phân tích video] Chạy đồng thời EAR + SVM kèm hiển thị vùng ảnh mắt.
"%VENV_PY%" main.py --source-prompt --mode ear --compare --debug-roi
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:OPT_AUDIO
echo.
echo --- NGHE THỬ ÂM THANH CẢNH BÁO ---
echo   [1] Cấp 1 — Nhắc nhở (2 tiếng dài 880Hz)
echo   [2] Cấp 2 — Cảnh báo nguy hiểm (luân phiên 900/1200Hz)
echo   [3] Cấp 3 — Cảnh báo khẩn cấp (còi biến thiên 850-1500Hz)
echo   [0] Quay lại menu chính
choice /C 0123 /N /M "Chọn cấp cảnh báo muốn nghe thử [0-3]: "
if errorlevel 4 goto :AUDIO_L3
if errorlevel 3 goto :AUDIO_L2
if errorlevel 2 goto :AUDIO_L1
goto :MENU

:AUDIO_L1
echo.
"%VENV_PY%" main.py --test-audio 1
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:AUDIO_L2
echo.
"%VENV_PY%" main.py --test-audio 2
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:AUDIO_L3
echo.
"%VENV_PY%" main.py --test-audio 3
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:CHECK_UNIFIED_MODELS
if not exist "%MP_MODEL%" (
    echo.
    echo [LỖI] Thiếu model MediaPipe: "%MP_MODEL%"
    echo       Vui lòng chạy setup.bat hoặc xem README.md để bổ sung model.
    exit /b 1
)
if not exist "%SVM_MODEL%" (
    echo.
    echo [LỖI] Thiếu model SVM: "%SVM_MODEL%"
    echo       Chế độ giám sát mặc định cần cả MediaPipe và HOG + Linear SVM.
    echo       Gợi ý: Nhà phát triển có thể chạy chế độ EAR thuần qua CLI trong README.md.
    exit /b 1
)
if not exist "%SVM_META%" (
    echo.
    echo [LỖI] Thiếu metadata model SVM: "%SVM_META%"
    exit /b 1
)
exit /b 0

:CHECK_EXIT
echo.
if not "%RUN_EXIT%"=="0" (
    echo [LỖI] Chương trình kết thúc với mã lỗi %RUN_EXIT%. Vui lòng xem chi tiết thông báo phía trên.
    if not defined DMS_NO_PAUSE pause
)
goto :MENU

:AFTER_RUN_PAUSE
if not defined DMS_NO_PAUSE pause
goto :MENU

:EXIT_OK
echo Tạm biệt!
exit /b 0
