@echo off
setlocal
rem Avoid slow MSMF hardware transform discovery on webcam startup, local to this launcher.
if not defined OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS set "OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0"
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

if not exist "src\ui\app.py" (
    echo [LỖI] Không tìm thấy giao diện desktop tại "src\ui\app.py".
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

"%VENV_PY%" -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo ============================================================
    echo   [LỖI] Môi trường ảo .venv không chạy được trên máy này.
    echo   Thường gặp khi thư mục dự án được chép từ máy khác.
    echo   Hãy chạy setup.bat: script sẽ tự xóa .venv hỏng và tạo lại.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

"%VENV_PY%" -c "import PySide6" >nul 2>&1
if errorlevel 1 (
    echo ============================================================
    echo   [LỖI] Chưa cài đặt thư viện giao diện PySide6 trong .venv.
    echo   Vui lòng chạy setup.bat và chọn [Y] để đồng bộ requirements.txt.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

if not exist "%MP_MODEL%" (
    echo ============================================================
    echo   [LỖI] Thiếu model MediaPipe: "%MP_MODEL%"
    echo   Vui lòng chạy setup.bat hoặc xem README.md để bổ sung model.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

if not exist "%SVM_MODEL%" (
    echo ============================================================
    echo   [LỖI] Thiếu model SVM: "%SVM_MODEL%"
    echo   Ứng dụng mặc định dùng Hybrid H3a + C1 cần cả MediaPipe và HOG + Linear SVM.
    echo   Gợi ý: Nhà phát triển vẫn có thể chạy CLI thực nghiệm qua main.py [xem README.md].
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

if not exist "%SVM_META%" (
    echo ============================================================
    echo   [LỖI] Thiếu metadata model SVM: "%SVM_META%"
    echo   Vui lòng chạy setup.bat hoặc xem README.md để kiểm tra model.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

echo [Khởi chạy] Ứng dụng Giám sát Tài xế [PySide6 Desktop Dashboard]...
"%VENV_PY%" -m src.ui.app %*
set "RUN_EXIT=%ERRORLEVEL%"

if not "%RUN_EXIT%"=="0" (
    echo.
    echo [LỖI] Ứng dụng kết thúc với mã lỗi %RUN_EXIT%. Vui lòng xem chi tiết thông báo phía trên.
    if not defined DMS_NO_PAUSE pause
    exit /b %RUN_EXIT%
)

exit /b 0
