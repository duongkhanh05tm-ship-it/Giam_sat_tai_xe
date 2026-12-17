@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   THIẾT LẬP MÔI TRƯỜNG — GIÁM SÁT TÀI XẾ (NHÓM 13)
echo   Thiết lập môi trường Python .venv và kiểm tra model cục bộ
echo ============================================================
echo.

set "VENV_PY=.venv\Scripts\python.exe"
set "REQ_FILE=requirements.txt"

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        echo [OK] Phát hiện môi trường ảo đã tồn tại: "%VENV_PY%"
        echo      Giữ nguyên .venv hiện tại — không xóa, không ghi đè.
        goto :CHECK_VENV_PY
    )
    echo [CẢNH BÁO] .venv hiện có không chạy được trên máy này.
    echo            Thường gặp khi thư mục dự án được chép từ máy khác.
    echo            Đang xóa .venv hỏng để tạo lại môi trường mới...
    rmdir /s /q ".venv"
    if exist ".venv" (
        echo [LỖI] Không xóa được thư mục .venv. Hãy đóng các cửa sổ đang dùng thư mục dự án,
        echo       xóa thủ công thư mục .venv rồi chạy lại setup.bat.
        goto :FAIL
    )
)

echo [1/4] Đang tìm Python tương thích [Python 3.10 - 3.12]...
set "SYS_PY="

py -3.12 -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=py -3.12"
    goto :CREATE_VENV
)

py -3 -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=py -3"
    goto :CREATE_VENV
)

python -c "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "SYS_PY=python"
    goto :CREATE_VENV
)

echo [LỖI] Không tìm thấy Python tương thích [yêu cầu Python 3.10 - 3.12].
echo       Vui lòng cài đặt Python 3.12 từ https://www.python.org/downloads/
echo       và chọn "Add Python to PATH", sau đó chạy lại setup.bat.
goto :FAIL

:CREATE_VENV
echo [OK] Sử dụng trình thông dịch: %SYS_PY%
echo [2/4] Đang tạo môi trường ảo .venv...
%SYS_PY% -m venv .venv
if errorlevel 1 (
    echo [LỖI] Tạo môi trường ảo .venv thất bại.
    goto :FAIL
)

:CHECK_VENV_PY
"%VENV_PY%" -c "import sys; print('[OK] Python trong .venv:', sys.version.split()[0]); raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)"
if errorlevel 1 (
    echo [CẢNH BÁO] Phiên bản Python trong .venv nằm ngoài phạm vi khuyến nghị [3.10 - 3.12].
)

echo.
echo [3/4] Kiểm tra requirements.txt và gói thư viện...
if not exist "%REQ_FILE%" (
    echo [LỖI] Không tìm thấy "%REQ_FILE%" trong thư mục dự án.
    goto :FAIL
)

choice /C YN /N /M "Bạn có muốn cài đặt/đồng bộ thư viện từ requirements.txt? [Y/N]: "
if errorlevel 2 goto :SKIP_INSTALL
if errorlevel 1 goto :DO_INSTALL

:DO_INSTALL
echo Đang chạy pip install -r requirements.txt...
"%VENV_PY%" -m pip install -r "%REQ_FILE%"
if errorlevel 1 (
    echo [LỖI] Cài đặt thư viện thất bại. Xem chi tiết lỗi phía trên.
    goto :FAIL
)
goto :PIP_CHECK

:SKIP_INSTALL
echo [BỎ QUA] Không chạy pip install theo lựa chọn người dùng.

:PIP_CHECK
echo Đang kiểm tra tính toàn vẹn gói thư viện [pip check]...
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo [CẢNH BÁO] pip check phát hiện xung đột thư viện. Vui lòng kiểm tra log phía trên.
    goto :FAIL
)

echo Đang kiểm tra giao diện desktop PySide6...
"%VENV_PY%" -c "import PySide6; print('[OK] PySide6:', PySide6.__version__)" >nul 2>&1
if errorlevel 1 (
    echo [THIẾU] Chưa cài đặt PySide6 trong .venv.
    echo         Hãy chạy lại setup.bat và chọn [Y] để cài đặt requirements.txt.
    goto :FAIL
)
"%VENV_PY%" -c "import PySide6; print('[OK] PySide6:', PySide6.__version__)"

echo.
echo [4/4] Kiểm tra các tệp model cục bộ [không tự động tải dataset hoặc huấn luyện]...
set "MISSING_ANY=0"

if exist "models\face_landmarker.task" (
    echo [OK] MediaPipe Face Landmarker : models\face_landmarker.task
) else (
    set "MISSING_ANY=1"
    echo [THIẾU] MediaPipe Face Landmarker : models\face_landmarker.task
    echo         Hướng dẫn: Xem models\face_landmarker.metadata.json hoặc README.md
    echo         để tải file face_landmarker.task chính thức từ Google MediaPipe.
)

if exist "models\eye_state_svm.joblib" (
    echo [OK] Mô hình HOG + Linear SVM  : models\eye_state_svm.joblib
) else (
    set "MISSING_ANY=1"
    echo [THIẾU] Mô hình HOG + Linear SVM  : models\eye_state_svm.joblib
    echo         Lưu ý: Chế độ EAR vẫn chạy bình thường. Để dùng SVM/So sánh,
    echo         xem hướng dẫn tái lập mô hình trong README.md.
)

if exist "models\eye_state_svm.metadata.json" (
    echo [OK] Metadata mô hình SVM      : models\eye_state_svm.metadata.json
) else (
    set "MISSING_ANY=1"
    echo [THIẾU] Metadata mô hình SVM      : models\eye_state_svm.metadata.json
)

echo.
if "%MISSING_ANY%"=="0" (
    echo ============================================================
    echo   HOÀN TẤT! Môi trường và model đã sẵn sàng.
    echo   Hãy chạy run.bat để mở chương trình Giám sát tài xế.
    echo ============================================================
) else (
    echo ============================================================
    echo   MÔI TRƯỜNG PYTHON SẴN SÀNG, NHƯNG CÒN THIẾU MỘT SỐ MODEL.
    echo   Vui lòng xem hướng dẫn phía trên hoặc trong README.md.
    echo ============================================================
)

if not defined DMS_NO_PAUSE pause
exit /b 0

:FAIL
echo.
echo [THẤT BẠI] Quá trình thiết lập chưa hoàn tất.
if not defined DMS_NO_PAUSE pause
exit /b 1
