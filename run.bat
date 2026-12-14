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
    echo   [LOI] Khong tim thay moi truong ao Python: "%VENV_PY%"
    echo   Vui long chay setup.bat truoc de thiet lap moi truong.
    echo ============================================================
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

if not exist "main.py" (
    echo [LOI] Khong tim thay main.py trong thu muc du an.
    if not defined DMS_NO_PAUSE pause
    exit /b 1
)

:MENU
echo.
echo ============================================================
echo   GIÁM SÁT TÀI XẾ — NHÓM 13 (HỌC MÁY)
echo ============================================================
echo   [1] Giám sát bằng EAR (mặc định, hiệu chuẩn webcam)
echo   [2] Giám sát bằng SVM (mô hình HOG + Linear SVM)
echo   [3] So sánh EAR và SVM (EAR điều khiển cảnh báo)
echo   [4] Phân tích video có sẵn
echo   [5] Nghe thử âm thanh cảnh báo (Cấp 1 / Cấp 2 / Cấp 3)
echo   [0] Thoát
echo ============================================================
choice /C 012345 /N /M "Chọn chức năng [0-5]: "
if errorlevel 6 goto :OPT_AUDIO
if errorlevel 5 goto :OPT_VIDEO
if errorlevel 4 goto :OPT_COMPARE
if errorlevel 3 goto :OPT_SVM
if errorlevel 2 goto :OPT_EAR
if errorlevel 1 goto :EXIT_OK
goto :MENU

:OPT_EAR
if not exist "%MP_MODEL%" (
    echo.
    echo [LỖI] Thiếu model MediaPipe: "%MP_MODEL%"
    echo       Vui lòng chạy setup.bat hoặc xem README.md để bổ sung model.
    goto :AFTER_RUN_PAUSE
)
echo.
echo [Khởi chạy] Giám sát bằng EAR (phím Q/ESC để thoát, C hiệu chuẩn lại, F toàn màn hình)...
"%VENV_PY%" main.py --source 0 --mode ear --calibrate
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:OPT_SVM
call :CHECK_MP_AND_SVM
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
echo [Khởi chạy] Giám sát bằng SVM (phím Q/ESC để thoát, F toàn màn hình)...
"%VENV_PY%" main.py --source 0 --mode svm
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:OPT_COMPARE
call :CHECK_MP_AND_SVM
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
echo [Khởi chạy] So sánh EAR và SVM (EAR điều khiển cảnh báo; phím Q/ESC để thoát)...
"%VENV_PY%" main.py --source 0 --mode ear --calibrate --compare
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:OPT_VIDEO
echo.
echo --- PHÂN TÍCH VIDEO CÓ SẴN ---
echo   [1] Chế độ EAR
echo   [2] Chế độ SVM
echo   [3] So sánh EAR và SVM
echo   [0] Quay lại menu chính
choice /C 0123 /N /M "Chọn chế độ phân tích video [0-3]: "
if errorlevel 4 goto :VID_COMPARE
if errorlevel 3 goto :VID_SVM
if errorlevel 2 goto :VID_EAR
goto :MENU

:VID_EAR
if not exist "%MP_MODEL%" (
    echo [LỖI] Thiếu model MediaPipe: "%MP_MODEL%"
    goto :AFTER_RUN_PAUSE
)
echo.
"%VENV_PY%" main.py --source-prompt --mode ear
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:VID_SVM
call :CHECK_MP_AND_SVM
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
"%VENV_PY%" main.py --source-prompt --mode svm
set "RUN_EXIT=%ERRORLEVEL%"
goto :CHECK_EXIT

:VID_COMPARE
call :CHECK_MP_AND_SVM
if errorlevel 1 goto :AFTER_RUN_PAUSE
echo.
"%VENV_PY%" main.py --source-prompt --mode ear --compare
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

:CHECK_MP_AND_SVM
if not exist "%MP_MODEL%" (
    echo.
    echo [LỖI] Thiếu model MediaPipe: "%MP_MODEL%"
    exit /b 1
)
if not exist "%SVM_MODEL%" (
    echo.
    echo [LỖI] Thiếu model SVM: "%SVM_MODEL%"
    echo       Gợi ý: Chế độ [1] EAR vẫn chạy được mà không cần model SVM.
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
)
:AFTER_RUN_PAUSE
if not defined DMS_NO_PAUSE pause
goto :MENU

:EXIT_OK
echo Tạm biệt!
exit /b 0
