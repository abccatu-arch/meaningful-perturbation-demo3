@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_EXE=e:\pythonai\venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)
set "CF_EXE=%~dp0bin\cloudflared.exe"

if not exist "%CF_EXE%" (
    echo [LOI] Khong tim thay "%CF_EXE%". Vui long kiem tra lai thu muc bin\.
    pause
    exit /b 1
)

echo ============================================================
echo   Demo 3 Streamlit - Public Launcher (Cloudflare Tunnel)
echo ============================================================

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8501/_stcore/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if %ERRORLEVEL% NEQ 0 (
    echo [1/3] Dang khoi dong Streamlit o cua so nen tren port 8501...
    start "Demo3_Streamlit_8501" /min cmd /c ""%PY_EXE%" -m streamlit run demo3_streamlit.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --server.enableCORS false --server.enableXsrfProtection false"
) else (
    echo [1/3] Streamlit da dang chay san tren port 8501.
)

echo [2/3] Dang cho Streamlit san sang tren http://127.0.0.1:8501 ...
powershell -NoProfile -Command "for ($i=0; $i -lt 45; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8501/_stcore/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
if %ERRORLEVEL% NEQ 0 (
    echo [LOI] Streamlit khong phan hoi sau 45 giay.
    pause
    exit /b 1
)

echo [3/3] Dang mo Cloudflare Quick Tunnel (copy link https://*.trycloudflare.com ben duoi)...
echo Luu y: Giu cua so nay mo trong suot buoi thuyet trinh / chia se link.
echo.
"%CF_EXE%" tunnel --url http://127.0.0.1:8501
pause
