@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY_EXE=e:\pythonai\venv\Scripts\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

echo ============================================================
echo   Demo 3 Streamlit - Local ^& LAN Launcher (Port 8501)
echo ============================================================
echo [1/2] Dia chi truy cap:
echo   - Tren may nay : http://localhost:8501
for /f "tokens=*" %%I in ('powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch 'Loopback|vEthernet' -and $_.IPAddress -notlike '169.254.*' } | Select-Object -First 1 -ExpandProperty IPAddress)"') do (
    echo   - Mang LAN     : http://%%I:8501
)
echo.
echo [2/2] Dang mo trinh duyet va khoi dong Streamlit...
start "" "http://localhost:8501"
"%PY_EXE%" -m streamlit run demo3_streamlit.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
pause
