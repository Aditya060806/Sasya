@echo off
REM Sasya one-command launcher (Windows)
REM Uses the current Python (system) so all optional features work if their packages
REM are installed there (PyTorch for leaf scan, earthengine-api for NDVI, google-genai
REM for advisory). To force a venv instead, create/activate one before running this.
setlocal

echo Installing/verifying dependencies...
python -m pip install -q -r requirements.txt

REM --- Earth Engine (live Sentinel-2 NDVI) ---
if "%EE_PROJECT%"=="" set EE_PROJECT=hunfrey-d840c
set EE_AUTH=gcloud

REM --- Report which optional features are available ---
python -c "import importlib.util as u; print('  PyTorch (leaf scan):', 'YES' if u.find_spec('torch') else 'NO - run: pip install torch torchvision pillow')"
python -c "import importlib.util as u; print('  Earth Engine (NDVI):', 'YES' if u.find_spec('ee') else 'NO')"
python -c "import importlib.util as u, os; print('  Gemini advisory   :', 'YES' if (u.find_spec('google.genai') and os.environ.get('GEMINI_API_KEY')) else 'template-only (set GEMINI_API_KEY)')"
python -c "import os; print('  Live mandi prices :', 'YES (Agmarknet)' if os.environ.get('DATAGOV_API_KEY') else 'MSP/official (set DATAGOV_API_KEY)')"

echo.
echo ============================================================
echo  Sasya is starting...
echo  Dashboard : http://localhost:8080/ui/
echo  API docs  : http://localhost:8080/docs
echo ============================================================
echo.
python -m uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
