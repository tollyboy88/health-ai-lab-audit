#!/bin/bash
# ─────────────────────────────────────────────────────────────
# Health AI Lab Audit — Start Script
# Run from inside the health-ai-lab-audit/ directory
# ─────────────────────────────────────────────────────────────

set -e

echo "======================================"
echo "  Health AI Lab Audit — DKA Risk MVP "
echo "======================================"

# Scrub null-byte padding that Windows/Linux VFS sync can add to .py files
echo "[0/3] Checking Python source files for null bytes..."
python3 - <<'PYEOF'
import os, sys
fixed = []
for root, dirs, files in os.walk("app"):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for fname in files:
        if not fname.endswith(".py"):
            continue
        path = os.path.join(root, fname)
        with open(path, "rb") as f:
            data = f.read()
        if b"\x00" in data:
            clean = data.rstrip(b"\x00")
            tmp = path + ".clean"
            with open(tmp, "wb") as f:
                f.write(clean)
            os.replace(tmp, path)
            fixed.append(fname)
if fixed:
    print(f"  Stripped null bytes from: {', '.join(fixed)}")
else:
    print("  All source files clean.")
PYEOF

# Install dependencies
echo "[1/3] Installing Python dependencies..."
pip install -r requirements.txt --quiet --break-system-packages

# Start FastAPI in background
echo "[2/3] Starting FastAPI backend on http://127.0.0.1:8000 ..."
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload &
FASTAPI_PID=$!
sleep 3

# Start Streamlit
echo "[3/3] Starting Streamlit frontend on http://localhost:8501 ..."
streamlit run frontend/streamlit_app.py --server.port 8501 &
STREAMLIT_PID=$!

echo ""
echo "✅ Both services are running:"
echo "   FastAPI:   http://127.0.0.1:8000/docs"
echo "   Streamlit: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop both services."

trap "kill $FASTAPI_PID $STREAMLIT_PID 2>/dev/null; exit" INT TERM
wait
