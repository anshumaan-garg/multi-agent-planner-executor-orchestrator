
#!/usr/bin/env bash

set -Eeuo pipefail

echo "======================================"
echo " DEPENDENCY COMPLIANCE SCAN"
echo "======================================"

if [[ ! -f requirements.txt ]]; then
    echo "ERROR: requirements.txt not found"
    exit 1
fi

python --version

python -m pip install --upgrade pip packaging

echo ""
echo "[1] Installing project dependencies"

python -m pip install -r requirements.txt

echo ""
echo "[2] Checking dependency conflicts"

python -m pip check

echo ""
echo "[3] Checking Python compatibility using PyPI"

python scripts/python_compatibility_scan.py

echo ""
echo "DEPENDENCY COMPLIANCE SCAN COMPLETED"