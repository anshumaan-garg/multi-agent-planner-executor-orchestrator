
#!/usr/bin/env bash

set -Eeuo pipefail

echo "======================================"
echo " LICENSE COMPLIANCE SCAN"
echo "======================================"

if [[ ! -f requirements.txt ]]; then
    echo "ERROR: requirements.txt not found"
    exit 1
fi

echo "[1] Checking repository license"

LICENSE_FOUND=false

for file in LICENSE LICENSE.md LICENSE.txt COPYING; do
    if [[ -f "$file" ]]; then
        echo "Repository license found: $file"
        LICENSE_FOUND=true
        break
    fi
done

if [[ "$LICENSE_FOUND" == false ]]; then
    echo "WARNING: No repository LICENSE file found"
fi

echo ""
echo "[2] Installing license scanner"

python -m pip install pip-licenses

echo ""
echo "[3] Scanning dependency licenses"

pip-licenses \
    --format=json \
    --output-file=license_report.json

echo ""
echo "[4] Reporting license information"

python - <<'PY'
import json
from pathlib import Path

with open("license_report.json") as file:
    packages = json.load(file)

config = Path("config/allowed_licenses.txt")

allowed = set()

if config.exists():
    allowed = {
        line.strip().lower()
        for line in config.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

for package in packages:

    name = package.get("Name", "Unknown")
    version = package.get("Version", "Unknown")
    license_name = package.get("License", "").strip()

    print(f"\nPackage: {name}")
    print(f"Version: {version}")
    print(f"License: {license_name or 'UNKNOWN'}")

    if not license_name:
        print("Status: UNKNOWN - Manual review required")

    elif not allowed:
        print("Status: REPORT ONLY")

    elif license_name.lower() in allowed:
        print("Status: APPROVED LIST MATCH")

    else:
        print("Status: REVIEW REQUIRED")

print("\nLicense reporting completed.")
PY

echo ""
echo "LICENSE SCAN COMPLETED"
echo "Report: license_report.json"

# Report-only: findings do not fail the workflow.
exit 0