
import json
import subprocess
import sys

print("==================================")
print(" PYTHON DEPRECATION SCAN")
print("==================================")

CONFIG_FILE = "config/deprecated_packages.txt"

try:
    with open(CONFIG_FILE) as f:
        deprecated = {
            line.strip().lower()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        }
except FileNotFoundError:
    print(f"ERROR: {CONFIG_FILE} not found.")
    sys.exit(1)

result = subprocess.run(
    [sys.executable, "-m", "pip", "list", "--format=json"],
    capture_output=True,
    text=True,
    check=True
)

packages = json.loads(result.stdout)

found = False

for package in packages:
    name = package["name"].lower()

    if name in deprecated:
        print(
            f"DEPRECATED PACKAGE: "
            f"{package['name']} == {package['version']}"
        )
        found = True

if found:
    print("\nDeprecation review required.")
    sys.exit(1)

print("SUCCESS: No configured deprecated packages found.")