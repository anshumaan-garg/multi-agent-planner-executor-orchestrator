import json
import urllib.request
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

PYTHON_VERSION = (
    f"{__import__('sys').version_info.major}."
    f"{__import__('sys').version_info.minor}"
)

print("=" * 55)
print(" PYTHON PACKAGE COMPATIBILITY SCAN")
print("=" * 55)

print(f"Target Python version: {PYTHON_VERSION}")

requirements_file = Path("requirements.txt")

if not requirements_file.exists():
    raise SystemExit("ERROR: requirements.txt not found")

def get_package_metadata(package):
    url = f"https://pypi.org/pypi/{package}/json"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Python-Compliance-Engine"}
    )

    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read())

for line in requirements_file.read_text().splitlines():

    line = line.strip()

    if not line or line.startswith("#") or line.startswith("-"):
        continue

    try:
        requirement = Requirement(line)
    except Exception:
        print(f"SKIPPED: Cannot parse {line}")
        continue

    if requirement.url:
        print(f"SKIPPED: Direct URL dependency {requirement.name}")
        continue

    if requirement.marker and not requirement.marker.evaluate():
        continue

    package = requirement.name

    print("\n" + "-" * 45)
    print(f"Package: {package}")

    try:
        metadata = get_package_metadata(package)

        installed_constraint = str(requirement.specifier) or "Any"

        print(f"Required version: {installed_constraint}")

        releases = metadata.get("releases", {})
        compatible = []

        for release, files in releases.items():

            try:
                version = Version(release)
            except Exception:
                continue

            if version.is_prerelease or version.is_devrelease:
                continue

            python_requirements = [
                file.get("requires_python")
                for file in files
                if file.get("requires_python")
            ]

            if not python_requirements:
                continue

            if any(
                __import__("packaging.specifiers", fromlist=["SpecifierSet"])
                .SpecifierSet(spec)
                .contains(PYTHON_VERSION)
                for spec in python_requirements
            ):
                compatible.append(version)

        if compatible:

            latest = max(compatible)

            print("Python compatibility: SUPPORTED")
            print(f"Latest declared compatible release: {latest}")

            if requirement.specifier and not requirement.specifier.contains(
                latest, prereleases=True
            ):
                print("UPDATE AVAILABLE: Check the newer compatible release.")

        else:
            print("Python compatibility: UNKNOWN")
            print("No reliable release compatibility metadata found.")

    except Exception as error:
        print(f"METADATA CHECK FAILED: {error}")

print("\n" + "=" * 55)
print(" COMPATIBILITY SCAN COMPLETED")
print("=" * 55)