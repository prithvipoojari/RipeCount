"""Build a small Colab source bundle using an allowlist. Excludes photos, outputs and secrets."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle():
    paths = [Path("requirements.txt"), *Path("ripecount").glob("*.py"),
             *Path("tests").glob("test_*.py"), *Path("sql").glob("*.sql")]
    with ZipFile("ripecount-source.zip", "w", ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path)
    print(f"ripecount-source.zip contains {len(paths)} source files")


if __name__ == "__main__":
    bundle()
