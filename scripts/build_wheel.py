"""Build portable wheels without embedding local source or dependency paths."""

import argparse
import base64
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from build_wasm import PROJECT_ROOT, build_environment
from check_wasm_paths import MARKERS


def prepare_wheel(source: Path, destination: Path) -> None:
    """Keep the inventory and its references consistent with the wheel RECORD."""
    # Cargo component IDs use the absolute file URI, even when rustc remaps paths.
    prefix = f"path+{PROJECT_ROOT.as_uri()}/".encode()
    with ZipFile(source) as wheel:
        files = {entry.filename: wheel.read(entry) for entry in wheel.infolist()}
        (record,) = (name for name in files if name.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(files[record].decode())))
        if {row[0] for row in rows} != files.keys():
            raise ValueError("Wheel contents differ from RECORD")
        for row in rows:
            name, digest, size = row
            if name == record:
                continue
            data = files[name]
            if digest != checksum(data) or size != str(len(data)):
                raise ValueError(f"Invalid RECORD entry for {name}")
            if name.endswith(".cyclonedx.json"):
                data = data.replace(prefix, b"path+file:./")
                json.loads(data)
                files[name] = data
                row[1:] = [checksum(data), str(len(data))]
            if any(marker in data for marker in (*MARKERS, b".scratch/", b".scratch\\")):
                raise ValueError(f"Local build path in {name}")
        for name in ("LICENSE", "NOTICE"):
            (entry,) = (path for path in files if path.endswith(f".dist-info/licenses/{name}"))
            if files[entry] != (PROJECT_ROOT / name).read_bytes():
                raise ValueError(f"Incorrect {name} in wheel")
        output = io.StringIO()
        csv.writer(output, lineterminator="\n").writerows(rows)
        files[record] = output.getvalue().encode()
        with ZipFile(destination, "w") as result:
            for entry in wheel.infolist():
                result.writestr(entry, files[entry.filename])


def checksum(data: bytes) -> str:
    """Return the URL-safe SHA-256 digest used by wheel RECORD files."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + digest.rstrip(b"=").decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "dist")
    parser.add_argument("-i", "--interpreter", nargs="+", default=[sys.executable])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        subprocess.run(
            ["maturin", "build", "--release", "--locked", "--out", tmp, "-i", *args.interpreter],
            cwd=PROJECT_ROOT,
            env=build_environment(),
            check=True,
        )
        wheels = sorted(Path(tmp).glob("*.whl"))
        if not wheels:
            raise SystemExit("maturin produced no wheels")
        for wheel in wheels:
            staged = wheel.with_suffix(".tmp")
            prepare_wheel(wheel, staged)
            staged.replace(args.out / wheel.name)
            print(args.out / wheel.name)


if __name__ == "__main__":
    main()
