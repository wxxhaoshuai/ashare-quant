"""Build and validate the isolated Windows x64 runtime. This tool only runs on the build host."""

import base64
import csv
import email
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

P = Path("tmp/winpack")
OUT = P / "AQWin/bin/runtime"
OUT.mkdir(exist_ok=True, parents=True)
lock = {}
versions = {}
reqs = []
tags = set(cpython_tags((3, 13), ["cp313"], ["win_amd64"])) | set(
    compatible_tags((3, 13), "cp313", ["win_amd64"])
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def deploy(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and path.read_bytes() == raw:
        return
    path.write_bytes(raw)


py = sha(P / "pywin.tar.gz")
assert py == "8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932"
lock["cpython-3.13.18+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"] = (
    py
)
prefix = P / "runtime/python"
for item in prefix.rglob("*"):
    if not item.is_file():
        continue
    name = item.relative_to(prefix).as_posix()
    if (
        name.startswith(
            ("Lib/site-packages/pip", "Lib/ensurepip/", "Scripts/", "Lib/test/")
        )
        or "__pycache__" in name
    ):
        continue
    assert not item.is_symlink()
    deploy(OUT / name, item.read_bytes())
env = default_environment()
env.update(
    sys_platform="win32",
    os_name="nt",
    platform_system="Windows",
    platform_machine="AMD64",
    python_full_version="3.13.18",
    python_version="3.13",
    implementation_version="3.13.18",
    extra="",
)
for whl in sorted([*P.glob("wheels/*.whl"), *P.glob("vc/*.whl")]):
    name, version, _, wheel_tags = parse_wheel_filename(whl.name)
    assert wheel_tags & tags, whl.name
    lock[whl.name] = sha(whl)
    with ZipFile(whl) as z:
        names = z.namelist()
        (record,) = [k for k in names if k.endswith(".dist-info/RECORD")]
        (meta,) = [k for k in names if k.endswith(".dist-info/METADATA")]
        m = email.message_from_bytes(z.read(meta))
        versions[name] = str(version)
        assert canonicalize_name(m["Name"]) == name and m["Version"] == str(version)
        for dep in m.get_all("Requires-Dist", []):
            key = Requirement(dep)
            if not key.marker or key.marker.evaluate(env):
                reqs.append((name, key))
        audit = {
            k: (h, n) for k, h, n in csv.reader(io.StringIO(z.read(record).decode()))
        }
        for n in names:
            if n.endswith("/"):
                continue
            assert not (
                n.startswith("/") or ".." in n.split("/") or ":" in n or "\\" in n
            )
            raw = z.read(n)
            h, size = audit[n]
            if n != record:
                assert int(size) == len(
                    raw
                ) and h == "sha256=" + base64.urlsafe_b64encode(
                    hashlib.sha256(raw).digest()
                ).decode().rstrip("="), n
            dest = OUT / "Lib/site-packages" / n
            if ".data/" in n:
                _, kind, leaf = n.split("/", 2)
                if kind == "scripts" or leaf.startswith("Scripts/"):
                    continue
                assert (
                    kind == "data" and name == "msvc-runtime" and leaf.endswith(".dll")
                )
                dest = OUT / leaf
            if (
                "tests" in n.split("/") or "test" in n.split("/")
            ) and "license" not in n.lower():
                continue
            deploy(dest, raw)
for src, req in reqs:
    name = canonicalize_name(req.name)
    assert name in versions and versions[name] in req.specifier, (
        src,
        req,
        versions.get(name),
    )
for pin in Path("requirements.txt").read_text().splitlines():
    name, v = pin.split("==")
    assert versions[canonicalize_name(name)] == v
instructions = "python313.zip\n.\nLib\nDLLs\nLib\\site-packages\nimport site\n"
(OUT / "python313._pth").write_bytes(instructions.replace("\n", "\r\n").encode("ascii"))
(OUT / "dependencies.json").write_text(
    json.dumps({"sha256": lock, "versions": versions}, indent=2)
)
print(len(lock), "records. All required Windows packages resolved and verified.")
print(len(list(OUT.rglob("*"))), "items")
