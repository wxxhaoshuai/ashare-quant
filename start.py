"""Open the offline demo, optionally preparing a separate Python 3.12 research venv."""

import argparse
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / ".venv-research"
BUNDLED = ROOT / "demo" / "index.html"


def install_research():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Research installation requires Python 3.12.")
    python = RESEARCH / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if RESEARCH.is_symlink() or (
        RESEARCH.exists() and not (RESEARCH / "pyvenv.cfg").is_file()
    ):
        raise RuntimeError(
            "Refusing to write to an unrelated .venv-research directory."
        )
    if not python.is_file():
        print("Creating .venv-research (leaves .venv and system packages unchanged).")
        subprocess.run([sys.executable, "-I", "-m", "venv", str(RESEARCH)], check=True)
    subprocess.run(
        [
            str(python),
            "-I",
            "-c",
            (
                "import sys; from pathlib import Path; "
                "sys.exit(0 if sys.version_info[:2] == (3,12) and "
                "Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve() else 1)"
            ),
            str(RESEARCH),
        ],
        check=True,
    )
    pip = [str(python), "-I", "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(pip + ["install", "-r", str(ROOT / "requirements.txt")], check=True)
    subprocess.run(pip + ["check"], check=True)
    print("Research environment ready:", python)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--install", action="store_true", help="install research dependencies"
    )
    mode.add_argument(
        "--bundled", action="store_true", help="use the included static replay"
    )
    parser.add_argument(
        "--no-open", action="store_true", help="verify without opening a browser"
    )
    args = parser.parse_args()
    page = BUNDLED
    python = sys.executable
    if args.install:
        try:
            python = install_research()
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            print("Install failed:", exc, file=sys.stderr)
            print("You can still open demo/index.html offline.", file=sys.stderr)
            return 1
    if not args.bundled:
        try:
            subprocess.run(
                [
                    str(python),
                    "-E",
                    "-B",
                    "-S",
                    "-X",
                    "utf8",
                    "-m",
                    "demo",
                    "--no-open",
                ],
                cwd=ROOT,
                check=True,
            )
            page = ROOT / "tmp" / "demo" / "index.html"
        except (OSError, subprocess.CalledProcessError):
            print("Rebuild failed. Using the bundled replay instead.", file=sys.stderr)
            if args.no_open or args.install:
                return 1
    for sibling in ("index.html", "style.css", "replay.js", "view.js"):
        if not page.with_name(sibling).is_file():
            print("Incomplete download. Extract the entire ZIP.", file=sys.stderr)
            return 1
    print("Offline demo:", page.as_uri())
    if not args.no_open and not webbrowser.open(page.as_uri()):
        print(
            "No default browser found. Open the local HTML file above.", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
