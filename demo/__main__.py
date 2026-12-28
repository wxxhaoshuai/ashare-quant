"""Rebuild an isolated offline demo. No server, login or third-party packages."""

import argparse
import sys
import webbrowser

from forward.util import atomic

from .engine import HERE, javascript, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--bundle", action="store_true", help="refresh the checked-in replay.js"
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="verify the checked-in replay without writing",
    )
    parser.add_argument(
        "--no-open", action="store_true", help="do not open the browser"
    )
    args = parser.parse_args()
    replay = run()
    content = javascript(replay)
    print(
        f"Synthetic replay: {len(replay['frames'])} frames / "
        f"{len(replay['trades'])} simulated fills"
    )
    if args.check:
        if content != (HERE / "replay.js").read_bytes():
            sys.exit(
                "Replay mismatch. Check the inputs or rebuild with python -m demo --bundle."
            )
        print("OK: bundled replay matches the engine.")
        return
    if args.bundle:
        atomic(HERE / "replay.js", content)
        return
    target = HERE.parent / "tmp" / "demo"
    for name in ("style.css", "view.js", "index.html"):
        atomic(target / name, (HERE / name).read_bytes())
    atomic(target / "replay.js", content)
    url = (target / "index.html").as_uri()
    print(url)
    if not args.no_open and not webbrowser.open(url):
        print("Please open the URL above in your browser.")


if __name__ == "__main__":
    main()
