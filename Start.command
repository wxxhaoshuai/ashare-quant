#!/bin/sh
set -eu
cd "$(dirname "$0")"
# macOS ships a python3 stub that can prompt for developer tools; avoid it.
for py in python3.12 python3; do
  exe=$(command -v "$py" || true)
  [ -n "$exe" ] || continue
  if [ "$exe" = /usr/bin/python3 ] && [ "$(uname -s)" = Darwin ]; then
    xcode-select -p >/dev/null 2>&1 || continue
  fi
  if [ "${1:-}" = --install ]; then
    "$exe" -I -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || continue
  else
    "$exe" -I -c 'import sys; sys.exit(sys.version_info < (3, 9))' || continue
  fi
  exec "$exe" -I -B -X utf8 start.py "$@"
done
if [ "${1:-}" = --install ]; then
  echo "Install Python 3.12 first. For an offline demo, open demo/index.html." >&2
  exit 1
fi
page="$PWD/demo/index.html"
[ -f "$page" ] || { echo "Extract the entire ZIP first." >&2; exit 1; }
case " $* " in *" --no-open "*) echo "$page"; exit 0 ;; esac
if [ "$(uname -s)" = Darwin ]; then exec open "$page"; fi
if command -v xdg-open >/dev/null; then exec xdg-open "$page"; fi
echo "Open $page in a browser."
