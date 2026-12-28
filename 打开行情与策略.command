#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/adapt.html && -s artifacts/adapt/v1.1/exports.json ]]; then
  /usr/bin/open "$PWD/reports/adapt.html"
  exit $?
fi
.venv/bin/python -B -s -u quant.py adapt report
rc=$?
if (( rc == 0 )); then
  /usr/bin/open "$PWD/reports/adapt.html"
  exit $?
fi
read -r "?按回车关闭窗口…"
exit "$rc"
