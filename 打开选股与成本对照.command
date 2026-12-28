#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/p0lab.html && -s artifacts/p0lab/r3/exports.json ]]; then
    /usr/bin/open "$PWD/reports/p0lab.html"
    exit $?
fi
.venv/bin/python -B -s -u quant.py p0lab report
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$PWD/reports/p0lab.html"
    exit $?
fi
read -r "?按回车关闭窗口…"
exit "$rc"
