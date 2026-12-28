#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/p0.html && -s artifacts/p0/v2.1/exports.json ]]; then
    /usr/bin/open "$PWD/reports/p0.html"
    exit $?
fi
print "正在从封存资料生成资金与量价报告…"
.venv/bin/python -B -s -u quant.py p0 report
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$PWD/reports/p0.html"
    exit $?
fi
read -r "?按回车关闭窗口…"
exit "$rc"
