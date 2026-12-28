#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/alpha.html && -s artifacts/alpha/exports.json ]]; then
    /usr/bin/open "$PWD/reports/alpha.html"
    exit $?
fi
print "完整报告尚未生成，以下是本机研究进度。"
.venv/bin/python -s quant.py alpha status
status_code=$?
read -r "?按回车键关闭窗口…"
exit "$status_code"
