#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "首日三个方案的只读快照。此操作不登录、不导入外部数据、不下单。"
.venv/bin/python -B -s -u quant.py p0 desk
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$PWD/reports/paper_compare.html"
    exit $?
fi
read -r "?按回车关闭窗口…"
exit "$rc"
