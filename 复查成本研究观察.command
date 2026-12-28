#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "首期 14 组静态名单。读取已归档行情，未到期不估算，不发单。"
.venv/bin/python -B -s -u quant.py p0lab follow
rc=$?
read -r "?按回车关闭窗口…"
exit "$rc"
