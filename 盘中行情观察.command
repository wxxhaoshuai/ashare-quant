#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "按上次完整收盘观察行情。仅连续竞价时读取腾讯、新浪公开全成分与指数快照。"
.venv/bin/python -B -s -u quant.py radar --quotes
rc=$?
read -r "?按回车关闭窗口…"
exit "$rc"
