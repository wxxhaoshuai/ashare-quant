#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "核对 12 组冻结名单，仅读取本机已归档的日线。未到期留空，不发送订单。"
.venv/bin/python -B -s -u quant.py adapt follow
rc=$?
read -r "?按回车关闭窗口…"
exit "$rc"
