#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "模拟盘开盘前检查 · 只读本机供电、心跳、计划与虚拟账本"
print "此窗口不启动服务，也不改动电源设置。"
.venv/bin/python -B -s -u -m alpha.preflight
result=$?
read -r "?按回车键关闭检查窗口…"
exit "$result"
