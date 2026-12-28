#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "本机模拟盘检查 · 只读运行状态，不改动账本。"
.venv/bin/python -s -u quant.py forward doctor
result=$?
if (( result != 0 )); then
    print "请先检查模拟盘终端是否运行，再查看网页里的「运行检查」。"
    print "若服务未运行，可双击「启动模拟盘.command」。"
fi
read -r "?按回车键关闭窗口…"
exit "$result"
