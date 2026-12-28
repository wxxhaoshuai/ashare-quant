#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "A 股模拟盘 · 只读公开行情，只记虚拟账本"
print "请保留本窗口并让电脑唤醒、联网。重复打开只会显示已有服务。"
.venv/bin/python -s -u quant.py forward serve --open
result=$?
if (( result != 0 )); then
    print "本机服务未能正常运行，请保留上方错误信息。"
    read -r "?按回车键关闭窗口…"
fi
exit "$result"
