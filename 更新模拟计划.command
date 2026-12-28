#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "更新下一周的模拟计划 · 在每周最后交易日 16:00 后至下周开市前使用"
print "仅下载公开市场数据。已封存的同一周不会改动。"
.venv/bin/python -s -u quant.py forward prepare --fetch
result=$?
if (( result == 0 )); then
    print "请保留原有模拟盘终端，或双击「启动模拟盘」。"
else
    print "计划更新未完成。请核对上方提示和日期，原账户不会清空。"
fi
read -r "?按回车键关闭窗口…"
exit "$result"
