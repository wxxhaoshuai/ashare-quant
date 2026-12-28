#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "从中证和国证官网读取 4 条宽基、77 条行业、5 条市场指数的公开收盘数据。"
print "会复用已归档的行情，逐项更新可能需要几分钟。只更新牛熊观察，不改交易计划。"
.venv/bin/python -B -s -u quant.py cycle fetch
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$PWD/reports/market_cycle.html"
    exit $?
fi
print "本次未能确认最新收盘，请稍后再试。查看已有报告时，请核对顶部日期。"
read -r "?按回车关闭窗口…"
exit "$rc"
