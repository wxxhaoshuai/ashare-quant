#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/market_cycle.html && -s reports/market_cycle.json ]]; then
    /usr/bin/open "$PWD/reports/market_cycle.html"
    exit $?
fi
.venv/bin/python -B -s -u quant.py cycle report
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$PWD/reports/market_cycle.html"
    exit $?
fi
print "请先用「更新牛熊判断」取得宽基、行业和市场指数的收盘数据。"
read -r "?按回车关闭窗口…"
exit "$rc"
