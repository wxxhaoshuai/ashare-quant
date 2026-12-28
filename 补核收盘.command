#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "仅用可验证日线补核错过的收盘，不补做任何模拟成交。"
.venv/bin/python -s -u quant.py forward close --fetch
result=$?
if (( result != 0 )); then
    print "尚有收盘未能确认。数据未发布可稍后重试，前收异常请核查公司行为。"
fi
read -r "?按回车键关闭窗口…"
exit "$result"
