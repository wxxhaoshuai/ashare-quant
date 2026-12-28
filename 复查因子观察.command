#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "第八期 · 独立观察复查"
print "遗传组合 02 入选本页案例时已经看过历史结果。此次只读已封存的观察和到期日线。"
print "不联网，不更改排名，不发送委托。"
print
.venv/bin/python -s -u quant.py alpha inspect gp_02
result=$?
if (( result == 0 )); then
    print
    .venv/bin/python -s -u quant.py alpha follow gp_02
    result=$?
fi
if (( result != 0 )); then
    print "未能核对，请保留上面的提示以便检查。"
fi
read -r "?按回车键关闭窗口…"
exit "$result"
