#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "第八阶段 · 资金与量价。复查 27 项事前观察，未到期不估算，不读账户，不发单。"
.venv/bin/python -B -s -u quant.py p0 follow
rc=$?
if (( rc != 0 )); then
    print "请先保留上方提示以便核对。"
fi
read -r "?按回车关闭窗口…"
exit "$rc"
