#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "仅适用于 12 月 28 日首个模拟交易日开盘前。核验报价，不保存快照或操作账户。"
.venv/bin/python -B -s -u auction_review.py --preflight
rc=$?
if (( rc != 0 )); then
    print "若已经开盘，请使用「检查模拟盘.command」查看实际服务状态。"
fi
read -r "?按回车关闭窗口…"
exit "$rc"
