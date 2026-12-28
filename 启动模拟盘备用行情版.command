#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
print "仅作首期模拟盘的人工备用入口，原服务运行时不切换、不重启。"
.venv/bin/python -s -B -u paper_backup.py --open
rc=$?
if (( rc != 0 )); then
    read -r "?请保留错误提示，按回车关闭窗口…"
fi
exit "$rc"
