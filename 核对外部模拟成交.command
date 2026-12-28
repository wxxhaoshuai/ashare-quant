#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
umask 077
print "只核对 2026-12-28 的模拟成交。使用脱敏整理表，不要输入账号或密码。"
print "只读本地，处理后在 reports 文件夹新建单个离线 HTML。留空返回。"
read -r "choice?请选择格式　1 普通模拟炒股　2 SuperMind 模拟　"
case "$choice" in
  1) kind=app ;;
  2) kind=supermind ;;
  *) exit 0 ;;
esac
read -r "choice?请选择本地对照　1 AI 量价　2 AI 多因子　3 低波动趋势　"
case "$choice" in
  1) arm=price ;;
  2) arm=combined ;;
  3) arm=defensive ;;
  *) exit 0 ;;
esac
read -r "filepath?请将一份脱敏整理表 CSV 拖到此处并按回车　"
[[ -z "$filepath" ]] && exit 0
filepath="${(Q)filepath}"
out="$PWD/reports/对照-${kind}-${arm}-$(/bin/date +%Y%m%d-%H%M%S).html"
.venv/bin/python -B -s -u quant.py p0 desk --source "$kind" --arm "$arm" --csv "$filepath" --out "$out"
rc=$?
if (( rc == 0 )); then
    /usr/bin/open "$out"
    exit $?
fi
read -r "?按回车关闭窗口…"
exit "$rc"
