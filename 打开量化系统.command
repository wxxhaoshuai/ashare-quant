#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
if [[ -s reports/index.html ]]; then
    /usr/bin/open "$PWD/reports/index.html"
    exit $?
fi
print "总首页文件 reports/index.html 缺失。请在项目中重新生成报告。"
read -r "?按回车关闭窗口…"
exit 1
