#!/bin/zsh -f
cd -- "${0:A:h}" || exit 1
export PYTHONNOUSERSITE=1
print "复测第八期公式搜索 · 使用本机 CPU 和已保存的训练数据。"
print "不下载行情，不写入研究档案，也不触碰模拟账户。"
.venv/bin/python -s -u quant.py alpha benchmark
status_code=$?
if (( status_code == 0 )); then
    print
    print "在内存中复训首个交易周使用的两套模型，只核对，不替换。"
    .venv/bin/python -s -u quant.py alpha refit
    status_code=$?
fi
if (( status_code != 0 )); then
    print "未能复现，保留上面的信息以便核查。"
fi
read -r "?按回车键关闭窗口…"
exit "$status_code"
