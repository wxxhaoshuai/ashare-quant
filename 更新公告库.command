#!/bin/zsh
set -eu
cd -P -- "${0:a:h}"
echo "正在核对公开公告、财报和前瞻记录。原件较多时会花一些时间。"
echo "这一步不调用云端模型或 GPU。"
.venv/bin/python -s quant.py surprise refresh
echo "核对完毕。请重新打开或刷新 reports/surprise.html。"

