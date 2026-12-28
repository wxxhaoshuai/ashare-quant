#!/bin/zsh
set -eu
cd -P -- "${0:a:h}"
echo "A 股研究 · OpenAI"
echo "请在弹出的系统输入框操作。密钥仅用于本项目，不会打印或通过此步骤发起付费请求。"
exec .venv/bin/python -s quant.py surprise configure
