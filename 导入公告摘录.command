#!/bin/zsh
set -eu
cd -P -- "${0:a:h}"
echo "选择从第五阶段看板下载的公告摘录 JSON。只在本机核对，不调用云端模型，也不改变交易设置。"
if (( $# == 1 )); then
  source_file="$1"
else
  source_file="$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "请选择公告摘录 JSON 文件" of type {"public.json"})')" || exit 0
fi
.venv/bin/python -s quant.py surprise accept-review --file "$source_file"
echo "正在重新核对本地数据库，完成后可刷新看板。"
.venv/bin/python -s quant.py surprise build
echo "导入完成。可在「公告库」打开原公告，查看已核对的摘录。"
