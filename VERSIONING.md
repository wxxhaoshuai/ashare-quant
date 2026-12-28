# 量化系统版本管理

## 代码和账户分开保存

仓库 [wxxhaoshuai/ashare-quant](https://github.com/wxxhaoshuai/ashare-quant) 的主分支是 `main`。标签 `baseline-20261228` 标记首次纳入版本管理的代码。Git 提交可以恢复源代码，不能恢复某天的账户余额。

| 目录或文件 | 用途 | 存放位置 |
| --- | --- | --- |
| `forward/`、`ledger.py` | 模拟成交、费用、风险检查与前台服务 | Git |
| `flow/`、`alpha/`、`p0/`、`p0lab/`、`adapt/` | 量价、因子、研究验证和行情适应性 | Git |
| `regime/`、`rotation/`、`market_cycle/` | 周度环境、行业轮动、指数看板 | Git |
| `disclosures/`、`surprise/`、`quality/` | 公告处理、评测规则及小型标注样本 | Git |
| `windows_runtime/` | Windows 运行包的构建和启动代码 | Git |
| `demo/`、`docs/screenshots/` | 离线演示、合成输入、回放及界面截图 | Git |
| `tmp/demo/`、`.venv-research/` | 本机重新计算的页面及可选研究环境 | 各机器独立保存 |
| `data/forward/paper.sqlite3` | 本机正在更新的模拟账本 | 各机器独立保存 |
| `data/`、`artifacts/`、`reports/`、`tmp/` | 行情、模型、归档、生成的看板与临时文件 | 各机器独立保存 |
| `.env`、密钥、安装环境、可执行分发包 | 本机配置、认证或运行文件 | 不提交 |

## 在新目录验证源码

可直接通过 HTTPS 克隆公开仓库，无需登录 GitHub。macOS 上使用 Python 3.12。以下测试用临时账本及样例报价，不联网，不需要已有模拟账户。

```sh
git clone https://github.com/wxxhaoshuai/ashare-quant.git
cd ashare-quant
python3 -B -S -m demo --check
python3 -B -S -m unittest -q test_demo test_forward_execution test_forward_quotes test_forward_watch
```

完整研究需要项目依赖和单独保存的历史数据。新克隆的目录中不会有实时账户、训练好的模型或历史看板。Windows 免安装运行包自带所需的运行时和模拟快照，普通运行无需克隆仓库。

## 日常开发

1. 在量化项目目录执行 `git status -sb`，先确认分支和改动。新功能可从最新的 `main` 新建独立分支。
2. 只暂存本次修改的源码。例如 `git add -- README.md`，然后用 `git diff --cached --stat` 和 `git diff --cached` 检查内容。
3. 运行上面的离线测试。有完整数据时可加跑 `.venv/bin/python -B -s quant.py forward verify`。
4. 用 `git commit -m "说明修改的目的"` 提交，再用 `git push -u origin HEAD` 推送当前分支。功能分支可在 GitHub 创建合并请求。
5. 查看历史可用 `git log --oneline --decorate -10`。要比较旧版本，可用 `git diff baseline-20261228..HEAD -- forward/`。

在非交易时间切换运行版本。源码有一部分已按字节封存，修改后需验证新版本，旧策略记录继续保留。要查看早期版本，可用 `git worktree add --detach ../ashare-baseline baseline-20261228`，避免在运行中的目录切换文件。

两台电脑独立采样。需要备份时，使用 SQLite 在线备份或在正常退出后保存完整的运行目录。恢复代码前后都请核对本机的账本，避免以旧的运行包覆盖已有进度。
