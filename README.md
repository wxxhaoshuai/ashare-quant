# A 股量化研究与模拟交易 · AShare Quant

用同一组行情比较三种选股方法。从信号日评分、开盘委托到每笔成交和持仓成本，都可以在浏览器里逐步核对。

**[下载完整源码 ZIP](https://github.com/wxxhaoshuai/ashare-quant/archive/refs/heads/main.zip)**　·　[快速开始](#快速开始)　·　[安装研究环境](#安装研究环境)　·　[研究模块](#研究模块)　·　[MIT 许可](LICENSE)

![离线策略回放。三组账户的权益、回撤、模拟基准和行业持仓分布](docs/screenshots/overview.png)

> 图中标的、评分、行情和基准均为合成样例。成交与费用由项目的模拟引擎计算。演示曲线不代表真实回测或投资收益。本项目不接入券商下单。

## 快速开始

**下载 ZIP，完整解压，双击 `demo/index.html`。** 看到「离线演示」就可以开始。无需安装 Python、登录、申请 API 密钥或下载行情。

如果想让电脑从样例重新跑一遍选股和撮合，使用解压目录最外层的启动脚本。

| 系统 | 启动演示 | 可选，安装研究依赖并启动 |
| --- | --- | --- |
| Windows | 双击 `Start.cmd` | 双击 `Install.cmd` |
| macOS | 双击 `Start.command` | 双击 `Install.command` |
| Linux | `sh Start.command` | `sh Install.command` |

启动脚本优先用本机 Python 3.9 或更新版本的标准库重算，完成后用默认浏览器打开 `tmp/demo/index.html`。找不到可用的 Python 时，直接打开随附的回放。演示不启动服务器，不读取本机模拟账本，不需要 GPU。

<details>
<summary>下载后没打开页面，或者更习惯使用终端</summary>

- 请先完整解压。单独下载一个 HTML 文件会缺少样式、脚本和数据。确认 `demo/` 下的 `index.html`、`style.css`、`view.js` 和 `replay.js` 在一起。
- 如果系统拦截下载的脚本，直接用近期版本的 Chrome、Edge、Firefox 或 Safari 打开 `demo/index.html`。无需关闭系统的安全保护。
- 启动脚本需要可写目录才能保存重算结果。没有图形界面时可以使用 `python3 -B -S -m demo --no-open`，然后将生成的 `tmp/demo/` 整个文件夹复制到有浏览器的设备。
- Windows 终端可把下列 `python3` 换成 `py -3.12`。在仓库根目录执行命令。

```sh
git clone https://github.com/wxxhaoshuai/ashare-quant.git
cd ashare-quant
python3 -B -S -m demo
```

</details>

## 从一笔成交开始

1. **查看选股依据。** 打开「选股评分」，在 36 只虚构标的中查找 `D016`。切换 AI 多因子、AI 量价和低波动趋势账户，比较分数、排名和入选结果。
2. **观察分批成交。** 选择 AI 多因子，在「持仓与成交」把进度拖到最左端，切到「委托」。向前走两帧，观察等待、部分成交和完成。点击 `D016` 可以看到两笔模拟买入。
3. **核对 T+1。** 切回「持仓」。首日刚买入的股份可卖数量为零，拖到次日后再看可卖数量。通过右上角按钮导出当前表格。
4. **比较风险。** 回到「策略回放」，点「回撤」比较三组账户从各自高点回落的幅度。时间轴按采样顺序排列，支持暂停和倍速播放。

| 信号日评分与入选 | 模拟成交与费用 |
| --- | --- |
| [![候选池排名与各项分数](docs/screenshots/scores.png)](docs/screenshots/scores.png) | [![单只模拟标的的分批买入记录](docs/screenshots/fills.png)](docs/screenshots/fills.png) |

[查看手机宽度的回放页面](docs/screenshots/mobile.png)　·　[演示数据、计算规则和修改示例](demo/README.md)

## 演示包含什么

- **5 个交易日、105 个采样时点、3 个独立账户。** 每组起始资金为 100 万元虚拟资金。默认输入下共 119 笔模拟成交，含分批成交。
- **真实的代码路径。** 样例输入经过[组合选择](forward/strategy.py)、[模拟撮合](forward/execution.py)、[交易费用](ledger.py)和[临时 SQLite 账本](forward/journal.py)。结束时逐笔重放并清除临时账本。
- **固定的教学分数。** 演示沿用三个研究账户的名称，使用可检查的合成分数，没有调用 AI、训练模型或读取实时行情。完整的研究代码和实验说明见下方。

## 安装研究环境

需要修改研究代码时，先准备 **Python 3.12** 和网络，再运行上表的 `Install` 脚本。它会创建独立的 `.venv-research/`，安装 [requirements.txt](requirements.txt)，运行 `pip check`，然后打开演示。重复运行会复用该目录，不会改写已有的 `.venv/`。部分平台还需要系统运行库，详见 [环境说明](demo/README.md#研究环境)。

```sh
# macOS / Linux，在仓库根目录执行
.venv-research/bin/python quant.py status
```

```powershell
# Windows PowerShell
.\.venv-research\Scripts\python.exe -X utf8 quant.py status
```

刚下载的仓库显示部分数据「未生成」是正常的。行情库、训练权重、历史快照、个人账本、生成的本地报告和 Windows 分发包不随源码提供。安装依赖无法恢复过去时点的数据。完整研究和持续模拟请参阅[本机研究手册](LOCAL_GUIDE.md)及[模拟盘规则](FORWARD.md)。

## 研究模块

| 想研究的问题 | 代码 | 方法与限制 |
| --- | --- | --- |
| 资金和量价信息是否有增量价值 | [flow](flow/) · [p0](p0/) · [p0lab](p0lab/) | [资金行为](FLOW.md) · [因子验证](P0.md) · [成本与选股](P0LAB.md) |
| 怎样验证 Alpha 和样本外表现 | [alpha](alpha/) · [backtest.py](backtest.py) | [Alpha 实验](ALPHA.md) · [回测口径](METHODOLOGY.md) |
| 不同行情下如何调整仓位和行业 | [regime](regime/) · [rotation](rotation/) · [adapt](adapt/) | [市场周期](CYCLE.md) · [行业轮动](PHASE4.md) · [适应性](ADAPT.md) |
| 如何处理公告、评测业绩预期 | [disclosures](disclosures/) · [surprise](surprise/) · [quality](quality/) | [公告分析](PHASE5.md) · [质量验证](QUALITY.md) |
| 如何检查模拟委托和持仓 | [forward](forward/) · [ledger.py](ledger.py) | [模拟盘](FORWARD.md) · [系统复核](SYSTEM_REVIEW.md) |

## 验证与贡献

建议用 Python 3.12。下列检查仅使用标准库、样例数据和临时目录。

```sh
python3 -B -S -m demo --check
python3 -B -S -m unittest -q test_demo test_forward_execution test_forward_quotes test_forward_watch
```

欢迎通过 [Issues](https://github.com/wxxhaoshuai/ashare-quant/issues) 反馈问题。请附上系统版本、复现步骤和脱敏后的报错信息。提交策略修改时，请说明数据日期、交易成本和验证区间。不要上传密钥、个人账本或无权分发的数据。

[版本管理](VERSIONING.md)　·　[MIT License](LICENSE)　·　第三方依赖和数据各自适用原有的许可或使用条款。
