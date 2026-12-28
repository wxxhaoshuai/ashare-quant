# 四期操作说明

先打开 [行业轮动](reports/rotation.html) 或 [本地公告阅读](reports/notices.html)。两个页面都可离线使用，只有打开公告原件链接需要联网。页面使用本地生成的快照，不会自动刷新或发送交易指令。

## 先看三个地方

1. 在行业页选一个完整周，点某个行业。详情显示近 20 个交易日的中位涨跌、此前 40 个交易日的表现，以及站在 60 日均线上方的股票数。展开“多行业排名变化图”可以比较 13、26 或 52 周，点击格子回看对应周。看最近一周时可打开同行业公告样例。
2. 点“看回测”切换强势股、AI 价量和三种成本条件。对照 8 年年化、两年达标次数、回撤范围。向下看 4 个互不重叠的固定起点，再看 73 个滚动起点，能发现表现是否集中在某一段行情。
3. 在公告页点“查看金额差异示例”。对照 PDF 与模型的数字，查看盈亏方向和原因所在的页码。只有两种读法都得到原文支持，系统才标记“金额一致”。这项标记不构成交易信号。

## 常用操作

在项目目录运行以下命令。查看缓存报告、验证和重新回测均不需要连接 5090。

~~~sh
# 在量化项目的根目录执行
.venv/bin/python -s quant.py rotation inspect
.venv/bin/python -s quant.py rotation inspect --date 2020-06-05
.venv/bin/python -s quant.py rotation status
.venv/bin/python -s quant.py notices status
~~~

单份添加使用巨潮资讯官方 PDF 直链。下例是已经运行过的舍得酒业公告。重复执行会复用本地文件和回执。替换引号中的链接就可以读另一份公告，支持形如 `https://static.cninfo.com.cn/finalpage/YYYY-MM-DD/十位编号.PDF` 的直接地址。

~~~sh
.venv/bin/python -s quant.py notices add --url 'https://static.cninfo.com.cn/finalpage/2025-01-24/1222419073.PDF'
~~~

该命令需要从当前 Mac 以 SSH 别名 `gpu5090` 免交互连接现有机器，且已核验服务器主机密钥。运行成功后重新打开或刷新 `reports/notices.html`。固定样例请用 `notices infer` 复用。`notices add` 会联网下载新 PDF，首次分析会连接本地 GPU。相同编号、内容冲突或校验失败时不会覆盖原件。也可直接用官方原文链接人工复核。

### 行业更新与验证

~~~sh
.venv/bin/python -s quant.py rotation report
.venv/bin/python -s quant.py rotation verify
.venv/bin/python -s quant.py rotation replay
.venv/bin/python -s quant.py notices report
.venv/bin/python -s quant.py notices verify
.venv/bin/python -s quant.py verify
~~~

- `rotation report` 从已核验的本地快照更新行业页。`rotation verify` 复查行业、对照账户、金额、分钟风险和报告摘要。`rotation replay` 重新模拟 888 个账户并逐项比较。`rotation run` 用于首次建立本地登记和结果，已完成时读取现有结果。
- 如需手动采集新行情，可在沪深市场完成一个交易周且收盘数据齐备后，在上海时间 20 点前运行 `.venv/bin/python -s quant.py regime observe --fetch`。它沿用三期的双来源成分和时间校验，并刷新四期观察页。过期行业分类、缺失名单、未完成的一周不进入新排名。当前行业历史快照截至 2026 年 9 月 30 日，离快照超过 100 天后必须补齐行业分类。没有设置定时任务。
- 本地已有关键高低点的 5 分钟回执。`rotation bounds` 可离线重建该核对，`rotation minutes` 只用于需要重新获取缺失分钟行情的情形，会连接 BaoStock。
- `notices verify` 仅读缓存，验证 PDF、模型输入、权重文件清单摘要、原始输出归档、评估结果和报告。它不会重新跑 GPU。离线复核只能核对本机档案之间的一致性，无法代替服务器身份认证或独立审计。

### 5090 与本地推理

已使用现有的 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)，BF16 权重，文本方式输入。该机已有适配的 Python 环境和模型文件，未安装系统服务。每次只加载一个工作进程，用完退出。实测峰值预留 9,184 MiB，约 8.97 GiB。它是 PyTorch 分配器的统计，不包含整机其他进程和驱动开销。程序要求加载前至少空闲 15,872 MiB，单进程分配器限制 11,264 MiB，显存紧张时停止。可见空闲量及 GPU 任务会随时变化。

| 项目 | 当前值 |
|---|---|
| 本地连接 | `gpu5090`，SSH 标准输入输出，严格检查已登记主机密钥 |
| 执行环境 | `~/projects/scond_deploy_20261031/env/bin/python` |
| 模型目录 | `~/projects/scond_deploy_20261031/models/Qwen3-VL-4B-Instruct` |
| 工作程序 | `~/ashare_quant_announcements/v1/worker-<内容摘要>.py`，两种提示分别保留 |
| 模型输入 | 公开文档编号、规范化公告文字或候选原句。没有账户、持仓、评估标签或交易权限 |
| 保存位置 | 原文和凭据在 `data/disclosures/`，回执在 `artifacts/disclosures/`，输出在 `reports/` |

仅在复制到相同环境且缺少固定样例时，才需要联网读取样例并安装缺失工作程序。`--deploy` 不下载模型，不会创建端口或修改已有模型。缓存已齐时优先复用已核验的回执。

~~~sh
.venv/bin/python -s quant.py notices fetch
.venv/bin/python -s quant.py notices infer --deploy
~~~

若中断，已保存的批次可复用。`notices select` 可以补跑第二种读法。更换模型、提示、程序或行情版本时需要另存实验和回执，避免与旧结果混用。

## 研究口径

- 2017 至 2024 年为已看过的开发数据。2025 年起的完整周只显示相对强弱，不计入回测。过去一期已经查看过其中一部分，不能称作新的盲测。
- 只比较当时沪深 300 成分中的合格股票。行业按信号日前最近的季度快照划分。它不能证明所有历史行业信息当时已经公开。按行业计算两个相邻且不重叠的收益中位数及均线上方股票占比，在合格行业间分别打分，权重为 40%、40%、20%。少于 5 只的行业不参与排名。近 20 日正收益和行业排名靠前都不代表下一周会涨。
- 每只股票的原排名占 70%，同行强度占 30%。计算某只股票的同行强度时剔除自身。未入围行业给 0.5 中性分。周收盘产生信号，下一交易日开盘模拟执行。保留原策略高点回撤保护，未叠加三期市场环境控仓，未传入任何公告。
- 资金假设为 100 万元。滚动账户期末至少翻倍且开收盘最大回撤不超过 25% 才计为达标，开盘前和扣费后均计入风险。连续账户不使用翻倍退出。73 个两年窗口相互重叠。强势股加轮动的 15 个达标窗口最多可选出 1 个互不重叠的窗口，不能按 15 次独立成功理解。
- 5 分钟核对仅用于收窄连续账户回撤范围。2021-02-18 高点的持仓符合日线核对条件，后续三个候选低点的数据有冲突，保留更保守的上界。日内最高和最低价可能不同步，上界不能当作实际发生的回撤。
- 30 份固定公告由 16 份首批、8 份扩展、6 份新公司组成。新公司在读取规则和提示固定后测量，名单和标签单独存档。固定样例中的 24 份普通预告有 17 份归母金额按数值排序后正确，其中 15 份原始顺序也正确。另一次选行与方向核对通过 15 份。两种输出及原文都一致的有 13 份。6 家新公司有 3 份通过全部核对。样本量小且经挑选，不能由此外推准确率。
- 另加的公告单独显示。新文件的正文切分保留数字中的千位逗号，并支持归母净利润后直接接金额的明确句式，不追改固定评估成绩。更正文件始终留给人工，重复或修正涉及的同公司同报告期预告会冻结。
- 当前只支持有文字层的公告，最多读取前四页及 6,500 个字符，金额核对限首页。预告的估计值与年报实现值不同。来源链接日期和本机下载时间都不能证明首次公开时刻，因此所有记录隔离于选股、模拟和交易。未覆盖的扫描件、歧义数字、无证据的原因和版本冲突都需人工查阅。

## 原始结果

[行业周排名](reports/rotation_weeks.csv) · [行业实际模拟仓位](reports/rotation_weights.csv) · [888 个账户](reports/rotation_accounts.csv) · [行业报告](reports/rotation.md) · [公告核对表](reports/notices.csv) · [公告记录和模型信息](reports/notices.json) · [逐份原文及结论](reports/notices.md)

原件示例见 [中国国航业绩预亏公告](https://static.cninfo.com.cn/finalpage/2025-01-18/1222365748.PDF#page=1) 和 [舍得酒业业绩预减公告](https://static.cninfo.com.cn/finalpage/2025-01-24/1222419073.PDF#page=1)。前者展示量级误读，后者展示新增文件如何按行业查看。
