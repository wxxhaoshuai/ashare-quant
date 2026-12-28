"""Explicit factor catalogue and fixed test conventions, independent of performance."""

from alpha import PLAN, daily, funding, panel, symbolic
from alpha.common import guard, read
from alpha.minute_factors import FACTORS


def hypotheses():
    cfg = read(PLAN)
    guard(
        {k: v["direction"] for k, v in FACTORS.items()} == cfg["micro_signs"],
        "分时方向变化",
    )
    guard(
        {k: v[-1] for k, v in funding.FUNDING.items()} == cfg["financing_signs"],
        "融资方向变化",
    )
    guard(
        cfg["search"] == symbolic.DEFAULTS
        and cfg["base"] + cfg["leaves"] == list(symbolic.BASE + symbolic.DAILY),
        "公式搜索协议变化",
    )
    return {
        "base": daily.registry(daily.BASE),
        "daily": daily.registry(daily.DAILY),
        "minute": FACTORS,
        "funding": daily.registry(funding.FUNDING),
    }


def lock(create=False):
    spec = {
        "hypotheses": hypotheses(),
        "symbolic_model": symbolic.VERSION,
        "daily_data": "信号当日及之前19个交易日，至少18日有效且每5日至少4日有效，仅使用有定义的比率。涨跌根据当日除权除息参考前收计算。",
        "funding_data": "滞后一个交易日。要求完整20日融资买入和正成交额，余额须连续21天，沪市单日融资余额变化减买入加偿还绝对值超100元则停用余额推断。深市余额为直接观察。",
        "validity": "截面至少100只，至少80%当周股票有因子值和端点。先在可打分股票中用百分位平均秩按预定方向划分上下20%，再核算其中有端点的平均收益。并列不拆分，两端各自至少80%端点有效。控制后相关要求同行至少3只且样本量仍达整周80%。分组差为未扣费统计。",
        "simultaneous": "对两段分别保留完整到期周历，按相同起点联合重抽所有因子，缺失周只在分母中扣除。纳入同段达覆盖且标准误非零的全部因子。用重抽均值相对原均值的标准化偏差取绝对值最大值，取95%分位数向上取整。标准误无效则拒绝。两段和三种块长必须同时通过。",
        "cost": "原量价和各组混合使用与六期相同的交易约束与费用，预留现金只作压力观察。对照组缺少新增因子不作混合选项。组合须每个来源在每个检验段至少80%周满足混合覆盖。",
        "kinds": {
            "base": "原有参照",
            "daily": "日线行为",
            "minute": "五分钟量价",
            "funding": "交易所融资",
            "genetic": "遗传组合",
        },
    }
    return panel.protocol(spec, create=create)


def catalog(result):
    families = dict(hypotheses(), genetic=symbolic.catalog(result))
    c = {
        k: dict(v, family=family)
        for family, items in families.items()
        for k, v in items.items()
    }
    guard(
        len(c) == 49 and all(i["direction"] in (-1, 1) for i in c.values()),
        "新增指标数量或方向不符",
    )
    return c
