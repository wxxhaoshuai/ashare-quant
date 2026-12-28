'use strict';
const $ = (id) => document.getElementById(id);
const all = (sel) => Array.from(document.querySelectorAll(sel));
const esc = (value) =>
  String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
const fmt = (x, n = 2) =>
  x.toLocaleString('en-US', { minimumFractionDigits: n, maximumFractionDigits: n });
const cash = (x) => fmt(x / 100);
const pct = (x, sign = true) => (x > 0 && sign ? '+' : '') + fmt(x * 100) + '%';
const colored = (x, label) => `<b class="${x > 0 ? 'up' : x < 0 ? 'down' : ''}">${label}</b>`;
const val = (label, text) => `<div><small>${label}</small><strong>${text}</strong></div>`;
const data = window.ASHARE_DEMO;
if (!data?.synthetic || !data.frames?.length) throw Error('演示文件不完整');
const { frames, stocks, trades, accounts, capital, reference } = data;
const last = frames.length - 1;
const keys = ['combined', 'price', 'defensive'];
const colors = { combined: '#008775', price: '#4679e4', defensive: '#9565cc', index: '#8593a7' };
const series = [...keys, 'index'];
const titles = { overview: '策略回放', ledger: '持仓与成交', scores: '选股评分' };
const labels = { holdings: '持仓', trades: '成交', orders: '委托', scores: '评分' };
const names = (k) => accounts[k]?.name || '模拟基准';
const time = (t) => frames[t].at.slice(5).replace('T', ' ');
const days = [...new Set(frames.map((f) => f.at.slice(0, 10)))];
const start = days[0];
const ratios = {},
  drawdowns = {};
for (const k of series) {
  let peak = 1;
  ratios[k] = frames.map((f) =>
    k === 'index' ? f.benchmark / reference - 1 : f.books[k].equity / capital - 1,
  );
  drawdowns[k] = ratios[k].map((r) => {
    peak = Math.max(peak, 1 + r);
    return (1 + r) / peak - 1;
  });
}
let step = last,
  arm = 'combined',
  view = 'overview',
  tab = 'holdings',
  mode = 'return',
  timer = null;
let rows = [],
  headers = [],
  plot;
const held = () => frames[step].at.startsWith(start);
const current = () => frames[step].books[arm];
const orders = () => Object.entries(accounts[arm].targets);
const fills = () => trades.filter((f) => f.arm === arm && f.step <= step);
const pack = (id) =>
  `<button class="link" data-code="${id}">${esc(stocks[id].name)}</button><small>${id}</small>`;
function positions() {
  const book = {};
  for (const t of fills()) {
    const p = (book[t.code] ||= { qty: 0, cost: 0, fees: 0 });
    p.qty += t.qty;
    p.cost += t.price * t.qty + t.fees;
    p.fees += t.fees;
    p.value = p.qty * frames[step].quotes[t.code];
  }
  return book;
}
function spark(k) {
  const values = ratios[k].slice(0, step + 1);
  const low = Math.min(-0.001, ...values),
    high = Math.max(0.001, ...values);
  const line = values
    .map(
      (v, i) =>
        `${i === 0 ? 'M' : 'L'}${(105 * i) / Math.max(step, 1)} ${37 - ((v - low) / (high - low)) * 34}`,
    )
    .join(' ');
  return `<svg class="spark" viewBox="0 0 105 41" preserveAspectRatio="none" aria-hidden="true">
    <defs><linearGradient id="spark-${k}" x2="0" y2="1"><stop stop-color="${colors[k]}" stop-opacity=".21"/><stop offset="1" stop-color="${colors[k]}" stop-opacity="0"/></linearGradient></defs>
    <path d="${line} L105 41 H0 Z" fill="url(#spark-${k})"/>
    <path d="${line}" stroke="${colors[k]}" stroke-width="1.6" fill="none" stroke-linejoin="round"/></svg>`;
}
function cards() {
  for (const k of keys) {
    const b = frames[step].books[k],
      el = $('card-' + k);
    el.setAttribute('aria-pressed', arm === k);
    el.innerHTML = `<div class="account-title"><span><i></i>${names(k)}</span><small>${arm === k ? '当前账户' : ''}</small></div>
      <div class="number">${cash(b.equity)}</div>${spark(k)}
      <div class="foot">${colored(b.equity - capital, pct(ratios[k][step]))} 最大回撤 ${pct(-b.drawdown)}</div>`;
  }
}
function legend(i) {
  return series
    .map(
      (k) =>
        `<div class="key" style="--color:${colors[k]}"><i></i>${names(k)} <strong>${pct((mode === 'return' ? ratios : drawdowns)[k][i])}</strong></div>`,
    )
    .join('');
}
function chart() {
  if (view !== 'overview') return;
  $('tip').hidden = true;
  const svg = $('chart'),
    w = svg.clientWidth,
    h = svg.clientHeight;
  const left = 50,
    top = 12,
    bottom = h - 28,
    width = w - left - 10;
  const scale = mode === 'return' ? ratios : drawdowns;
  const samples = series.flatMap((k) => scale[k].slice(0, step + 1));
  const low = Math.min(-0.001, ...samples),
    high = Math.max(mode === 'dd' ? 0 : 0.001, ...samples);
  const gap =
    [0.0005, 0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find(
      (n) => (high - low) / n <= 5,
    ) || 1;
  const first = Math.floor(low / gap),
    final = Math.ceil(high / gap);
  const lo = first * gap,
    hi = final * gap;
  const x = (i) => left + (width * i) / last,
    y = (v) => bottom - ((bottom - top) * (v - lo)) / (hi - lo);
  plot = { x, y, left, width, scale };
  $('legend').innerHTML = legend(step);
  const layers = [];
  for (let i = first; i <= final; i++) {
    const v = gap * i;
    layers.push(`<text x="0" y="${y(v) + 4}" fill="#66798f">${fmt(v * 100, 2)}%</text>
      <path d="M${left} ${y(v)}h${width}" stroke="#e4ebf1" stroke-dasharray="3 3"/>`);
  }
  layers.push(`<path d="M${left} ${y(0)}h${width}" stroke="#bdcad8"/>`);
  for (const day of days) {
    const a = frames.findIndex((f) => f.at.startsWith(day)),
      n = frames.filter((f) => f.at.startsWith(day)).length;
    const mid = x(a + (n - 1) / 2);
    layers.push(
      `<text x="${mid}" y="${h - 6}" text-anchor="middle" fill="#5b7089">${day.slice(5).replace('-', '/')}</text>`,
    );
    if (a) layers.push(`<path d="M${x(a - 0.5)} ${top}V${bottom}" stroke="#eaf0f5"/>`);
  }
  const line = (k) =>
    scale[k]
      .slice(0, step + 1)
      .map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(2)},${y(v).toFixed(2)}`)
      .join('');
  layers.push(`<defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="${colors[arm]}" stop-opacity=".13"/><stop offset="1" stop-color="${colors[arm]}" stop-opacity=".005"/></linearGradient></defs>
    <path d="${line(arm)} V${bottom} H${left} Z" fill="url(#shade)"/>`);
  for (const k of [...series.filter((k) => k !== arm).reverse(), arm]) {
    layers.push(`<path d="${line(k)}" stroke="${colors[k]}" stroke-width="${k === arm ? 2.6 : 1.65}" stroke-linejoin="round" ${k === 'index' ? 'stroke-dasharray="5 4"' : ''} fill="none"/>
      <circle cx="${x(step)}" cy="${y(scale[k][step])}" r="${k === arm ? 4 : 3}" stroke="white" stroke-width="1.4" fill="${colors[k]}"/>`);
  }
  layers.push(`<path id="cursor" stroke="#688098" stroke-dasharray="3 3" opacity="0"/>`);
  svg.innerHTML = layers.join('');
}
const sectorColors = ['#008775', '#497de4', '#8e67ca', '#e49f47', '#37b3c8', '#ec7b76', '#dfe7ef'];
function allocation() {
  const sectors = {},
    b = current();
  for (const [id, p] of Object.entries(positions())) {
    const name = stocks[id].industry;
    sectors[name] = (sectors[name] || 0) + p.value;
  }
  const parts = Object.entries(sectors)
    .sort((a, b) => b[1] - a[1])
    .concat([['现金', b.cash]]);
  const slices = [];
  let from = 0;
  $('industries').innerHTML = parts
    .map(([name, v], i) => {
      const color = name === '现金' ? sectorColors[6] : sectorColors[i % 6],
        ratio = v / b.equity,
        to = from + ratio * 100;
      slices.push(`${color} ${from}% ${to}%`);
      from = to;
      return `<div class="item" style="--color:${color}"><i></i>${esc(name)}<b>${fmt(ratio * 100, 1)}%</b></div>`;
    })
    .join('');
  $('bookName').textContent = names(arm);
  $('weight').textContent = fmt((100 * b.market) / b.equity, 1) + '%';
  $('donut').style.background = `conic-gradient(${slices.join(',')})`;
  $('money').innerHTML = val('可用现金（元）', cash(b.cash)) + val('累计费用（元）', cash(b.fees));
}
function stats() {
  const b = current();
  const p = positions();
  const chosen = orders().map(([id]) => stocks[id]);
  $('stats').innerHTML =
    view === 'scores'
      ? val('候选标的', Object.keys(stocks).length + ' 只') +
        val('目标持仓', chosen.length + ' 只') +
        val('覆盖行业', new Set(chosen.map((s) => s.industry)).size + ' 个') +
        val('计划仓位上限', pct(accounts[arm].cap / capital, false))
      : val('持仓市值（元）', cash(b.market)) +
        val('可用现金（元）', cash(b.cash)) +
        val('当日锁仓（股）', fmt(b.locked, 0)) +
        val('累计成交', `${b.fills} 笔 · ${Object.keys(p).length} 只`);
}
function records() {
  const p = positions(),
    f = frames[step],
    b = current(),
    targets = accounts[arm].targets;
  const query = $('search').value.trim().toLowerCase();
  const match = (id) =>
    [id, stocks[id].name, stocks[id].industry].join(' ').toLowerCase().includes(query);
  const score = view === 'scores';
  const type = score ? 'scores' : tab;
  $('label').textContent = score ? '候选池排名' : view === 'overview' ? '账户明细' : '交易记录';
  $('tabs').hidden = score;
  all('[data-table]').forEach((el) => el.setAttribute('aria-pressed', el.dataset.table === tab));
  $('note').textContent = {
    scores:
      '信号日 ' +
      data.signal +
      ' · ' +
      {
        price: '量价分',
        combined: '量价 40% + 资金 40% + 稳健 20%',
        defensive: '量价 30% + 稳健 70%',
      }[arm] +
      '。每行业最多 4 只，单项分数均为教学样本。',
    holdings:
      view === 'overview'
        ? ''
        : held()
          ? '当日新买入的股份已锁定，下一交易日才可卖出。'
          : '上一交易日持仓已解锁。含费成本包含模拟佣金、过户费与滑点。',
    orders: '按信号日价格生成委托，收到两笔连续报价后尝试成交。未完成部分在首日 10:00 到期。',
    trades: '按时间倒序排列，金额单位为元。点击名称查看同一标的的分笔成交。',
  }[type];
  let display = [];
  rows = [];
  function add(id, values, rest = values) {
    if (!match(id)) return;
    rows.push([id, stocks[id].name, ...values]);
    display.push([pack(id), ...rest]);
  }
  if (type === 'holdings') {
    headers = [
      '行业',
      '持仓股数',
      '可卖股数',
      '含费成本 / 股',
      '最新价',
      '仓位',
      '浮动盈亏（元）',
      '收益率',
    ];
    for (const [id, o] of Object.entries(p).sort((a, b) => b[1].value - a[1].value)) {
      const profit = o.value - o.cost;
      const row = [
        esc(stocks[id].industry),
        o.qty,
        held() ? 0 : o.qty,
        cash(o.cost / o.qty),
        cash(f.quotes[id]),
        pct(o.value / b.equity, false),
        cash(profit),
        pct(profit / o.cost),
      ];
      add(id, row, [...row.slice(0, 6), colored(profit, row[6]), colored(profit, row[7])]);
    }
  } else if (type === 'trades') {
    headers = ['成交时间', '方向', '成交股数', '成交价', '成交额', '总费用'];
    for (const t of fills().reverse())
      add(t.code, [
        time(t.step),
        '买入',
        t.qty,
        cash(t.price),
        cash(t.qty * t.price),
        cash(t.fees),
      ]);
  } else if (type === 'orders') {
    headers = ['行业', '参考价', '委托股数', '成交股数', '未成交股数', '状态'];
    for (const [id, n] of orders()) {
      const qty = p[id]?.qty || 0;
      const state =
        n === qty ? '已完成' : f.at >= start + 'T10:00:00' ? '已到期' : qty ? '部分成交' : '待撮合';
      add(id, [esc(stocks[id].industry), cash(stocks[id].close), n, qty, n - qty, state]);
    }
  } else {
    headers = ['行业', '排名', '量价', '资金', '稳健', '账户得分', '入选情况'];
    const byScore = Object.keys(stocks).sort(
      (x, y) => stocks[y][arm] - stocks[x][arm] || x.localeCompare(y),
    );
    byScore.forEach((id, i) => {
      const s = stocks[id],
        bar = `<span class="score" style="--color:${colors[arm]}"><i style="width:${s[arm]}%"></i></span>`;
      const row = [
        esc(s.industry),
        i + 1,
        s.price,
        s.flow,
        s.stability,
        s[arm].toFixed(1),
        targets[id] ? '已入选' : '未入选',
      ];
      add(id, row, [
        ...row.slice(0, 5),
        bar + row[5],
        targets[id] ? '<b class="down">已入选</b>' : '未入选',
      ]);
    });
  }
  $('count').textContent = rows.length + ' 条';
  $('thead').innerHTML =
    '<tr>' + ['模拟标的', ...headers].map((x) => `<th scope="col">${x}</th>`).join('') + '</tr>';
  $('body').innerHTML =
    display.map((row) => '<tr>' + row.map((x) => `<td>${x}</td>`).join('') + '</tr>').join('') ||
    `<tr><td colspan="${headers.length + 1}">${query ? '没有匹配的记录，请修改搜索条件。' : '尚无成交，可将进度条移到首日 09:30:11 之后。'}</td></tr>`;
  $('exportLabel').textContent = view === 'overview' ? '净值' : labels[type];
}
function download() {
  const values =
    view === 'overview'
      ? [
          ['演示时间', ...keys.map((k) => names(k) + '净值'), '模拟基准净值'],
          ...frames
            .slice(0, step + 1)
            .map((f, i) => [f.at, ...series.map((k) => (1 + ratios[k][i]).toFixed(8))]),
        ]
      : [['编号', '名称', ...headers], ...rows];
  const cell = (v) => {
    let text = String(v);
    if (/^\s*[=+\-@\t\r]/.test(text) && !/^[-+]?[0-9,.]+%?$/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  };
  const a = document.createElement('a');
  const csv = values.map((r) => r.map(cell).join(',')).join('\r\n');
  const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  a.href = url;
  a.download = `demo-${arm}-${$('exportLabel').textContent}-${step}.csv`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function inspect(id) {
  pause();
  const s = stocks[id],
    t = fills().filter((x) => x.code === id),
    q = positions()[id];
  $('dialogTitle').textContent = `${s.name} · ${id}`;
  $('content').innerHTML =
    `<p>${esc(s.industry)} · ${names(arm)} · 得分 ${s[arm].toFixed(1)} 分<br>量价 ${s.price}　资金 ${s.flow}　稳健 ${s.stability}</p>
    <p>目标 ${accounts[arm].targets[id] || 0} 股　持有 ${q?.qty || 0} 股　可卖 ${held() ? 0 : q?.qty || 0} 股</p>
    <h3>模拟买入记录</h3>${!t.length ? '<p>该时点尚无成交。</p>' : `<div class="scroll"><table><thead><tr><th>时间</th><th>股数</th><th>单价</th><th>费用</th></tr></thead><tbody>${t.map((x) => `<tr><td>${time(x.step)}</td><td>${x.qty}</td><td>${cash(x.price)}</td><td>${cash(x.fees)}</td></tr>`).join('')}</tbody></table></div><p>含费成本 ${cash(q.cost)} 元，当前市值 ${cash(q.value)} 元。</p>`}`;
  $('modal').showModal();
}
function help() {
  pause();
  $('dialogTitle').textContent = '数据与规则';
  $('content').innerHTML =
    `<p>这是一段完全离线的教学回放。标的名称、信号分数、基准和行情均为虚构，账户由项目自身的选股、撮合与记账代码计算。演示没有训练 AI 模型，也不会下单。</p>
  <h3>怎样体验</h3><p>点击账户可以切换持仓。把进度条拖到起点，逐帧前进，查看第二次报价后出现的分批成交。首日买入份额在下一交易日解锁。横轴是采样序号，播放速度与真实时间无关。</p>
  <h3>怎样读图</h3><p>每组初始资金 ${cash(capital)} 元，收益以初始资金为基数，回撤相对截至该时点的最高权益计算。费用包括佣金、过户费和滑点。基准以信号日收盘为起点。持仓分布按账户总权益计算，含现金。</p>
  <p>三组账户使用不同的教学评分。${data.aboveMA ? '本例设定指数高于 120 日均线。' : '本例设定指数低于 120 日均线，低波动趋势组的初始仓位上限减半。'}选股评分页列出了公式。收益仅用于核对流程。</p>`;
  $('modal').showModal();
}
function render() {
  $('timeline').value = step;
  $('timeline').setAttribute('aria-valuetext', time(step));
  $('stamp').textContent = time(step);
  $('prev').disabled = step === 0;
  $('next').disabled = $('end').disabled = step === last;
  $('play').textContent = timer ? 'Ⅱ  暂停' : step === last ? '↻  重新播放' : '▶  播放';
  cards();
  if (view === 'overview') {
    chart();
    allocation();
  } else stats();
  records();
}
function pause() {
  clearInterval(timer);
  timer = null;
  $('play').textContent = step === last ? '↻  重新播放' : '▶  播放';
}
function seek(n) {
  pause();
  step = Math.min(last, Math.max(0, n));
  render();
}
function startPlaying() {
  if (step === last) step = 0;
  timer = setInterval(
    () => {
      if (++step >= last) pause();
      render();
    },
    600 / Number($('speed').value),
  );
  render();
}
function navigate(key) {
  view = key;
  tab = 'holdings';
  $('title').textContent = titles[key];
  $('summary').hidden = view !== 'overview';
  $('detail').hidden = view === 'overview';
  all('[data-view]').forEach((el) => {
    if (el.dataset.view === view) el.setAttribute('aria-current', 'page');
    else el.removeAttribute('aria-current');
  });
  $('search').value = '';
  render();
}
$('accounts').innerHTML = keys
  .map(
    (k) =>
      `<button id="card-${k}" class="account" data-arm="${k}" style="--color:${colors[k]}"></button>`,
  )
  .join('');
$('subtitle').textContent =
  `${start.replaceAll('-', '.')} – ${days.at(-1).slice(5).replace('-', '.')}　·　${days.length} 个交易日　·　合成行情，账户权益单位为元`;
$('timeline').max = last;
$('timeline').oninput = (e) => seek(Number(e.target.value));
$('play').onclick = () => (timer ? pause() : startPlaying());
$('prev').onclick = () => seek(step - 1);
$('next').onclick = () => seek(step + 1);
$('end').onclick = () => seek(last);
$('speed').onchange = () => {
  if (timer) {
    pause();
    startPlaying();
  }
};
$('search').oninput = records;
$('export').onclick = download;
$('help').onclick = $('info').onclick = help;
$('close').onclick = () => $('modal').close();
document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  const a = b.dataset;
  if (a.view) navigate(a.view);
  if (a.arm) {
    arm = a.arm;
    render();
  }
  if (a.mode) {
    mode = a.mode;
    document.querySelector('.trend h2').textContent = mode === 'return' ? '累计收益率' : '滚动回撤';
    all('[data-mode]').forEach((el) => el.setAttribute('aria-pressed', el === b));
    chart();
  }
  if (a.table) {
    tab = a.table;
    records();
  }
  if (a.code) inspect(a.code);
});
$('chart').onpointermove = (e) => {
  if (timer || !plot) return;
  const { left, width, x } = plot;
  const pos = e.clientX - $('chart').getBoundingClientRect().left;
  const i = Math.max(0, Math.min(step, Math.round((last * (pos - left)) / width)));
  const tip = $('tip');
  tip.innerHTML = `${time(i)}${legend(i)}`;
  tip.hidden = false;
  tip.style.left =
    Math.max(0, x(i) + (x(i) + tip.offsetWidth + 10 > width + left ? -tip.offsetWidth - 9 : 9)) +
    'px';
  $('cursor').setAttribute('d', `M${x(i)} 0v${$('chart').clientHeight - 25}`);
  $('cursor').setAttribute('opacity', '1');
};
$('chart').onpointerleave = () => {
  $('tip').hidden = true;
  $('cursor')?.setAttribute('opacity', '0');
};
window.addEventListener('resize', chart);
$('app').hidden = false;
navigate('overview');
$('error').hidden = true;
