'use strict';
const preview = /*PREVIEW*/null;
const localURL = /*LOCAL_URL*/null;
const $ = id => document.getElementById(id);
const colors = {price:'#2371a7',combined:'#007861',defensive:'#aa7625',index:'#71808a'};
const source = k => ({tencent:'腾讯',sina:'新浪',quotes:'盘后快照',signal:'周收盘'}[k]||k||'—');
const mood = k => ({stress:'压力',weak:'偏弱',mixed:'震荡',rise:'上行',fall:'下行',trend:'趋势',strong:'偏强',neutral:'中性',recovery:'恢复',bull:'强势',bear:'弱势'}[k]||k);
const esc = x => String(x??'—').replace(/[&<>"']/g, t=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[t]));
const formatters = [0,1,2].map(d=>new Intl.NumberFormat('zh-CN',{minimumFractionDigits:d,maximumFractionDigits:d}));
const num = (x,d=0) => Number.isFinite(x)? formatters[d].format(x):'—';
const cash = (n,d=2) => Number.isFinite(n)?num(n/100,d):'—';
const pct = (v,sign=false,d=2) => Number.isFinite(v)?(sign&&v>0?'+':'')+num(v*100,d)+'%':'—';
const paint = n => n>0?'gain':n<0?'loss':'';
const tag = (v,c='') => `<span class="pill ${c}">${esc(v)}</span>`;
const mark = v => `<span class="${paint(v)}">${pct(v,true)}</span>`;
const show = (id,v)=>{$(id).textContent=v;};
const html = (id,v)=>{$(id).innerHTML=v;};
const when = t => t?t.slice(0,19).replace('T',' '):'—';
const tm = t => t?.length>=19?t.slice(11,19):'—';
const md = d => d?d.slice(5,10).replace('-','/'): '—';
const dayName = d => '周'+'日一二三四五六'[new Date(d+'T12:00:00+08:00').getUTCDay()];
const delay = (a,b) => a&&b?Math.floor((Date.parse(a)-Date.parse(b))/1000):Infinity;
const sum = (items,fn) => items.reduce((total,x)=>total+fn(x),0);
const metric = (title,v,note='')=>`<div class="metric"><small>${esc(title)}</small><strong>${esc(v)}</strong><small>${esc(note)}</small></div>`;
const line = (title,v,c='')=>`<div class="check"><span>${esc(title)}</span><strong class="${c}">${esc(v)}</strong></div>`;
const blank = (title,note='')=>`<div class="empty"><b>${esc(title)}</b>${esc(note)}</div>`;
const table = (headers,rows)=>rows.length?`<div class="tablebox" tabindex="0"><table><thead><tr>${headers.map(c=>`<th scope="col">${esc(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`:blank('当前没有符合条件的记录','可以试试其他名称或筛选条件。');
const dl = k => preview?'forward_'+k+'.csv':'/export/'+k+'.csv';
const more = (k,title)=>`<a class="btn" href="${dl(k)}" download>${esc(title)} ↓</a>`;
const BENCH='sh.000300';
let v={},s,p,m,arm,tab='orders',curve='samples',detailCode=null,busy=false,online=false,lastSync=0,controlling=false;
const arms=()=>s.policy.profiles;
const selected=()=>s.books[arm];
const inSession=()=>['am','pm'].includes(m.phase);
const stampDay=()=>m.now.slice(0,10);
const cutoff=()=>s.session+'T'+s.policy.match_until;
const targets=k=>s.books[k].targets;
const targetCount=(k,code)=>targets(k).some(t=>t.code===code);
const name=c=>p.marks[c]?.name||(c===BENCH?'沪深 300':c);
const sector=c=>p.marks[c]?.industry?.replace(/^[A-Z]\d{2}/,'')||'—';
const symbol=c=>`<button type="button" class="symbol" data-code="${esc(c)}">${esc(name(c))}<small>${esc(c.slice(3))} · ${esc(sector(c))}</small></button>`;
const lookup=c=>[c,name(c),p.marks[c]?.industry].join(' ').toLowerCase().includes($('search').value.trim().toLowerCase());
const pending=o=>['open','partial'].includes(o.status);
const amount=k=>sum(s.books[k].orders.filter(o=>o.side==='buy'),o=>o.reference*o.requested);
const verified=()=>!!(online && !preview && m.service?.beat && delay(m.now,m.service.beat)<=30 && !m.service.stopped);
const liveQuote=(c,q)=>verified()&&inSession()&&q&&!s.bad[c]&&s.last_sample&&delay(m.now,q.stamp)>=0&&delay(m.now,q.stamp)<=s.policy.max_quote_age&&delay(m.now,s.last_sample)<=s.policy.max_quote_age;
function quote(c) {
  const q=s.seen[c];
  if(!q)return s.bad[c]?tag('待核','amber'):s.symbols.includes(c)?'待采样':'—';
  const state=liveQuote(c,q)?tm(q.stamp):md(q.stamp)+(s.daily_close===q.stamp.slice(0,10)&&tm(q.stamp)>='15:00:00'?' 收盘':' '+tm(q.stamp));
  return `${cash(q.last)} · ${mark(q.last/q.prev-1)}<small>${esc(source(q.source))} ${esc(state)}</small>`;
}
function checkStatus(){
  const before=m.now.slice(0,19)<s.session+'T09:30:00', ended=m.now.slice(0,19)>=cutoff();
  const orders=arms().flatMap(k=>s.books[k].orders);
  const left=orders.filter(pending).length, fills=sum(arms(),k=>s.books[k].fills);
  const seen=sum(orders,o=>o.filled?1:0);
  const fresh=liveQuote(BENCH,s.seen[BENCH]);
  const feedOk=s.benchmark_ok&&fresh;
  const today=stampDay()===s.session;
  const current=!!(s.last_sample&&s.last_sample.startsWith(stampDay())&&s.last_sample>=s.prepared_at);
  const warn=Object.keys(s.holds).length;
  const title=md(s.session)+' '+dayName(s.session);
  const conn=preview?'离线快照':!online?'连接中断':!verified()?'采样进程待核':s.paused?'已暂停撮合':inSession()?(feedOk?'行情接收中':'等待有效行情'):'服务运行中';
  show('conn',conn);
  $('conn').className='chip '+(preview?'amber':!verified()?'fail':s.paused||(inSession()&&!feedOk)?'amber':'good');
  show('clock',when(m.now).slice(5)+'  北京');
  $('switch').hidden=!!preview;
  $('switch').disabled=controlling||!online||!v.token;
  $('switch').className='btn '+(s.paused?'primary':'');
  show('switch',s.paused?'恢复撮合':'暂停撮合');
  $('go').hidden=!preview;
  $('go').href=localURL;
  let banner='';
  if(preview)banner='这是 '+when(m.now)+' 保存的离线快照，不会接收报价。请打开「启动模拟盘.command」，再进入本机服务。';
  else if(!online)banner='无法连接本机服务。下方为最后一次读取的记录，界面将重试。请检查终端是否运行。';
  else if(!verified())banner='行情采样进程未响应。请检查模拟盘终端，当前页面不能确认行情是否可用。';
  else if(s.paused)banner='模拟撮合已暂停。报价和估值仍会记录，恢复时不会补单，原截止时间不变。';
  else if(warn)banner='有 '+warn+' 只持仓需要核对前收价或公司行为。受影响账户停止新增买入，请查看运行检查。';
  else if(s.first_session<=stampDay() && s.confirmed.day<stampDay() && m.phase==='after' && tm(m.now)>'15:10:00')banner='今日收盘核验尚未完成，请保留终端。若错过收盘，可手动打开「补核收盘.command」。';
  else if(s.confirmed.day<s.session && stampDay()>s.session)banner='尚未确认本轮首日收盘。请双击「补核收盘.command」核对错过的日线，系统不会事后补单。';
  else if(inSession()&&m.service?.issue)banner=m.service.issue+'。只处理通过核验的报价，可到运行检查查看详情。';
  if(m.fixture)banner='隔离测试 · 合成报价与虚拟成交，仅用于校验页面。'+banner;
  show('notice',banner);
  $('notice').hidden=!banner;
  show('phase',m.phase_label+'  ·  '+(preview?'静态记录':s.paused?'已暂停':m.fixture?'合成报价':'仅模拟'));
  show('window',title+'  09:30 – 10:00');
  let headline,explain;
  if(before){
    headline=title+' 09:30  开始模拟';
    explain='已锁定 '+orders.length+' 笔模拟委托。请保持本机服务运行、电脑唤醒并联网。收到连续两次有效报价后，才会尝试成交。';
  }else if(s.paused){
    headline='模拟撮合已暂停';explain='恢复后从新报价重新观察，已经到期的委托不会顺延。';
  }else if(!ended){
    headline=!left?'开盘委托已处理':feedOk?'正在模拟开盘成交':'等待有效的开盘报价';
    explain=seen+' 笔委托已有成交，'+left+' 笔尚未完成。10:00 未完成部分到期，之后继续跟踪持仓。';
  }else{
    headline=s.daily_close===stampDay()?'当日收盘已核对':inSession()?'跟踪持仓与指数':m.phase==='after'?'等待收盘核对':m.phase==='break'?'午间暂停采样':'本轮撮合已结束';
    explain=(seen?seen+' 笔委托有成交。':'本轮没有模拟成交。')+'到期部分不补单。'+(today?'后续报价仅用于估值。':'下次调仓前需手动更新周计划。');
  }
  if(!preview&&verified()&&m.phase==='unknown'){headline='交易日历待核实';explain='已停止采样和模拟撮合，请先更新交易日历。';}
  if(!preview&&!verified()){headline='当前无法确认服务状态';explain='请检查终端中的模拟盘进程。未能接收行情的时段不会事后补单。';}
  show('headline',headline);show('explain',explain);
  const tape=(a,b)=>`<div><small>${esc(a)}</small><strong>${esc(b)}</strong></div>`;
  html('tape',tape('跟踪股票', (s.symbols.length-1)+' 只')+tape('累计模拟成交',fills+' 笔')+
       tape(current?'沪深 300 · '+(fresh?'当前':'上次'):'沪深 300 · '+md(s.signal),cash(current?s.last_index?.last:s.refs?.[BENCH]??p.details.index_close)));
  show('checkTitle',before?'开盘检查':'采样状态');
  const probe=v.probe,drill=v.drill,ts=m.service;
  html('checks',before?
    line('开盘计划',md(s.signal)+' 收盘后已锁定','ok')+
    line('双源与日线核对',probe?probe.aligned+' / '+probe.requested+' 一致':'未检查',probe?.complete?'ok':'warn')+
    line('合成报价演练',drill?.passed?drill.cases.length+' 类通过':'尚未演练',drill?.passed?'ok':'warn')+
    line('盘中报价',s.policy.poll_seconds+' 秒一轮 · 待开市'):
    line('最近接收',when(s.last_sample).slice(5)||'待采样')+
    line('本轮可用行情',current?s.usable+' / '+s.symbols.length:'待采样',current&&s.usable===s.symbols.length?'ok':'warn')+
    line('数据来源',Object.entries(ts?.sources||{}).map(([k,n])=>source(k)+' '+n).join(' · ')||'待接收')+
    line('最近完整收盘',s.confirmed.day+' · '+source(s.confirmed.source),warn?'warn':'ok'));
  show('principal','每组独立本金 '+cash(s.start,0)+' 元');
  show('goal','研究目标 · 2 年翻倍，最大回撤不超过 25%');
  show('footer','信号 '+s.signal+' · 模型 '+p.details.fit+' · 账本 #'+v.seq);
}

function renderAccounts(){
  const focused=document.activeElement?.dataset?.arm;
  html('accounts',arms().map(k=>{
    const b=s.books[k],hold=Object.keys(b.positions).length;
    const realized=b.equity/s.start-1;
    const metrics=v.measures.books[k];
    const daily=metrics.change==null?'等待首笔行情':md(s.day)+' 盈亏 '+(metrics.change>0?'+':'')+cash(metrics.change)+' 元';
    const before=m.now.slice(0,19)<s.session+'T09:30:00';
    const first=before&&s.session===s.first_session;
    const allocation=first?amount(k)/b.equity:b.market/b.equity;
    const dim=(label,val)=>`<div><small>${label}</small>${esc(val)}</div>`;
    const label=b.breached?'触及回撤线':!b.ready?'估值待核':k===arm?'查看中':k==='defensive'&&!p.details.index_above_ma120?'减半观察':'查看';
    const color=(!b.ready||b.breached)?'amber':arm===k?'good':'';
    return `<button type="button" data-arm="${k}" class="account" style="--arm:${colors[k]}" aria-pressed="${k===arm}">
      <div class="line"><h3>${esc(v.names[k])}</h3>${tag(label,color)}</div>
      <div class="line capital"><span class="big">${cash(b.equity)}</span><strong class="${paint(realized)}" title="累计收益率">${pct(realized,true)}</strong></div>
      <div class="ratio">权益（元） · ${b.ready?daily:'有未更新的持仓价格'}</div>
      <div class="dims">${dim('持仓',hold+' 只')}${dim('成交 / 委托',b.orders.filter(o=>o.filled).length+' / '+b.orders.length)}${dim('最大回撤',pct(b.max_dd))}</div>
      <div class="line ratio"><span>${first?'计划买入占比':'实际持仓占比'}</span><span>${pct(allocation,false,1)}</span></div>
      <div class="allocation"><i style="width:${Math.max(0,Math.min(100,allocation*100))}%"></i></div>
    </button>`;
  }).join(''));
  if(focused)document.querySelector('[data-arm="'+focused+'"]')?.focus({preventScroll:true});
}
function titles(title,note,foot,download) {
  show('deskTitle',title);
  show('note',note);
  show('footnote',foot||'');
  $('download').hidden=!download;
  if(download){$('download').href=dl(download);$('download').download='forward_'+download+'.csv';}
}
function options(){
  const entries={
    market:[['recent','按本组名次'],['up','涨幅从高到低'],['amount','按新增成交额'],['dual','量价与融资均强'],['hold','只看本组目标'],['bad','未通过核验']],
    orders:[['all','全部委托'],['pending','未完成'],['filled','有成交'],['expired','已到期'],['below','未下单']],
    stocks:[['rank','按本组名次'],['dual','量价与融资均强'],['pressure','量价偏强'],['funds','融资占比偏高'],['watch','盘中跟踪'],['hold','本组目标']],
  }[tab];
  $('search').hidden=!['orders','market','fills','stocks'].includes(tab);
  $('filter').hidden=!entries;
  if(entries)html('filter',entries.map(([k,label])=>`<option value="${k}">${label}</option>`).join(''));
  document.querySelectorAll('[data-tab]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.tab===tab)));
}
function orderView(){
  const b=selected(),o=b.orders,extra=targets(arm).filter(t=>!t.delta);
  const mode=$('filter').value;
  const rows=[];
  const codes=o.map(x=>x.code).concat(extra.map(t=>t.code));
  let financial=targets(arm).filter(t=>p.marks[t.code].industry.startsWith('J'));
  const sentence=arm==='combined'?'多因子按模型分数排序，单个细分行业限 4 只。金融大类共 '+financial.length+' 只。':
      arm==='defensive'?(p.details.index_above_ma120?'指数在 120 日均线上方。':'指数低于 120 日均线，低波组仓位上限减半。'):
      '仅用已冻结的量价模型排序。'+(extra.some(t=>t.below_lot)?'有 '+extra.filter(t=>t.below_lot).length+' 只预算不足最小买入量，保留现金。':'');
  titles(v.names[arm]+' · '+o.length+' 笔模拟委托',sentence+' 计划买入 '+cash(amount(arm),0)+' 元，按 '+md(s.signal)+' 收盘价估算，实际按盘口和数量限制撮合。','点证券名称查看评分和资金证据。买入以卖一价、卖出以买一价模拟，成交后另扣费用。导出包含三组已生成的委托。','orders');
  for(const c of codes){
    if(!lookup(c))continue;
    const x=o.find(z=>z.code===c),t=targets(arm).find(z=>z.code===c);
    if((mode==='pending'&&(!x||!pending(x)))||(mode==='filled'&&!x?.filled)||(mode==='expired'&&x?.status!=='expired')||(mode==='below'&&x))continue;
    const label=x?({open:'待撮合',partial:'部分成交',expired:'已到期',filled:'已完成'})[x.status]:'未下单';
    const side=x?(x.side==='buy'?'买入':'卖出'):'—';
    const reason=x?(s.paused&&pending(x)?'撮合暂停':x.reason):(t.band?'未超调仓带':t.below_lot?'预算不足最小买入量':t.target_fen===0?'风险限制':'仓位已符合目标');
    rows.push([symbol(c),t?.rank||'—',side,cash(x?.reference??t.reference),quote(c),num(x?.requested||0),
      num(x?.filled||0),x?.filled?cash(x.value/x.filled):'—',tag(label,x?.status==='filled'?'good':(!x||x.status==='expired')?'amber':''),
      `<div class="reason">${esc(reason)}</div>`]);
  }
  return table(['证券 / 行业','目标序','方向','参考价','行情 / 涨跌','委托股数','已成股数','均价','进度','原因'],rows);
}
function marketView(){
  const tickers=s.symbols.filter(c=>c!==BENCH),mode=$('filter').value;
  const fresh=c=>!!liveQuote(c,s.seen[c]);
  const last=c=>s.seen[c];
  const valid=c=>last(c)&&!s.bad[c];
  const change=c=>valid(c)?last(c).last/last(c).prev-1:-Infinity;
  const rank=c=>p.stocks[c]?.[arm+'_rank']??99999;
  const cols=tickers.filter(c=>lookup(c)&&
    (mode!=='dual'||p.stocks[c]?.both)&&(mode!=='hold'||targetCount(arm,c))&&(mode!=='bad'||s.bad[c]));
  cols.sort((a,b)=>(mode==='up'?change(b)-change(a):mode==='amount'?(v.deltas[b]?.amount??-1)-(v.deltas[a]?.amount??-1):0)||rank(a)-rank(b));
  const good=tickers.filter(valid), up=good.filter(c=>change(c)>0).length, down=good.filter(c=>change(c)<0).length;
  titles('盘中行情 · '+cols.length+' 只','本页跟踪目标、持仓和两项信号均强的股票。参考价取 '+s.signal+' 收盘，盘中涨跌按行情源前收价计算。数据源时间和本机接收时间可能不同。','新增成交额按同一数据源的两次相邻报价相减，切源、断线、重复或过期时留空。成交额有买卖双方参与，不能用来确认净流入。导出含沪深 300。','market');
  const top=`<div class="slab">${metric('本机最后一次采样',tm(s.last_sample),s.last_sample?.slice(0,10)||'等待开市')}${metric('实时有效 / 跟踪',tickers.filter(fresh).length+' / '+tickers.length,'休市时仅展示上次值')}${metric('上次有效上涨 / 下跌',good.length?up+' / '+down:'—','只统计跟踪股票')}${metric('本轮待核',Object.keys(s.bad).filter(c=>c!==BENCH).length+' 只','点击名称查看盘口')}</div>`;
  const rows=cols.map(c=>{
    const q=last(c),x=v.deltas[c],d=x?.delta;
    const state=s.bad[c]?tag('待核','amber'):fresh(c)?tag('有效','good'):q?tag('上次记录'):tag('待采样');
    const amount=x?num(x.amount/1e4,2)+'<small>'+x.seconds+' 秒</small>':'—';
    const tick=d==null?'—':`<span class="${paint(d)}">${d>0?'+':''}${cash(d)}</span>`;
    return [symbol(c),state,cash(p.marks[c]?.close),q?cash(q.last):'—',q?mark(q.last/q.prev-1):'—',q?.bid?cash(q.bid):'—',q?.ask?cash(q.ask):'—',amount,tick,q?num(q.amount/1e4,1):'—',q?esc(source(q.source))+'<small>'+md(q.stamp)+' '+tm(q.stamp)+'</small>':'—',s.bad[c]?esc(s.bad[c]):'—'];
  });
  return top+table(['证券 / 行业','状态','参考价','最新价','涨跌','买一','卖一','新增额（万）','相邻价差','累计额（万）','来源 / 时刻','异常原因'],rows);
}
function fillsView(){
  const b=selected(),items=Object.entries(b.positions).filter(([c])=>lookup(c));
  titles(v.names[arm]+' · 持仓明细','资金单位为元，收益已经扣除模拟交易成本。缺价时沿用上次估值并保留提醒。','最近 200 笔分批成交按记录时间倒序展示。导出成交和持仓包含所有账户。','positions');
  const list=items.map(([c,x])=>[symbol(c),num(x.qty),num(x.qty-x.locked),cash(x.cost/x.qty),cash(x.mark),
    cash(x.mark*x.qty),`<span class="${paint(x.mark*x.qty-x.cost)}">${cash(x.mark*x.qty-x.cost)}</span>`,
    mark(x.mark*x.qty/x.cost-1),b.blocked.includes(c)?tag('缺少报价','amber'):esc(when(x.mark_at))]);
  const trades=v.fills.filter(f=>f.arm===arm&&lookup(f.code)).map(f=>[symbol(f.code),
    esc(when(f.at)),tm(f.stamp)+' · '+esc(source(f.source)),f.side==='buy'?'买入':'卖出',num(f.qty),cash(f.price),cash(f.gross),cash(f.cost),cash(f.cash)]);
  return `<div class="slab">${metric('可用现金',cash(b.cash))}${metric('持仓市值',cash(b.market))}${metric('累计费用与滑点',cash(b.fees))}${metric('已实现盈亏',cash(b.realized))}</div>`+
    (list.length?table(['证券','持有股数','可卖','含费成本','最近估值','市值','浮盈','浮盈率','估值时点'],list):blank('暂无匹配持仓',b.fills?'请检查搜索条件或成交明细。':'尚未模拟成交，资金仍在现金账户。'))+
    `<div class="line section"><h3>成交明细 · 累计 ${b.fills} 笔</h3>${more('fills','导出成交')}</div>`+
    (trades.length?table(['证券','本机记录时间','行情时间 / 来源','方向','股数','单价','金额','交易成本','剩余现金'],trades):blank('暂无匹配成交','试运行中的合成报价和测试成交不会进入本账本。'));
}
const label=(x,a='偏强',b='偏弱')=>x===1?tag(a,'good'):x===-1?tag(b):x===0?tag('不一致'):tag('资料不足','amber');
const balance=r=>r.balance_alert?tag('待核对','amber'):label(r.balance_state,'持续增加','持续减少');
function stocksView(){
  const z=p.credit,d=p.details,mode=$('filter').value;
  const valid=Object.values(p.stocks);
  const shift=valid.filter(r=>r.both&&r.balance_alert).length;
  const cols=valid.filter(r=>lookup(r.code)&&({dual:r.both,pressure:r.label===1,funds:r.financing===1,watch:s.symbols.includes(r.code),hold:targetCount(arm,r.code),rank:true})[mode]).sort((a,b)=>a[arm+'_rank']-b[arm+'_rank']);
  titles('资金与评分 · '+cols.length+' 只',s.signal+' 收盘后选股。'+(z.available?'融资买入占比截至 '+z.last+'，只用于观察。两项均强的 '+z.both+' 只中，有 '+shift+' 只余额待核，无法据此确认资金净流入。':'本周未使用融资资料。')+' 盘中只更新跟踪清单的行情。','分数是股票池中的相对排名，100 表示本组排名第一。点击证券名称可查看模型依据。融资标签 1 为偏高，−1 为偏低，0 为方向不一致，2 为资料不足。','stocks');
  const top=`<div class="slab">${metric('量价持续偏强',d.strong+' 只',d.eligible+' 只可评分')}${metric('融资占比持续偏高',z.available?z.high+' 只':'未核实',z.covered+' 只资料完整')}${metric('两项均偏强',z.available?z.both+' 只':'—','剔除差异日再核验')}${metric('市场环境',mood(d.regime),'站上 60 日线 '+pct(d.breadth,false,1))}</div>`;
  const rows=cols.map(r=>[symbol(r.code),r[arm+'_rank']+(targetCount(arm,r.code)?' '+tag('目标','good'):''),quote(r.code),
    num(r.price_score,1),num(r.combined_score,1),num(r.defensive_score,1),label(r.label),pct(r.buy_share),label(r.financing,'偏高','偏低'),balance(r)]);
  return top+table(['证券 / 行业',v.names[arm]+'名次','盘中行情','量价分','多因子分','低波分','量价','融资买入占比','四段检验','融资余额'],rows);
}

function navView(){
  const b=selected(),ref=s.first_benchmark?.last;
  const base=s.start,daily=curve==='daily';
  const seriesByArm=daily?Object.fromEntries(arms().map(k=>[k,(s.closes||[]).map(d=>[d.day,d.books[k].equity,d.index,1])])):v.nav;
  const pts=seriesByArm[arm]||[];
  titles(daily?'日结 · '+pts.length+' 个交易日':'权益变化 · 最近 '+pts.length+' 次采样','账户收益从初始本金起算。沪深 300 价格指数从第一次收到的有效报价起算，不含分红。缺价或长时间停止采样时曲线断开。','最大回撤按有效报价更新，报价间隔内的实际波动可能更大。目标为两年期末净值达到两倍且最大回撤不超过 25%。',daily?'daily':'nav');
  const toggle=`<div class="chart-controls"><button class="btn ${daily?'':'primary'}" data-curve="samples">盘中采样</button><button class="btn ${daily?'primary':''}" data-curve="daily">每日收盘</button></div>`;
  const closeRows=daily&&pts.length?table(['收盘日','权益（元）','当日盈亏','当日收益','费用','成交笔数','沪深 300','实际记录时间','来源'],[...s.closes].reverse().map(d=>{
    const x=d.books[arm];
    return [d.day,cash(x.equity),cash(x.change),mark(x.return),cash(x.fees),x.fills,cash(d.index),esc(when(d.received)),esc(source(d.source))];
  })):'';
  const top=toggle+`<div class="slab">${metric('本组累计收益',pct(b.equity/base-1,true),b.ready?'已扣费用':'部分持仓未更新')}${metric('沪深 300',ref?pct(s.last_index.last/ref-1,true):'待开市',ref?'起点 '+when(s.first_benchmark.stamp):'等待首个有效点位')}${metric('最大回撤',pct(b.max_dd),b.breached?'已触及 25%，停止加仓':'从已观察的最高权益计算')}${metric('目标权益（元）',cash(2*base,0),'起算 '+s.first_session)}</div>`;
  if(pts.length<2||!ref) return top+closeRows+blank(daily?'等待完整日结记录':'等待实测数据','至少收到两个有效点位及有效基准后才绘图。演练和历史回测不计入实测收益。');
  const series=[...arms(),'index'].map(k=>({name:v.names[k]||'沪深 300',k,values:k==='index'?pts.map(q=>q[2]?q[2]/ref-1:null):seriesByArm[k].map(q=>q[3]?q[1]/base-1:null)}));
  const values=series.flatMap(a=>a.values).filter(Number.isFinite);
  const low=Math.min(0,...values),high=Math.max(0,...values),gap=Math.max((high-low)*.15,.00015);
  const lo=low-gap,hi=high+gap;
  const w=Math.max(300,Math.floor($('data').getBoundingClientRect().width)||800),h=w<600?240:310;
  const X=i=>64+i*(w-80)/(pts.length-1),Y=y=>20+(hi-y)*(h-58)/(hi-lo);
  let svg='';
  for(let i=0;i<=4;i++){
    const y=lo+(hi-lo)*i/4;
    svg+=`<line x1="62" y1="${Y(y)}" x2="${w-14}" y2="${Y(y)}" stroke="#e3ebeb"/><text x="54" text-anchor="end" y="${Y(y)+4}">${pct(y)}</text>`;
  }
  for(const i of (w<520||pts.length===2?[0,pts.length-1]:[0,Math.floor((pts.length-1)/2),pts.length-1])){
    svg+=`<text x="${X(i)}" y="${h-9}" text-anchor="${i===0?'start':i===pts.length-1?'end':'middle'}">${esc(daily?pts[i][0]:md(pts[i][0])+' '+tm(pts[i][0]))}</text>`;
  }
  let legend='';
  for(const a of series){
    let path='',previous=null,last=null;
    a.values.forEach((y,i)=>{
      if(y==null){previous=null;return;}
      const move=previous===null||(!daily&&delay(pts[i][0],pts[i-1][0])>s.policy.max_quote_gap);
      path+=(move?'M':'L')+X(i).toFixed(1)+' '+Y(y).toFixed(2)+' ';
      previous=i;last=i;
    });
    const color=colors[a.k];
    legend+=`<span class="legend" style="--color:${color}">${esc(a.name)} ${pct(a.values.at(-1),true)}</span>`;
    if(path)svg+=`<path d="${path}" stroke="${color}" ${a.k==='index'?'stroke-dasharray="5 4"':''}/><circle cx="${X(last)}" cy="${Y(a.values[last])}" r="3" fill="${color}"/>`;
  }
  return top+`<div class="labelrow">${legend}</div><svg role="img" aria-label="各组和沪深 300 累计收益率，按采样顺序排列" class="chart" viewBox="0 0 ${w} ${h}">${svg}</svg>`+closeRows;
}
function healthView(){
  const t=m.service,d=p.details,z=p.credit,dr=v.drill,r=v.probe;
  titles('数据与运行记录','周末测试只验证已收盘的行情和模拟逻辑。盘中要看本机接收时间、来源时间和有效数量。','导出包含每次行情采样和操作的时间及校验摘要。交易与持仓明细在「持仓与成交」中导出。','events');
  const rows=v.events.map(([seq,at,kind])=>[esc(v.ops[kind]),esc(when(at)),'#'+seq]);
  const errors=Object.entries({...s.holds,...s.bad}).map(([c,reason])=>[c===BENCH?'沪深 300':symbol(c),esc(c),esc(reason)]);
  const signals=Object.entries(s.seen).filter(([c])=>!s.bad[c]);
  const ages=signals.map(([,q])=>delay(s.last_sample,q.stamp)).filter(Number.isFinite).sort((a,b)=>a-b);
  const profile=arms().map(k=>`<div class="copy"><b>${esc(v.names[k])}</b>　${k==='combined'?'181 项输入，融合估值、量价资金线索、行业和市场环境。融资数据只作旁路观察。':k==='price'?'158 项价量特征，作为多因子对照。':'低波动趋势。沪深 300 低于 120 日均线时，初始仓位上限从 98% 降至 49%。'}</div>`).join('');
  let text=`<div class="two"><div class="box"><h3>本机采样</h3>
    ${line('应用启动',t?when(t.started):'离线快照')}
    ${line('累计采样',s.samples+' 轮') }
    ${line('最后一次入账',when(s.last_sample))}
    ${line('报价来源时刻',v.range.length?tm(v.range[0])+' 至 '+tm(v.range[1]):'尚未采到')}
    ${line('本轮最迟报价',ages.length?'比接收早 '+ages.at(-1)+' 秒':'—')}
    ${line('本轮网络与记账',t?.duration_ms!=null?t.duration_ms+' 毫秒':'—')}
    ${line('下一次计划接收',t?.next_poll?when(t.next_poll):'等待连续竞价')}
    ${line('最近完整收盘',s.confirmed.day+' · '+source(s.confirmed.source))}
    ${s.reconciled?line('补核记录',s.reconciled.day+' 于 '+when(s.reconciled.received)):''}
  </div><div class="box"><h3>周计划与选股</h3>
    ${line('封存',when(s.prepared_at))}
    ${line('日线与名单',s.signal+' · '+p.daily.stocks+' 只')}
    ${line('模型冻结',d.fit)}
    ${line('市场状态',mood(d.regime)+' · 站上 60 日线 '+pct(d.breadth,false,1))}
    ${line('指数 / 120 日线',cash(d.index_close)+' / '+cash(d.index_ma120))}
    ${line('行业 / 估值',d.industry_day+' / '+d.value_date)}
    ${line('融资完整',z.available?z.covered+' / '+d.eligible+' · 截至 '+z.last:'未启用')}
    ${line('余额核对警报',z.available?z.blocked+' 只':'—',z.blocked?'warn':'')}
  </div></div>`;
  const open=v.measures.opening;
  text+=`<div class="times"><div class="line"><h3>${md(s.session)} 开盘记录</h3>${tag(open.rounds?open.rounds+' 轮':m.now.slice(0,19)>=cutoff()?'无记录':'待采样',open.rounds?'good':'')}</div>`;
  if(open.rounds){
    text+=`<p class="copy">首轮 ${tm(open.first)}，最近一轮 ${tm(open.last)}。首笔模拟成交 ${tm(open.first_fill)}。收到的有效快照占已采样请求 ${pct(open.ratio,false,1)}。其中 ${open.index_updates} 轮有新指数报价，${open.liquidity_rounds} 轮观察到可用成交增量，暂停 ${open.paused} 轮。</p>
      <p class="copy">有效快照延迟中位数 ${open.median??'—'} 秒，95% 不超过 ${open.p95??'—'} 秒。自 09:30 至最近一轮的最长间隔 ${open.longest_gap} 秒。腾讯 ${open.sources.tencent} 份，新浪 ${open.sources.sina} 份。未开机的时段不计入有效比例。</p>`;
  }else text+=m.now.slice(0,19)>=cutoff()?'<p class="copy">本轮错过模拟窗口，无法还原成交。</p>':'<p class="copy">尚未收到开盘时段内的报价。演练不计入统计。</p>';
  text+='</div>';
  if(t?.issue||s.problems.length||errors.length){
    text+=`<h3 class="section">本轮待核</h3><div class="copy">${[t?.issue,...s.problems].filter(Boolean).map(esc).join(' · ')}</div>`+
      (errors.length?table(['证券','代码','状态'],errors):'');
  }
  text+=`<h3 class="section">开盘前检查</h3><div class="two"><div class="box"><h3>上周收盘对照</h3>
    ${r?line('双源与日线一致',r.aligned+' / '+r.requested,r.complete?'ok':'warn')+
       Object.entries(r.sources).map(([k,a])=>line(source(k),a.aligned+' 份 · '+when(a.received_at))).join('')+
       `<p class="copy">比较 ${esc(r.day)} 的收盘数据。实际延迟以交易日接收为准。</p>`:'暂无连接核对记录'}
    </div><div class="box"><h3>隔离演练</h3>
    ${dr?line('合成成交复算',dr.checks.fills+' 笔 · 差 '+dr.checks.max_error_fen+' 分','ok')+
          `<p class="copy">${dr.cases.map(esc).join('、')}。演练数据未进入实测账户。</p>`:'尚未演练'}
    </div></div>`;
  text+=`<h3 class="section">最近操作</h3>`+table(['类型','北京时间','记录序号'],rows)+
        `<p class="copy">计划摘要</p><div class="digest">${esc(s.key)}</div><p class="copy">当前流水摘要</p><div class="digest">${esc(v.head)}</div>
        <h3 class="section">如何解读</h3>${profile}
        <div class="copy">每周最后交易日收盘后手动更新计划。盘中每 ${s.policy.poll_seconds} 秒读取一次跟踪清单，连续报价须在 ${s.policy.max_quote_age} 秒内且相隔不超过 ${s.policy.max_quote_gap} 秒。缺报价、涨停买入、跌停卖出或没有对手盘时放弃本次撮合。新浪的涨跌停价按常规规则估算。</div>
        <div class="copy">当天买入次日才能卖。每次成交独立计佣金与滑点，按可见盘口和新增成交量限制数量。分批计费可能高于真实券商，公开快照不能还原排队次序。遇到分红、送转或前收差异先暂停相关估值，需核对公司行为。</div>
        <div class="copy">首次触及 25% 回撤线就停止该组新增买入，下一次调仓尝试退出，仍可能继续亏损。模拟结果不保证未来收益。</div>`;
  return text;
}

function inspect(code){
  if(!code||!p.marks[code])return;
  const r=p.stocks[code],q=s.seen[code];
  detailCode=code;
  show('instrument',name(code)+' · '+code.slice(3));
  let content=`<div class="copy">${esc(sector(code))}　${esc(s.signal)} 收盘 ${cash(p.marks[code].close)} 元</div>`;
  const groups=arms().filter(k=>targetCount(k,code)).map(k=>v.names[k]);
  content+=`<div class="labelrow">${groups.length?groups.map(x=>tag(x+'目标','good')).join(''):tag('本周未纳入目标')}${s.symbols.includes(code)?tag('盘中跟踪'):''}</div>`;
  if(q){
    content+=`<div class="box"><h3>${liveQuote(code,q)?'最近有效报价':'上次采到的报价'}</h3>
      ${line('行情源',source(q.source)+' · '+when(q.stamp))}${line('价格 / 涨跌',cash(q.last)+' 元 · '+pct(q.last/q.prev-1,true))}
      ${line('买一 / 卖一',[q.bid,q.ask].map(x=>x?cash(x):'无').join(' / '))}
      ${line('可见买量 / 卖量',num(q.bid_size)+' / '+num(q.ask_size)+' 股')}
      ${line('成交额 / 20 日均额',pct(q.amount/p.marks[code].adv20))}
      ${line('涨跌停价',q.limit_estimated?'按普通股票规则估算':'源端提供并复核')}
      ${s.bad[code]?line('本轮异常',s.bad[code],'warn'):''}
      </div>`;
  }
  if(r){
    const parts={technical:'技术量价',pressure:'量价资金',value:'估值',sector:'行业',market:'市场环境'};
    const scale=Math.max(1e-9,...Object.keys(parts).map(k=>Math.abs(r['rel_part_'+k]||0)));
    const bars=Object.entries(parts).map(([key,label])=>{
      const x=r['rel_part_'+key]||0,width=Math.abs(x)/scale*50;
      const left=x<0?50-width:50;
      return `<div class="barline"><span>${label}</span><div class="bar"><i style="background:${x>=0?'#22745e':'#b7833c'};left:${left}%;width:${width}%"></i></div><span>${x>0?'+':''}${x.toFixed(5)}</span></div>`;
    }).join('');
    content+=`<div class="slab">${arms().map(k=>metric(v.names[k],'第 '+r[k+'_rank']+' 名',num(r[k+'_score'],1)+' 分')).join('')}</div>
      <h3>哪些因素影响多因子排名</h3><div class="copy">相对同日股票池均值，向右为加分，向左为减分。显示的是模型原始分值的贡献，不能当作预计涨幅。</div>
      ${bars}
      <h3 class="section">有没有持续买入迹象</h3>
      <div class="box">
        <div class="check"><span>量价状态</span>${label(r.label)}</div>
        ${line('20 日融资买入占比',pct(r.buy_share))}
        ${line('高于同期中位数',r.high_blocks==null?'资料不足':num(r.high_blocks)+' / 4 段')}
        <div class="check"><span>去差异日后</span>${label(r.sensitivity,'占比偏高','占比偏低')}</div>
        <div class="check"><span>融资余额</span>${balance(r)}</div>
      </div>
      <div class="copy">融资数据截至 ${esc(p.credit.last)}。分四段比较，至少三段偏高且最后一段、全期都偏高才标记。成交活跃不代表资金净流入。${r.balance_alert?'该股余额核对有差异，不能判断是否持续增加。':''}</div>`;
  }
  html('details',content);
  if(!$('inspector').open)$('inspector').showModal();
}
function desk(keep=false){
  const boxes=Array.from(document.querySelectorAll('#data .tablebox'));
  const scroll=keep?boxes.map(b=>[b.scrollLeft,b.scrollTop]):[];
  const focused=keep?document.activeElement?.dataset?.code:null;
  html('data',({orders:orderView,market:marketView,fills:fillsView,nav:navView,stocks:stocksView,health:healthView})[tab]());
  document.querySelectorAll('#data .tablebox').forEach((b,i)=>{if(scroll[i])b.scrollTo(...scroll[i]);});
  if(focused)Array.from(document.querySelectorAll('#data .symbol')).find(n=>n.dataset.code===focused)?.focus({preventScroll:true});
}
function nav(which,focus=false){
  tab=which;
  $('search').value='';
  options();
  desk();
  if(focus)$('tabs').scrollIntoView({block:'start',behavior:'auto'});
}
function toast(message){
  show('toast',message);
  $('toast').hidden=!message;
}
function merge(incoming){
  const staleBefore=m&&s?liveQuote(BENCH,s.seen[BENCH]):false;
  const changed=incoming.state||m?.phase!==incoming.meta.phase||m?.service?.issue!==incoming.meta.service?.issue;
  const newPlan=!!incoming.plan;
  v={...v,...incoming};m=v.meta;s=v.state;p=v.plan;
  if(!s||!p)throw new Error('未收到完整计划');
  if(!arm||!arms().includes(arm))arm=arms().includes('combined')?'combined':arms()[0];
  $('loading').hidden=true;$('ready').hidden=false;
  checkStatus();
  if(newPlan)options();
  if(changed||tab==='health'||!!staleBefore!==!!liveQuote(BENCH,s.seen[BENCH])){
    renderAccounts();desk(!newPlan);
    if($('inspector').open){
      if(!p.marks[detailCode])$('inspector').close();
      else inspect(detailCode);
    }
  }
}
async function sync(force=false){
  if(preview||busy)return;
  busy=true;
  try{
    const route=force||!v.head?'/api/status':'/api/status?head='+v.head+'&key='+s.key;
    const response=await fetch(route,{cache:'no-store',signal:AbortSignal.timeout(6000)});
    if(!response.ok)throw new Error('本机账本不可用');
    const data=await response.json();
    online=true;lastSync=Date.now();
    merge(data);
    if(!controlling)toast('');
  }catch(err){
    online=false;
    if(s){checkStatus();desk(true);}
    else show('loading','连接本机模拟盘失败。请检查终端，页面将自动重试。');
    if(!(err instanceof TypeError)&&err.name!=='TimeoutError')toast(err.message);
  }finally{
    busy=false;
  }
}
$('switch').addEventListener('click',async()=>{
  if(preview||controlling||!online)return;
  controlling=true;$('switch').disabled=true;
  try{
    const result=await fetch('/api/'+(s.paused?'resume':'pause'),{method:'POST',
      headers:{'X-Paper-Token':v.token,'X-Paper-Plan':s.key},signal:AbortSignal.timeout(6000)});
    if(!result.ok)throw new Error('操作未被接受，刷新后重试。');
    await sync(true);
  }catch{toast('未能确认操作，请查看账本状态再试。');}
  finally{controlling=false;$('switch').disabled=!online;}
});
$('search').addEventListener('input',()=>desk());
$('filter').addEventListener('change',()=>desk());
$('close').addEventListener('click',()=>$('inspector').close());
$('inspector').addEventListener('close',()=>{detailCode=null;});
document.addEventListener('click',e=>{
  const b=e.target.closest('button');
  if(!b||!s)return;
  const a=b.dataset;
  if(a.arm){arm=a.arm;renderAccounts();desk();}
  if(a.tab)nav(a.tab);
  if(a.curve){curve=a.curve;desk();}
  if(a.nav)nav(a.nav,true);
  if(a.code)inspect(a.code);
});
window.addEventListener('resize',()=>{if(s&&tab==='nav')desk();});
if(preview)merge(preview);
else{
  sync(true);
  setInterval(()=>{if(!controlling)sync(!online||Date.now()-lastSync>30000);},3000);
  document.addEventListener('visibilitychange',()=>{if(!document.hidden)sync(true);});
}
