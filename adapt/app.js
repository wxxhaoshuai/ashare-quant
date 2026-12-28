'use strict';
(()=>{
const D=DATA,$=id=>document.getElementById(id),q=(sel)=>[...document.querySelectorAll(sel)];
const names=D.names, orders=D.order, states=D.states, fees=D.modes;
const colors={rise:'#209b74',mixed:'#9aafb0',repair:'#438ac5',fall:'#cd9650',stress:'#bf634e'};
const desc={
  equal:'四类选股信号各占 25%，没有额外的行情仓位限制。',flat:'保持等权选股，股票仓位最高 80%。',
  mix:'按行情改变四种选股信号的占比，只保留账户回撤控制。',scale:'固定等权选股，随行情调整股票仓位上限。',
  route:'本次主方案，同时改变选股信号占比和股票仓位上限。',pool:'根据各类信号以往的排序能力学习配比，合并所有行情。',
  conditional:'同类行情的历史表现参与学习，观察少时偏向全局均值。',smart:'参考同类行情学习信号配比，同时调整股票仓位上限。',
  price:'只用原 AI 量价分数选股。',combined:'原 AI 模型综合量价、资金、基本面、行业和市场信息。',
  leader:'按动量、距高点和下行波动选 20 只股票。早期强势集中版只选 10 只。',defensive:'以低波动和中期动量选股，使用与其他组相同的账户回撤预算。'
};
const defs={
 rise:'指数在 120 日均线上，20 日上涨，至少 60% 合格股站上 60 日线。',
 mixed:'没有触发其他条件，指数趋势和多数股票走势可能不一致。',
 repair:'原为震荡或压力，指数仍在 120 日线下，20 日转涨且广度达到 40%。',
 fall:'指数在 120 日均线下，20 日下跌，站上 60 日线的比例至多 40%。',
 stress:'距 60 日收盘高点回落至少 10%，或 20 日跌至少 5% 且年化波动至少 30%。先判压力，再检查修复。'
};
const pages=['returns','week','goal','audit'];
const order=['equal','mix','scale','route','pool','conditional','smart','flat','price','combined','leader','defensive'];
let state={tab:'returns',arm:D.primary,mode:'standard',sample:'recent',i:D.calendar.length-1,g:24};
let plot=null;
const fmt=(n,k=2)=>Number(n).toLocaleString('zh-CN',{minimumFractionDigits:k,maximumFractionDigits:k});
const pct=(n,k=2)=>fmt(n*100,k)+'%', signed=(n,k=2)=>(n>0?'+':'')+pct(n,k);
const pp=(n,k=2)=>(n>0?'+':'')+fmt(n*100,k),swan=(n,k=2)=>(n>0?'+':'')+fmt(n/1e6,k);
const color=n=>n>0?'pos':n<0?'neg':'';
const cash=n=>fmt(n/1e6)+' 万', metric=n=>`<span class="${color(n)}">${signed(n)}</span>`;
const table=(fields,rows)=>`<div class="scroll"><table><thead><tr>${fields.map(x=>'<th scope="col">'+x+'</th>').join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
const row=(cells,chosen=false)=>`<tr class="${chosen?'sel':''}">${cells.map(x=>'<td>'+x+'</td>').join('')}</tr>`;
const btn=k=>`<button class="link" data-arm="${k}">${names[k]}</button>`;
const tag=k=>`<span class="tag" style="--color:${colors[k]}">${states[k]}</span>`;
const box=(a,b,c='',cls='')=>`<div><span>${a}</span><strong class="${cls}">${b}</strong><small>${c}</small></div>`;
const filter=(r,s=state.sample,k=state.arm,m=state.mode)=>r.arm===k&&r.scenario===m&&r.sample===s;
const acc=(k=state.arm,s=state.sample,m=state.mode)=>D.accounts.find(a=>filter(a,s,k,m));
const block=(k=state.arm,m=state.mode)=>D.blocks[k+'_'+m];
const trial=()=>D.summary.windows[state.arm][state.mode];
const active=(selector,attr,val)=>q(selector).forEach(b=>b.setAttribute('aria-pressed',b.dataset[attr]===val?'true':'false'));
const calendar=D.calendar;
const option=(k,v)=>`<option value="${k}">${v}</option>`;
$('arm').innerHTML=[['行情规则',['route','mix','scale']],['按历史学习',['pool','conditional','smart']],['固定对照',['equal','flat',...D.experts]]].map(([label,ids])=>`<optgroup label="${label}">${ids.map(k=>option(k,names[k])).join('')}</optgroup>`).join('');
$('mode').innerHTML=['standard','double','prefunded'].map(k=>option(k,fees[k])).join('');
$('weekDate').innerHTML=calendar.map((d,i)=>option(i,d.signal+(d.sample==='snapshot'?' · 观察':''))).reverse().join('');
$('dots').innerHTML=D.stateKeys.map(k=>`<span><i style="background:${colors[k]}"></i>${states[k]}</span>`).join('');
function lookup(day) {return calendar.findIndex(d=>d.signal===day)}
function readHash(){
 const [tab,k,m,s,extra]=location.hash.slice(1).split('/');
 if(!pages.includes(tab))return;
 state.tab=tab;
 if(orders.includes(k))state.arm=k;
 if(Object.hasOwn(fees,m))state.mode=m;
 if(['recent','dev'].includes(s))state.sample=s;
 if(tab==='week'&&lookup(extra)!==-1)state.i=lookup(extra);
 if(tab==='goal'){const i=block().goals.findIndex(a=>a.key===extra);if(i>=0)state.g=i}
}
function save(){
 const a=state;
 const arg=a.tab==='week'?calendar[a.i].signal:a.tab==='goal'?block().goals[a.g].key:'';
 const hash='#'+[a.tab,a.arm,a.mode,a.sample,arg].join('/');
 if(location.hash!==hash)history.replaceState(null,'',hash);
}
function navigate(next,scroll=false){
 state={...state,...next};
 save(); render();
 if(scroll)$('tabs').scrollIntoView({block:'start'});
}
function render(){
 const {arm,mode,tab,sample}=state;
 $('arm').value=arm;$('mode').value=mode;
 $('epoch').hidden=tab!=='returns';
 active('[data-sample]','sample',sample);
 active('[data-tab]','tab',tab);
 pages.forEach(k=>$(k).hidden=k!==tab);
 if(tab==='returns')overview();
 if(tab==='week')week();
 if(tab==='goal')goals();
 if(tab==='audit')audit();
}
function overview(){
 const {arm:k,sample:s,mode:m}=state;
 const a=acc(), base=acc('equal'),delta=a.total-base.total;
 $('stamp').textContent=a.first+' 至 '+a.last;
 $('heading').textContent=names[k]+' · 连续账户';
 $('headline').textContent=desc[k];
 $('kpi').innerHTML=box('扣费后累计收益',signed(a.total),'期末 '+cash(a.end_fen)+'元',color(a.total))+
  box('开收盘最大回撤',pct(a.open_dd),'盘中保守上界 '+pct(a.upper),a.open_dd>.25?'neg':'')+
  box('与固定等权之差',pp(delta)+'<i> 个百分点</i>', '等权 '+signed(base.total),color(delta))+
  box('平均股票仓位',pct(a.average_weight,1),'按每日收盘计算')+
  box('交易成本',fmt(a.cost_fen/1e6)+'<i> 万元</i>',fmt(a.fills,0)+' 笔成交');
 const keys=['equal','mix','scale','route'];
 if(!keys.includes(k))keys.push(k);
 $('list').innerHTML='<div class="rowChoice"><span>方法</span><span>净收益</span><span>回撤</span></div>'+keys.map(j=>{
    const r=acc(j);return `<button class="rowChoice" data-arm="${j}" aria-pressed="${j===k}"><span>${names[j]}</span>${metric(r.total)}<span>${pct(r.open_dd)}</span></button>`
 }).join('');
 const x=acc('mix'),y=acc('route');
 $('delta').textContent=`在换风格的基础上再调仓位，累计收益${y.total>=x.total?'多':'少'} ${fmt(Math.abs(y.total-x.total)*100)} 个百分点，回撤${y.open_dd>x.open_dd?'增加':'减少'} ${fmt(Math.abs(y.open_dd-x.open_dd)*100)} 个百分点。`;
 const pieces=D.regimes.filter(r=>filter(r));
 $('states').innerHTML=table(['执行时行情','区间数','净赚区间','平均区间收益','相对等权差值¹','分段净盈亏','平均实际仓位','仓位上限生效'],D.stateKeys.map(z=>{
  const v=pieces.find(t=>t.state===z);
  return row([`<button data-regime="${z}" class="link">${tag(z)} ↗</button>`,v.count,v.win,metric(v.avg),`<span class="${color(v.vs_equal_avg)}">${pp(v.vs_equal_avg,3)}</span>`,swan(v.net_fen)+' 万',pct(v.actual,1),v.limited+' 次']);
 }));
 $('regNote').textContent='¹ 按相同区间平均，相差单位为百分点。净盈亏按元相加，平均仓位用各调仓日收盘。区间常跨假期，过去行情标签不预测下一期方向。';
 const years=D.annual.filter(r=>filter(r));const eq=D.annual.filter(r=>filter(r,s,'equal'));
 $('years').innerHTML=table(['年份','本组收益','固定等权','差值 · 百分点','股价损益','净分红','费用','年末权益'],years.map((r,i)=>row([r.year+(r.year==='2026'?' 至 12/11':''),metric(r.total),metric(eq[i].total),pp(r.total-eq[i].total),swan(r.price_fen)+' 万',swan(r.dividend_fen)+' 万',cash(r.cost_fen),cash(r.end_fen)])));
 $('full').innerHTML=table(['方法','累计净收益','复合年化','开收盘回撤','盘中保守上界','交易成本','平均仓位','两年达标'],order.map(j=>{
   const t=acc(j);
   return row([btn(j),metric(t.total),signed(t.cagr),pct(t.open_dd),`<span class="${t.upper>.25?'neg':''}">${pct(t.upper)}</span>`,cash(t.cost_fen),pct(t.average_weight,1),s==='dev'?`<button class="link" data-target="${j}">${t.hits}/73 ↗</button>`:'未满两年'],j===k)
 }))+'<p class="hint">含开盘回撤按开盘扣费前后和收盘估值。盘中上界假设股票同时触及各自极值，是保守压力估计。当账户回撤加深，各组都会按同一规则降低股票仓位上限。</p>';
 draw();
}


function draw(){
 if(state.tab!=='returns')return;
 const {arm:k,sample:s,mode:m}=state;
 const chart=$('chart'),g=D.lines[s],N=g.dates.length,last=N-1;
 const W=Math.max(238,chart.clientWidth),H=chart.clientHeight,top=12,L=W<420?31:39,R=W-7,B=H-41;
 const mid=k==='equal'?'price':'equal';
 const series=[{c:'#0c715b',name:names[k],values:g.arms[k][m]},{c:'#506fa9',name:names[mid],values:g.arms[mid][m]},{c:'#ac7d3b',name:'沪深 300 全收益',values:g.bench}];
 $('legend').innerHTML=series.map(a=>`<span><b style="background:${a.c}"></b>${a.name}</span>`).join('');
 const vals=series.flatMap(a=>a.values).map(v=>v/1e6);
 const min=Math.min(...vals),max=Math.max(...vals);
 const step=[2,5,10,20,25,30,40,50,100,200,500].find(d=>d>=(max-min)/4.5);
 const low=Math.max(0,Math.floor(min/step)*step),high=Math.ceil(max/step)*step;
 const xx=i=>L+(R-L)*i/last,yy=v=>B-(B-top)*(v-low)/(high-low);
 let grid='';
 for(let v=low;v<=high;v+=step)grid+=`<path d="M${L} ${yy(v)}H${R}" stroke="${v===100?'#a4b7ad':'#e6ede8'}" stroke-dasharray="${v===100?'5 3':'0'}"/><text x="${L-6}" y="${yy(v)+4}" text-anchor="end">${v}</text>`;
 const labelN=Math.max(2,Math.min(7,Math.floor(W/92)));
 for(let i=0;i<=labelN;i++){
  const j=Math.round(last*i/labelN),label=(i===0?g.dates[1]:g.dates[j]).slice(0,7);
  grid+=`<text x="${xx(j)}" y="${H-4}" text-anchor="${i===0?'start':i===labelN?'end':'middle'}">${label}</text>`
 }
 const dates=new Map(g.dates.map((d,i)=>[d,i]));
 const lookup=new Array(N).fill(null);
 for(const [idx,event] of block().events.entries()){
  if(!dates.has(event[0]))continue;
  const lo=dates.get(event[0]),hi=event[2]==='close'?N:dates.get(event[1]);
  lookup.fill(idx,lo,hi);
  grid+=`<rect x="${xx(lo)}" y="${B+8}" width="${Math.max(.5,xx(Math.min(hi,last))-xx(lo)+.22)}" height="8" rx=".4" fill="${colors[calendar[idx].state]}"/>`;
 }
 const line=a=>a.values.map((v,j)=>(j?'L':'M')+xx(j).toFixed(2)+' '+yy(v/1e6).toFixed(2)).join('');
 chart.setAttribute('viewBox',`0 0 ${W} ${H}`);
 chart.innerHTML=grid+[...series].reverse().map(a=>`<path class="series" d="${line(a)}" fill="none" stroke="${a.c}" opacity="${a===series[0]?1:.83}" stroke-width="${a===series[0]?2.15:1.4}" stroke-linejoin="round"/>`).join('')+'<g id="marker"></g>';
 plot={xx,yy,dates:g.dates,last,series,lookup,L,R,top,B,current:last};
 $('plot').setAttribute('aria-valuemax',last);
 $('plot').setAttribute('aria-valuenow',last);
 $('plot').setAttribute('aria-valuetext',g.dates[last]+' '+cash(series[0].values[last])+'元');
 $('tip').hidden=true;
}
function show(i){
 if(!plot)return;
 const {xx,yy,dates,last,series,lookup,L,R,top,B}=plot;
 i=Math.max(0,Math.min(last,i));plot.current=i;
 const x=xx(i),week=lookup[i],info=week==null?'起始现金':states[calendar[week].state];
 $('marker').innerHTML=`<path d="M${x} ${top} V${B+17}" stroke="#355348" stroke-dasharray="3 2"/>`+series.map(a=>`<circle cx="${x}" cy="${yy(a.values[i]/1e6)}" r="3.8" fill="${a.c}" stroke="#fff" stroke-width="1.2"/>`).join('');
 const tip=$('tip');
 tip.innerHTML=`<b>${dates[i]}　·　${info}</b>`+series.map(a=>`<div><span>${a.name}</span><span>${cash(a.values[i])}</span></div>`).join('');
 tip.hidden=false;tip.style.left=Math.max(0,Math.min(R-tip.offsetWidth,x>(L+R)/2?x-tip.offsetWidth-10:x+10))+'px';
 $('plot').setAttribute('aria-valuenow',i);$('plot').setAttribute('aria-valuetext',tip.innerText);
}
function at(evt){const x=evt.clientX-$('plot').getBoundingClientRect().left;return Math.round((x-plot.L)/(plot.R-plot.L)*plot.last)}
function goWeek(i){if(i!=null)navigate({tab:'week',i},true)}
$('plot').onpointermove=e=>{if(plot)show(at(e))};
$('plot').onpointerleave=()=>{$('tip').hidden=true;if($('marker'))$('marker').innerHTML=''};
$('plot').onclick=e=>{if(plot)goWeek(plot.lookup[at(e)])};
$('plot').onkeydown=e=>{
 if(!plot)return;
 if(e.key==='Enter')goWeek(plot.lookup[plot.current]);
 if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){
   e.preventDefault();show(({ArrowLeft:plot.current-1,ArrowRight:plot.current+1,Home:0,End:plot.last})[e.key]);
 }
};
function week(){
 const {arm:k,i}=state,entry=calendar[i],scheme=D.schemes[k][i];
 const isLive=entry.sample==='snapshot',learning=['conditional','smart','pool'].includes(k);
 $('weekDate').value=i;$('prev').disabled=i===0;$('next').disabled=isLive;
 const info=learning?(!entry.active?'有效周少于 26 个，暂时等权。':`过去 ${entry.available} 个有效周，最晚结果到 ${entry.train_end}。${k==='pool'?'合并使用所有行情。':'其中 '+entry.matching+' 个同类周，同类样本少时更接近全局平均。'}`):'';
 const title=`<div class="stateBox"><div class="flex">${tag(entry.state)}<small>${entry.signal} 收盘</small></div>
 <div class="factBox">${[['距 120 日均线',signed(entry.gap)],['20 日涨跌',signed(entry.change)],['60 日线上占比',pct(entry.breadth)],['比 60 日高点低',pct(entry.drop)]].map(([a,b])=>`<div><small>${a}</small><b>${b}</b></div>`).join('')}</div>
 <p class="sub">20 日年化波动 ${pct(entry.vol)}。${defs[entry.state]}${entry.original!==entry.state?'原始分类为“'+states[entry.original]+'”。':''}</p></div>`;
 const weights=`<div class="factorBox"><div class="flex"><h3>${names[k]}的选股权重</h3><span class="pill">股票仓位上限 ${pct(scheme[0],0)}</span></div>
 ${D.experts.map((key,j)=>`<div class="weight"><span>${names[key]}</span><div><i style="width:${pct(scheme[j+1],5)}"></i></div><b>${pct(scheme[j+1],2)}</b></div>`).join('')}
 <p>${desc[k]} ${info}</p></div>`;
 let result='';
 if(isLive){
   result=`<div class="note warm"><strong>这次只有收盘观察，没有成交结果。</strong> 已记录 12 组各 20 只的名单，去重后 ${D.watchCount} 只。起点采用 2026 年 12 月 28 日的开盘参考价，预计 2027 年 1 月 5 日和 26 日收盘后可核对。只考察名单的等权毛收益。三个模拟账户没有切换到本研究。</div>`;
 }else{
   const vals=block().events[i];
   const z=Object.fromEntries(D.intervalCols.map((v,j)=>[v,vals[j]]));
   const same=block('equal').events[i][D.intervalCols.indexOf('net')];
   result=`<div class="note"><strong>${z.execute} 开盘至 ${z.until} ${z.ending_mark==='open'?'开盘前':'收盘'} · ${fees[state.mode]}</strong>　本期净盈亏 ${swan(z.net_fen)} 万元，固定等权同期收益 ${signed(same)}。</div>
    <div class="stats">${box('回撤预算上限',pct(z.budget,1),'按上一交易日收盘算')}${box('目标仓位',pct(z.exposure,1),'两种上限取小值')}${box('执行日收盘仓位',pct(z.actual,1),z.fills+' / '+z.requested+' 笔成交')}${box('区间净收益',signed(z.net),'交易成本 '+fmt(z.cost_fen/100)+' 元',color(z.net))}${box('相对等权差值',pp(z.net-same)+'<i> 个百分点</i>','相同持有区间',color(z.net-same))}</div>
    <p class="hint">开盘价变化、涨跌停、持仓缓冲、整手股数及可用现金都可能让实际仓位偏离目标。区间盈亏包含交易费用，不能按一周判断长期效果。</p>`;
 }
 $('weekView').innerHTML=`<div class="week-grid">${title}${weights}</div>${result}`;
 $('weights').innerHTML=table(['方法','AI 量价','AI 多因子','强势','低波','股票仓位上限'],order.map(a=>{
  const v=D.schemes[a][i];return row([btn(a),...v.slice(1).map(t=>pct(t,1)),pct(v[0],0)],a===k)
 }));
 $('definitions').innerHTML='<div class="def">'+D.stateKeys.map(z=>`<button data-regime="${z}" aria-pressed="${z===entry.state}">${tag(z)}<p>${defs[z]}</p><b>查看最近记录 ↗</b></button>`).join('')+'</div>';
}


function goals(){
 const {g,mode:m}=state,stats=trial(),z=block().goals,r=z[g];
 $('goalKpi').innerHTML=box('两年达标',stats.hits+'<i> / 73</i>','按期末权益与回撤')+
  box('亏损起点',stats.losses+'<i> / 73</i>','两年后少于 100 万')+
  box('中位数',signed(stats.median),'所有两年起点',color(stats.median))+
  box('最好一期',signed(stats.best.total),stats.best.key+' 开始')+
  box('保守上界也合格',stats.conservative_hits+'<i> / 73</i>','期末翻倍且上界 ≤25%');
 const months=new Map(z.map((e,i)=>[e.key,i]));
 let html='<span class="mon"></span>'+Array.from({length:12},(_,j)=>`<span class="mon">${j+1}月</span>`).join('');
 for(let yr=2017;yr<=2023;yr++){
    html+=`<span class="yr">${yr}</span>`;
    for(let j=1;j<=12;j++){
      const key=yr+'-'+String(j).padStart(2,'0'),idx=months.get(key);
      if(idx==null){html+='<span class="empty"></span>';continue}
      const a=z[idx],cls=a.qualified?'hit':a.total<0?'loss':'gain';
      html+=`<button class="${cls}" data-month="${idx}" aria-pressed="${idx===g}" title="${key} 起 · ${signed(a.total)}" aria-label="${key} 开始，收益 ${signed(a.total)}，${a.qualified?'达标':'未达标'}"><em>${j}月</em>${a.fixed?'<b>◆</b>':''}${signed(a.total,0)}</button>`;
    }
 }
 $('calendar').innerHTML='<div class="months">'+html+'</div>';
 const dollars=r.end_fen/1e6;
 const why=r.qualified?'已达标':r.end_fen<2e8?'还差 '+fmt(200-dollars)+' 万元':'回撤超限';
 $('trial').innerHTML=`<div class="box"><div class="flex"><div class="trialTitle">${r.first} 至 ${r.last}　·　${why}</div><span>${names[state.arm]}　/　${fees[m]}</span></div>
 <div>100 万元变成 <strong>${fmt(dollars)} 万元</strong>，净收益 ${signed(r.total)}，同期沪深 300 全收益 ${signed(r.bench)}。</div>
 <div class="meter"><i style="width:${Math.min(100,dollars/2)}%"></i><span style="left:50%"></span></div><div class="marklabels"><span>0</span><span>本金 100 万</span><span>目标 200 万</span></div>
 <p>含开盘回撤 ${pct(r.open_dd)}，盘中保守上界 ${pct(r.upper)}。${r.cash_goal?'已按规则尝试卖出，期末空仓现金达标。':'期末按现金、持仓市值与应收合计。'}</p></div>`;
 $('fixed').innerHTML=table(['起始月份','期末权益','累计收益','含开盘回撤','盘中上界','达标'],z.map((a,i)=>a.fixed?row([`<button class="link" data-jump="${i}">${a.key}</button>`,cash(a.end_fen),metric(a.total),pct(a.open_dd),pct(a.upper),a.qualified?'是':'否'],i===g):''));
 const cases=D.batches.filter(b=>b.scenario===m);
 $('prior').innerHTML=table(['历史研究','方法数','每组起点','达标总数','表现最好的单次起点','该次期末','中位数','亏损次数'],cases.map(b=>row([b.batch,b.arms,b.starts,b.hits,b.winner+' · '+b.key,cash(b.best_fen),metric(b.best_median),b.best_losses+' / '+b.starts])));
}
function audit(){
 const {arm:k,mode:m}=state;
 const report=D.summary,proof=report.ledger,labels=report.score_audit;
 const check=b=>b?'<span class="pos">通过</span>':'未通过';
 const gates=table(['适应方法','均盈利','开收盘风险','保守风险','胜指定对照','删最佳周','联合检验','四段目标'],D.methods.map(v=>{
  const f=report.gates[v];return row([btn(v),...['positive','risk_open','risk_envelope','beats','remove','confidence','fixed'].map(j=>check(f[j]))],k===v)
 }));
 const records=D.comparisons.filter(z=>z.arm===k);
 const pairs=records.length?table(['本组与谁比','时段','期末差额 · 万元','删去最佳相对周¹','最不利下界²'],records.map(z=>row([names[z.reference],z.sample==='dev'?'2017–24':'近期',swan(z[m]),signed(z.relative_without_best),pct(z.worst_lower,4)])))+'<p class="hint">¹ 固定显示标准费用，删去对自己最有利的相对周，比较其余周复合增长倍数之比减一。没有重跑交易。² 两种费用和所有重抽设置中，周对数收益差同时区间下界的最小值。下界不高于零时，不能排除没有优势。</p>':'<div class="note">这是对照方法。点击表中任一适应方法，查看它和指定对照的比较。</div>';
 $('checks').innerHTML=gates+'<p class="sub">稳定性要求前六项全部满足。另查四个不重叠的两年区间在三种情形中是否全部达标。切换执行情形只影响下面表格的期末差值。</p>'+pairs;
 const notes=[
  ['历史用过，结论有边界','2017–2024 用于长周期回放。2025 至 2026-12-11 重启资金，但这段历史也已用于先前研究。结果只能帮助形成假设，无法预测未来收益。'],
  ['先有信息，再有交易','周末收盘后决定，下一交易日开盘尝试交易。固定20只、每行业最多4只。原有持仓在前60名内优先保留。回撤预算取决于已出现的账户高点。过往行业、估值及公开历史数据有修订风险。'],
  ['学习避免提前看答案',`用下次开盘到第六个交易日开盘的五日涨跌验证排序。${fmt(labels.usable_labels,0)} 条有效，剔除端点受限等情况，单周至少覆盖 80%。仅用严格早于本周收盘日到期的最近156个有效周。未满26周就等权。按行情学习时，以26个全局平均作为补充。`],
  ['仓位与回撤分开看','上限约束目标金额，跳空、停牌、涨跌停等可能使实际仓位或回撤超过预期。回测包括佣金、过户费、印花税和冲击，标准情形可使用同轮卖出资金。静态观察不估成交。'],
  ['检查是否只是碰巧','每段将23组配对的标准与双倍费用共46列一起比较。按自然周重抽连续8、13、26周，3组种子各重复5,000次。要求同时95%下界都高于零。重抽没有增加独立行情，也没有校正过去研究的全部选择。'],
  ['核对到每一分',`两套核算共复查 ${fmt(proof.accounts,0)} 本账、${fmt(proof.days,0)} 个账户日、${fmt(proof.fills,0)} 笔模拟成交，金额最大差额 ${proof.max_money_error_fen} 分。回放一致只说明计算可复现。封存于 ${report.locked.slice(0,19).replace('T',' ')}，北京时间。`]
 ];
 $('notes').innerHTML=notes.map(([h,t])=>`<div><h3>${h}</h3><p>${t}</p></div>`).join('');
 $('downloads').innerHTML='<div class="download-grid">'+Object.entries(D.downloads).map(([id,label])=>`<a href="adapt_${id}.csv" download>${label}<span>↓</span></a>`).join('')+'</div>';
}
$('arm').onchange=e=>navigate({arm:e.target.value});
$('mode').onchange=e=>navigate({mode:e.target.value});
$('weekDate').onchange=e=>goWeek(Number(e.target.value));
$('prev').onclick=()=>goWeek(state.i-1);$('next').onclick=()=>goWeek(state.i+1);
$('latest').onclick=()=>goWeek(calendar.length-1);
for(const name of ['best','worst'])$(name).onclick=()=>navigate({g:block().goals.findIndex(z=>z.key===trial()[name].key)});
document.addEventListener('click',e=>{
 const el=e.target.closest('button');if(!el)return;
 const a=el.dataset;
 if(a.arm)navigate({arm:a.arm},el.classList.contains('link'));
 if(a.tab)navigate({tab:a.tab});
 if(a.sample)navigate({sample:a.sample});
 if(a.target)navigate({tab:'goal',arm:a.target},true);
 if(a.regime)goWeek(calendar.findLastIndex(t=>t.state===a.regime&&(state.tab!=='returns'||state.sample===t.sample)));
 if(a.month!==undefined){state.g=Number(a.month);save();goals();q('[data-month]')[state.g].focus({preventScroll:true})}
 if(a.jump!==undefined){navigate({g:Number(a.jump)});$('trial').scrollIntoView({block:'center'})}
});
window.addEventListener('hashchange',()=>{readHash();render()});
new ResizeObserver(()=>draw()).observe($('chart'));
readHash();render();
})();
