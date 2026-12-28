'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const by=id=>document.getElementById(id),put=(id,v)=>{by(id).innerHTML=v};
const historyStudy=data.exchange;
const C=data.coverage, stocks=data.stocks, groups=data.groups, keys=Object.keys(groups), partKeys=Object.keys(data.parts);
const esc=x=>String(x??'').replace(/[&<>"']/g,t=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[t]));
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const f=(v,p=2)=>finite(v)?v.toFixed(p):'—', p=(v,n=2)=>finite(v)?f(v*100,n)+'%':'—';
const sign=(v,n=2)=>!finite(v)?'—':(v>0?'+':'')+f(v,n);
const pct=(v,n=2)=>finite(v)?sign(100*v,n)+'%':'—', pp=(v,n=2)=>finite(v)?sign(v*100,n)+' 个百分点':'—';
const num=x=>finite(x)?x.toLocaleString('zh-CN',{maximumFractionDigits:2}):'—';
const cash=x=>finite(x)?(x/100).toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2}):'—';
const safeC=(v,label)=>`<span class="${v>0?'up':v<0?'down':''}">${label}</span>`;
const strip=items=>items.map(([k,v,cap])=>`<div><span>${k}</span><b>${v}</b><span>${cap}</span></div>`).join('');
const head=values=>'<tr>'+values.map(v=>'<th scope="col">'+v+'</th>').join('')+'</tr>';
const cells=values=>values.map(v=>'<td>'+v+'</td>').join('');
const table=(labels,rows,cl='')=>`<div class="scroller gap ${cl}"><table class="compact"><thead>${head(labels)}</thead><tbody>${rows.map(values=>'<tr>'+cells(values)+'</tr>').join('')}</tbody></table></div>`;
const chip=(text,cl='')=>`<span class="chip ${cl}">${esc(text)}</span>`;
const states={rise:'偏强',mixed:'震荡',fall:'偏弱',stress:'急跌或深回撤'};
const pulseLabel=v=>({1:'持续偏强',0:'方向不一','-1':'持续偏弱',2:'数据不足'}[v]??'—');
const balance=v=>({1:'持续增加',0:'方向不一','-1':'持续减少',2:'无法判断'}[v]??'—');
const flowClass=v=>v===1?'good':v===-1?'alert':v===2?'warn':'';
const ratioLabel=v=>({1:'持续偏高',0:'方向不一','-1':'持续偏低',2:'数据不足'}[v]??'—');
const dots=values=>`<div class="meter" aria-label="${values.map(v=>v===1?'偏强':v===-1?'偏弱':v===0?'不一致':'缺失').join('，')}">${values.map(v=>`<i class="${v===1?'a':v===-1?'b':'c'}">${v===1?'+':v===-1?'−':v===0?'·':'?'}</i>`).join('')}</div>`;
const pulse=r=>[1,2,3,4].map(i=>r['p'+i]);
const groupPred={top20:r=>r.code_rank<=20,fundtop:r=>r.funded_rank<=20,both:r=>r.both,pressure:r=>r.label===1,credit:r=>r.financing===1,all:()=>true,opposite:r=>r.label===1&&r.financing===-1,weak:r=>r.label===-1,balance:r=>r.balance_state===1,alert:r=>r.balance_alert,removed:r=>r.leaving};
const codeText=r=>`<button class="flat" data-code="${esc(r.code)}">${esc(r.name)}<small>${esc(r.code.slice(-6))}${r.leaving?' · 调出':''}</small></button>`;
let view='', selected='', filtered=[], focusDay=null;
function tabs(next,keep=false){
  view=['flow','score','backtest','factors'].includes(next)||(next==='exchange'&&historyStudy)?next:'flow';
  by('exchange').hidden=view!=='exchange';
  const score=view==='score', explorer=score||view==='flow';
  for (const b of by('tabs').children)b.setAttribute('aria-pressed',String(b.dataset.view===view));
  by('explore').hidden=!explorer;by('research').hidden=view!=='backtest';by('library').hidden=view!=='factors';
  if(location.hash!=='#'+view)history.replaceState(null,'','#'+view);
  by('subtitle').textContent=({flow:`${C.signal} 周收盘 · 融资明细截至 ${C.last} · 仅使用当天已经结束的观察窗口`,exchange:'2025 年初至 2026-12-11 · 每周只使用前一交易日及更早的融资买入明细',score:'按未来 20 个交易日相对表现训练 · 在同一周的股票之间比较',backtest:'分别从 100 万元现金出发 · 两年期末翻倍 · 最大回撤不超过 25%',factors:'从 173 个历史输入，到本次 181 个模型输入 · 按名称或指标代码查找'})[view];
  if(explorer){
    if(!keep){by('query').value='';by('set').value=score?'all':'both';by('order').value=score?'score':'buy_share';selected=''}
    put('strip',strip(score?[
      ['综合模型','181 项',`本次树分裂用到 ${data.latest_used} 项`],['最新合格股',C.count+' 只','分数仅表示相对位置'],['当周市场',states[stocks[0].state],'市场状态参与模型判断'],['同行可比',stocks.filter(r=>r.peer!==null).length+' 只',stocks[0].ranked_industries+' 个行业参与排名']
      ]:[
      ['价格与成交量持续偏强',C.strong+' 只',`四段中至少三段偏强`],['融资买入占比持续偏高',C.high+' 只','按同期合格股票比较'],['两项同时满足',C.aligned+' 只','剔除异常日后仍符合'],['其中余额持续增加',C.higher+' 只',`${C.unconfirmed} 只暂时无法判定`]
    ]));
    put('takeaway',score?`<strong>综合分是组内排名，不能当成上涨概率。</strong> 本周采用 ${stocks[0].fit} 拟合的模型。${historyStudy?'可切换到融资修正分，查看引入交易所买入记录后的变化。最新财报同比单独展示。':'官方融资明细覆盖期较短，与最新财报同比均单独展示，不进入历史训练。'}`:`<strong>买入活跃，能说明持续净买入吗？</strong> 两项同时偏强的 ${C.aligned} 只中，${C.unconfirmed} 只余额核对异常，${C.balance_declining} 只余额持续下降，${C.balance_mixed} 只方向不一。现有记录不足以确认持续净买入。`);
    const roll=C.membership;
    put('roster',`按 ${C.signal} 的成分评分。${roll.effective} 调入、调出各 ${roll.out} 只。${score?'原综合前 20 名中有 '+roll.top20+' 只调出。':'两项同时偏强的 '+C.aligned+' 只中有 '+roll.overlap+' 只调出。'}新调入股票未评分。<a href="flow_membership.csv" download>查看调样名单</a>`);
    put('directoryTitle',score?'综合评分与排名':'哪些股票同时出现两种线索？');
    put('heading',head(score?['公司','综合分','名次','近四段量价','融资占比','同行强度']:['公司','近四段量价','融资占比','余额方向','综合分']));
    put('listNote','四段从左到右每段 5 个交易日。＋ 表示偏强，− 表示偏弱，点表示两项不一致或中性。融资占比为 20 日融资买入额除以同期成交额。');
    put('context',score?`<strong>最新市场环境 · ${states[stocks[0].state]}</strong><p>沪深 300 比 120 日均线${stocks[0].gap>0?'高':'低'} ${p(Math.abs(stocks[0].gap))}，近 60 日高点回撤 ${p(stocks[0].drop)}。合格股中 ${p(stocks[0].breadth,1)} 站在 60 日均线上方。</p>`:`<strong>观察范围</strong><p>当日沪深 300 中有 ${C.count} 只满足流动性、交易和价格历史要求。融资买入占比中位数为 ${p(C.median)}。融资只反映使用融资交易的那部分买入，无法识别机构或个人。</p><details><summary>哪两只没有入选？</summary>${C.excluded.map(r=>`<p>${esc(r.name)}（${esc(r.code.slice(-6))}）${esc(r.reasons)}。</p>`).join('')}<p>要求近 60 个交易日至少 58 日有交易。信号日须可正常交易，无风险警示，近 20 日日均成交额至少 5,000 万元，并有完整价格历史。</p></details>`);
    by('context').insertAdjacentHTML('beforeend',`<hr><strong>两种判断一致吗？</strong><p>同时满足两项资金线索的 ${C.aligned} 只中，原综合排名最高为第 ${C.overlap_rank.best} 名，进入原综合前 20 的有 ${C.overlap_rank.top} 只。${historyStudy?'加入融资权重后有 '+C.overlap_rank.top_funded+' 只进入前 20。':''}这里只比较分数，实际持仓还受行业上限和原持股保留规则影响。</p><div class="tools"><a href="flow_overlap.csv" download>导出这 ${C.aligned} 只的证据</a><button id="inspectTogether">查看这 ${C.aligned} 只</button></div>`);
    by('inspectTogether').onclick=()=>{by('query').value='';by('set').value='both';by('order').value='score';selected='';listing();by('directory').scrollIntoView()};
    if(historyStudy){
      const t=C.comparison;
      by('context').insertAdjacentHTML('beforeend',`<p>当中 ${t.more_than_one} 只在上周也符合。换到与本期没有重复交易日的最近一次观察（${t.day}），可核对 ${t.known} 只，两期都符合的有 ${t.matched} 只。</p><p class="gap"><a href="#exchange">融资买入活跃，后来表现如何？ →</a></p>`);
    }
    describe();listing();
  }else if(view==='backtest')backtest();else if(view==='exchange')exchange();else library();
}
function listing(){
  const score=view==='score', key=by('set').value, sort=by('order').value, q=by('query').value.toLowerCase().trim();
  by('directoryTitle').textContent=score?'综合评分与排名':key==='both'?'哪些股票同时出现两种线索？':'资金与量价观察';
  filtered=stocks.filter(r=>groupPred[key](r)&&[r.code,r.name,r.industry].some(x=>x.toLowerCase().includes(q)));
  filtered.sort((a,b)=>(sort==='name'?0:sort==='turn_20'?a[sort]-b[sort]:b[sort]-a[sort])||a.code.localeCompare(b.code));
  if(!filtered.some(r=>r.code===selected))selected=filtered[0]?.code||'';
  const funded=sort==='funded_score'&&historyStudy;
  const title=funded?'融资修正分':'综合分';
  put('heading',head(score?['公司',title,'名次','近四段量价','融资占比','同行强度']:['公司','近四段量价','融资占比','余额方向',title]));
  const rows=filtered.map(r=>{
    const company=codeText(r),share=p(r.buy_share),ticks=dots(pulse(r)),index=`<b>${f(funded?r.funded_score:r.score,1)}</b>`;
    const bal=r.balance_alert?chip('待核对','warn'):chip(balance(r.balance_state),flowClass(r.balance_state));
    return `<tr class="pick ${r.code===selected?'picked':''}" data-code="${esc(r.code)}">${cells(score?[company,index,funded?r.funded_rank:r.code_rank,ticks,share,p(r.peer,1)]:[company,ticks,share,bal,index])}</tr>`;
  });
  const joining=q?C.membership.new.filter(r=>r.code.includes(q)||r.name.toLowerCase().includes(q)):[];
  by('empty').textContent=joining.length?joining.map(r=>r.name+'（'+r.code.slice(-6)+'）').join('、')+' 于 '+C.membership.effective+' 调入，当周尚未入选，未生成评分。':'没有符合条件的股票。可换一个筛选条件，或点击重置。';
  put('list',rows.join(''));by('rows').scrollTop=0;by('empty').hidden=Boolean(rows.length);
  by('count').textContent=`${rows.length} / ${stocks.length} 只 · ${by('set').selectedOptions[0].text}`;
  detail();
}
function pick(code,jump=true){
  selected=code;
  for (const row of by('list').rows)row.classList.toggle('picked',row.dataset.code===code);
  detail();
  if(jump&&matchMedia('(max-width:1080px)').matches)by('detail').scrollIntoView({block:'start'});
}
function barView(r){
  const vals=[1,2,3,4].map(i=>r['share'+i]),high=Math.max(...vals,...C.medians,.01)*1.1;
  return `<div class="slots">${vals.map((v,i)=>`<div class="col"><b>${p(v)}</b><div class="track"><i style="height:${100*v/high}%;background:${v>C.medians[i]?'#27816e':'#9cb7c5'}"></i><u style="bottom:${100*C.medians[i]/high}%"></u></div><label>${C.blocks[i][0].slice(5)} 起</label><small>中位 ${p(C.medians[i],1)}</small></div>`).join('')}</div>`;
}
function contribution(r){
 const pairs=partKeys.map(k=>[data.parts[k],r['rel_part_'+k]]),top=Math.max(...pairs.map(a=>Math.abs(a[1])),1e-7);
 return `<div class="pulse">${pairs.map(([label,v])=>`<div class="compare"><span>${label}</span><div class="base"><span style="width:${Math.abs(v)*49/top}%;${v>=0?'left':'right'}:50%;background:${v>=0?'#268371':'#c5684a'}"></span></div><b>${safeC(v,sign(v,4))}</b></div>`).join('')}</div>
 <p class="caption">以本周平均原始预测为零线。五项加总为 ${sign(r.rel_sum,4)}，向右提高原始预测，向左降低。各项是模型贡献值，不能换算成收益率。</p>`;
}
function spark(rows){
 const vals=rows.map(z=>z.score);
 const pts=vals.map((x,i)=>[8+i*384/Math.max(vals.length-1,1),69-.61*x]);
 const line=pts.map((xy,i)=>(i?'L':'M')+xy.join(',')).join('');
 return `<svg class="trend" viewBox="0 0 400 81" role="img" aria-label="近周相对排名分变化"><line x1="6" x2="394" y1="38.5" y2="38.5" stroke="#c1ced4" stroke-dasharray="4 5"/><path d="${line}" fill="none" stroke="#087366" stroke-width="2.4"/>${pts.map(([x,y],i)=>`<circle cx="${x}" cy="${y}" r="3.6" fill="#087366"><title>${rows[i].signal} · ${f(vals[i],1)}</title></circle>`).join('')}</svg><div class="spread small"><span>${rows[0].signal}　${f(vals[0],1)}</span><span>${rows.at(-1).signal}　${f(vals.at(-1),1)}</span></div>`;
}


const facts=rows=>'<dl class="facts">'+rows.map(([a,b])=>`<div><dt>${a}</dt><dd>${b}</dd></div>`).join('')+'</dl>';
function detail(){
 const r=filtered.find(s=>s.code===selected);
 if(!r){put('detailBody','<div class="small">切换观察组或清空搜索后查看单股证据。</div>');return}
 const d=data.detail[r.code],score=view==='score';
 const bio=`<div class="spread"><div><span class="kicker">${esc(r.code)}　${esc(r.industry.slice(3))}</span><h2>${esc(r.name)}　${chip(score?'第 '+r.code_rank+' 名':pulseLabel(r.label),score?'info':flowClass(r.label))}</h2></div><div><div class="big">${f(r.score,1)} <small>分</small></div><small>综合排名分</small></div></div>`;
 const evidence=`<h3>融资买入额占成交额的比例　${chip(ratioLabel(r.financing),flowClass(r.financing))}</h3><p class="caption">${C.first} 至 ${C.last} · 实线柱为个股，虚线为同期中位数</p>
 ${barView(r)}
 ${facts([['20 日融资买入额',f(r.margin_buy/1e8,2)+' 亿元'],['占个股同期成交额',p(r.buy_share)],['高于中位数的区段',r.high_blocks+' / 4'],['去异常日再比较',ratioLabel(r.sensitivity)]])}
 <div class="note tight ${r.balance_alert?'warn':''}">${r.balance_alert?'沪市余额与买入、偿还记录无法对上。该股暂停判断余额方向，保留买入额。':`余额方向 · <strong>${balance(r.balance_state)}</strong>　20 日余额变化 ${finite(r.balance_delta)?sign(r.balance_delta/1e8,2)+' 亿元':'—'}。${r.code.startsWith('sz.')?'深市未列偿还额，无法做同样的跨日核对。':''}`}</div>
 <h3>量价证据　${chip(pulseLabel(r.label),flowClass(r.label))}</h3>
 <div class="spread"><small>四段按交易时间排列</small>${dots(pulse(r))}</div>
 ${facts([['20 日加权收盘位置',sign(r.close20,3)],['涨跌成交额差占比',pct(r.up20)],['收盘偏高且上涨',r.buy_days+' / '+r.valid_days+' 天'],['近期成交额相比前段',f(r.volume_ratio)+' 倍']])}`;
 const repeats=historyStudy?`<div id="repeats" class="soft">
 <strong>两种线索反复出现吗？</strong>
 ${facts([['近 13 周同时符合',r.weeks_both+' / '+r.weeks_known+' 个可核对周'],['截至本周连续符合',finite(r.run_weeks)?(r.run_weeks===13?'至少 ':'')+r.run_weeks+' 周':'资料不足'],['不重叠对照 · '+r.prior_signal,esc(r.prior_result)],['对照期融资买入占比',p(r.prior_share)]])}
 <p class="caption">同时符合要求量价偏强且融资占比偏高，去掉异常日后仍成立。相邻周共用不少数据。另取此前交易日完全不重叠的一期复查，缺记录时暂停连续计数。仅作描述。</p></div>`:'';
 const model=`<h3>哪些信息影响了排名</h3>${contribution(r)}<div class="soft">
 <div class="spread"><strong>近 ${d.trend.length} 次相对排名分</strong><small>虚线为 50 分</small></div>${spark(d.trend)}</div>
 ${facts([['行业名次',!finite(r.industry_rank)?'样本不足':r.industry_rank+' / '+r.ranked_industries],['剔除自身后的同行强度',p(r.peer)],['市场状态',states[r.state]],['个股相对同行中位涨跌',pct(r.relative)],['盈利收益率',pct(r.ep)],['近 20 日日均换手',f(r.turn_20)+'%']])}
 <div class="caption">估值截至 ${r.value_date} · 行业分类截至 ${r.industry_date}。行业样本不足时相应输入留空，模型可以利用缺失状态。</div>`;
 const adjusted=historyStudy?`<div class="soft"><div class="spread"><strong>加入交易所融资买入信息</strong><a href="#exchange" class="small">检查收益 →</a></div>
 <div class="gap"><b>原综合分 ${f(r.score,1)}　→　修正分 ${f(r.funded_score,1)}</b>　<small>第 ${r.funded_rank} 名</small></div>
 <p class="caption">截至 ${r.fit_day} 学习的调整。三项只调整原始预测，再按全池重新排名。这里的增减不等于收益。</p>
 <details><summary>查看融资贡献和近周变化</summary>
 ${facts([['买入占比调整',sign(r.delta_share,5)],['占比变化调整',sign(r.delta_shift,5)],['高占比段数调整',sign(r.delta_blocks,5)],['合计调整',sign(r.funded-r.combined,5)]])}
 <p>最后 5 日融资占比与此前 15 日相差 ${pp(r.share_shift)}。</p>
 ${table(['信号日','买入占比','池中位数','原分','修正分'],historyStudy.tracks[r.code].toReversed().map(v=>[v.signal.slice(5),p(v.buy_share),p(v.credit_median),f(v.score,1),f(v.funded_score,1)]),'scroll')}</details></div>`:'';
 const fintext=`<h3>另查财报　${chip('单独核对')}</h3>
 <p class="caption">本次不使用这些同比数据训练。过往可按原时点取得的记录不够完整。</p>
 ${facts([['报告期',esc(r.fin_period)||'未覆盖'],['比较材料最晚可用日',esc(r.fin_known)||'—'],['累计营收同比',pct(r.revenue_growth)],['累计利润率变化',pp(r.margin_delta)]])}
 <p class="small">归母净利润变化除以上年同期利润绝对值与 1 亿元中的较大值，得到 ${sign(r.profit_delta,3)}。亏损收窄也可能为正。</p>`;
 const others=`<details><summary>同一股票在其他模型中排在哪里？</summary>
 ${facts([['原价量',f(r.price_score,1)+' 分'],['综合模型',f(r.score,1)+' 分'],['误差修正',f(r.residual_score,1)+' 分'],['修正加市场广度',f(r.conditioned_score,1)+' 分']])}
 <p class="small">各组按同周相对位置转为 0 至 100 分。后两组是查看首轮结果后追加的比较，没有独立验证。</p></details>`;
 const rows=d.quotes.map(q=>[q.date.slice(5),f(q.close/100),f(q.reference/100),f(q.low/100),f(q.high/100),f(q.amount/1e8),q.active?'交易':'未交易']);
 const credits=d.credit.map(q=>[q.date.slice(5),num(q.buy),p(q.turnover>0?q.buy/q.turnover:null),num(q.balance),num(q.repay),finite(q.residual)&&Math.abs(q.residual)>data.scope.detail_alert_yuan?chip(num(q.residual),'warn'):num(q.residual)]);
 const exitNote=r.leaving?`<div class="note warn tight">${C.membership.effective} 已调出沪深 300。这里保留 ${C.signal} 收盘时的历史名次。</div>`:'';
 put('detailBody',bio+exitNote+'<hr>'+(score?model+adjusted: evidence+repeats)+
 `<div class="spread gap"><button id="crossView">${score?'看这只股票的资金证据':'看这只股票的 AI 评分'} ↗</button><button id="topRows" class="widehide">返回列表 ↑</button></div>
 ${others}<details id="creditDetail"><summary>核对 20 日融资明细</summary><p>单位为元。以 ${d.opening[0]} 余额 ${num(d.opening[1])} 为起点。差异等于余额变化减去买入额再加偿还额，超过 100 元时标记。深市没有直接披露的偿还字段。</p>
 ${table(['日期','融资买入','占成交额','余额','偿还','差异'],credits,'scroll')}</details>
 <details id="quoteDetail"><summary>核对 20 日价格与成交额</summary><p>价格单位为元，成交额单位为亿元。参考价采用除权调整后的前收盘参考。</p>
 ${table(['日期','收盘','参考','最低','最高','成交额','状态'],rows,'scroll')}</details>
 <details><summary>分段观察口径与数字</summary>
 ${table(['区间','收盘位置','涨跌额差占比','判断'],[1,2,3,4].map(i=>[C.price_dates[i-1].map(x=>x.slice(5)).join(' 至 '),sign(r['clv'+i],3),pct(r['dir'+i]),r['p'+i]===1?'偏强':r['p'+i]===-1?'偏弱':r['p'+i]===0?'不一致':'缺失']))}
 <p>量价使用截至 ${C.signal} 的 20 个交易日。融资窗口向前错一日。两者只做相互核对。</p></details>
 <details><summary>查看已披露的财报变化</summary>${fintext}</details>`);
 by('crossView').onclick=()=>{tabs(score?'flow':'score',true);by('detail').scrollIntoView({block:'start'})};
 by('topRows').onclick=()=>by('directory').scrollIntoView();
}
function describe(){
 put('explain',view==='flow'?`<h2>怎样核对持续买入的线索？</h2>
 <div class="half gap"><div><h3>先看价格和成交量</h3><p class="sub">对每只股票，把 20 个交易日分成四段。收盘价接近当天最高价时记为正，接近最低价时记为负，再按成交额加权。另一项把上涨日成交额减去下跌日成交额，除以总成交额。两项同时为正，这一段才记为偏强。</p>
 <p class="sub">四段中至少三段同向，最后一段也同向，且整个 20 日同向，才称为持续。每段至少有 4 个有效交易日。平盘的涨跌方向记零，最高等于最低时收盘位置记零。成交额倍数比较近 5 日与前 15 日的有效日均值。</p></div>
 <div><h3>再核对融资买入与余额</h3><p class="sub">融资窗口落后一天。每段用个股融资买入合计除以该股同期成交额合计，与当段股票池的中位数比较。至少三段偏高，最后一段和 20 日整体也偏高，再去掉异常日复算。高占比说明融资买入活跃，卖出与直接还款可能同时发生。</p>
 <p class="sub">余额另按四段变化方向判断。沪市 ${C.affected} 只在 ${C.alerts.map(x=>x.slice(5)).join('、')} 等日期出现跨日核对差异，只显示买入活动。深市看余额原值，不从余额倒推偿还。交易所融资数据不覆盖所有买卖，也不识别买方身份。</p></div></div>
 <div class="tools"><a href="https://www.sse.com.cn/market/othersdata/margin/detail/" target="_blank" rel="noopener noreferrer">上交所明细与口径 ↗</a><a href="https://www.szse.cn/disclosure/margin/margin/index.html" target="_blank" rel="noopener noreferrer">深交所明细 ↗</a><a href="flow_financing.csv">融资核对表</a><a href="flow_quotes.csv">行情核对表</a></div>`:
 `<h2>为什么综合得分和资金线索可能相反？</h2><p class="sub">融资买入占比只反映一种买入方式。综合模型从 181 项输入学习后续 20 个交易日的相对排名，包括价格、成交量、换手、估值、行业、市场状态。资金活动较强并不自动加分。</p>
 <p class="sub">用 LightGBM 每四周重新训练，最多回看 208 个已到期的信号周。TreeSHAP 把原始预测拆到各输入，再按五类加总并减去同周平均贡献。模型原始值按周转成 0 至 100 的排名分。它们无法衡量因果，不能从 90 分推断出有 90% 的上涨概率。</p>
 <div class="note">首轮融资明细覆盖 25 个交易日，最新财报同比和大模型公告评级未进入该次模型。${historyStudy?'后续补齐了近期交易所明细，作为单独的调整项，见<a href="#exchange">融资检验</a>。':''}基本面使用滞后 20 日的估值和盈利指标，仍有历史修订风险。</div>
 <details><summary>查看原始财报同比覆盖情况</summary>
 <p class="sub">把每次评分时能取得的两期累计财报配对。以执行年归类，最末观察单列。金额能配齐且材料可用日期早于信号，才算可比。数据库后来更新过的旧财报可能无法反映当时版本。</p>
 ${table(['年份或观察期','信号周','合格记录数','可比记录数','可比公司数','覆盖率'],C.coverage_by_year.map(v=>[v.period,v.weeks,num(v.n),num(v.valid),v.firms,p(v.valid/v.n)]))}
 <div class="tools"><a href="flow_financial_coverage.csv">逐周财报覆盖表</a></div></details>`);
}

const coords=()=>[by('period').value,by('mode').value,by('arm').value];
function reference(key){return key==='price'?'combined':'price'}
function graph(){
 if(view!=='backtest')return;
 const [period,mode,key]=coords(), set=data.accounts[period], other=reference(key);
 const series=[set[key][mode].equity,set[other][mode].equity,set.bench],labels=[groups[key],groups[other],'沪深 300 全收益'];
 const colors=['#006d60','#426abb','#a46625'];
 const w=Math.max(by('curve').clientWidth||540,230),h=w<520?218:295,l=w<520?41:53,r=10,t=21,b=28;
 const ys=series.flat().map(v=>v/1e8-1),n=set.dates.length;
 const hi=Math.ceil(Math.max(...ys)*10)/10,lo=Math.floor(Math.min(...ys)*10)/10;
 const X=i=>l+(w-l-r)*i/(n-1),Y=v=>t+(h-t-b)*(hi-v)/(hi-lo||1);
 const idx=focusDay===null?n-1:Math.max(0,Math.min(n-1,focusDay));
 const svg=by('curve');svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
 let html='',grid=w<400?3:4;
 for(let i=0;i<=grid;i++){
   const val=lo+(hi-lo)*i/grid;
   html+=`<path d="M${l} ${Y(val)} H${w-r}" stroke="#e1e9ec"/><text x="${l-6}" y="${Y(val)+4}" fill="#547282" font-size="11" text-anchor="end">${p(val,0)}</text>`;
 }
 html+=`<path d="M${l} ${Y(0)} H${w-r}" stroke="#99adb4" stroke-dasharray="4 4"/>`;
 for(let i=0;i<=(w<480?2:5);i++){
   const end=w<480?2:5, k=Math.round((n-1)*i/end);
   html+=`<text x="${X(k)}" y="${h-6}" font-size="11" text-anchor="${i===0?'start':i===end?'end':'middle'}" fill="#486675">${esc(set.dates[k].slice(0,7))}</text>`;
 }
 for(const j of [2,1,0]){
   html+=`<path fill="none" stroke="${colors[j]}" stroke-width="${j?1.4:2.15}" stroke-linejoin="round" d="${series[j].map((v,i)=>(i?'L':'M')+X(i).toFixed(2)+' '+Y(v/1e8-1).toFixed(2)).join('')}"/>`;
 }
 html+=`<path d="M${X(idx)} ${t-3}V${h-b+2}" stroke="#667f8c"/>`;
 series.forEach((s,i)=>{html+=`<circle cx="${X(idx)}" cy="${Y(s[idx]/1e8-1)}" r="3.7" fill="${colors[i]}" stroke="white"/>`});
 svg.innerHTML=html;
 put('legend',labels.map((k,i)=>`<span class="barLegend" style="--swatch:${colors[i]}">${k}　<strong>${pct(series[i][idx]/1e8-1)}</strong></span>`).join(''));
 by('tick').max=n-1;by('tick').value=idx;
 put('cursor',`<b>${set.dates[idx]}　${groups[key]}　${cash(series[0][idx])} 元</b><span>拖动滑块查看当天累计收益</span>`);
 svg.onclick=e=>{focusDay=Math.round((e.clientX-svg.getBoundingClientRect().left-l)/(w-l-r)*(n-1));graph()};
}
function comparison(period){
 const m=data.pressure[period],reg=data.rankings[period],ranges=v=>`${sign(v.range[0]*100,3)} 至 ${sign(v.range[1]*100,3)}`;
 return `<h2>量价持续偏强，后来表现如何？</h2>
 <p class="sub">${data.sample[period]} 共 ${m.weekly} 个信号周、${num(m.rows)} 条股票记录，${m.valid} 周有随后 20 日收益。在同一周比较，按周等权。这里没有扣费，没有考虑涨跌停拒单。</p>
 ${table(['分组','可比周','股票记录','20 日均值','同期池均值','差额 · 百分点','95% 区间 · 百分点','胜出周'],[['strong','持续偏强'],['mixed','未形成一致方向'],['weak','持续偏弱']].map(([k,v])=>{const g=m[k];return [v,g.n,num(g.observed),pct(g.raw,3),pct(g.pool,3),sign(g.avg*100,3),ranges(g),g.positive]}))}
 <p class="note">持续偏强组在 ${m.strong.n} 个可比周里有 ${m.strong.positive} 周跑赢。平均差为 ${pp(m.strong.avg,3)}，区间${m.strong.range[0]<=0&&m.strong.range[1]>=0?'跨过零，方向仍有不确定性。':'未跨零，仍须检验交易成本和其他年份。'}这项回看只检验量价，没有用 25 日融资明细倒推多年历史。</p>
 <details><summary>逐年对照与预测差异</summary>
 ${table(['年份','偏强组可比周','偏强减同期池','偏弱减同期池'],m.years.map(r=>[r.year,r.weeks,pp(r.strong,3),pp(r.weak,3)]))}
 ${table(['模型分数之差','平均秩相关差','95% 区间'],Object.entries(reg.pairs).map(([k,s])=>[k.split('-').map(id=>groups[id]).join(' 减 '),sign(s.avg,4),s.range.map(v=>sign(v,4)).join(' 至 ')]))}
 <p>未来 20 日收益由下一交易日开盘到第 21 个交易日开盘的调整价格计算。两端开盘报价必须可用，未到期和无可用报价时不计。同周所有有效收益组成等权参照池。交易窗口重叠，按 13 个连续信号周循环分块，重抽 5,000 次。区间仅作历史诊断，未针对整个研究过程校正多重比较。</p></details>`;
}
function backtest(){
 const [period,mode,key]=coords(),group=data.accounts[period],row=k=>group[k][mode],selected=row(key),base=row('price'),candidate=row('combined'),control=row('no_flow'),recent=period==='recent',ic=data.rankings[period].arms;
 const a=selected,pnl=a.pnl;
 put('accountStrip',strip([['扣费后期末权益',f(a.end_fen/1e6,2)+' 万',cash(a.end_fen)+' 元'],['累计收益',safeC(a.total,pct(a.total)),`净年化 ${pct(a.cagr)}`],['开收盘最大回撤',p(a.open_dd),'日线保守上界 '+p(a.upper)],['两年翻倍且开收盘达标',a.n?`${a.hits} / ${a.n}`:'不足两年',a.n?`两年净收益中位数 ${pct(a.median)}`:'独立起步 · 不补齐窗口']]));
 put('verdict',`<strong>${groups[key]}</strong> · ${a.first} 至 ${a.last}，${key==='price'?'作为相同规则下的对照组。':'相对原价量的累计收益差为 '+pp(a.total-base.total)+'。'}${a.upper_within?'日线保守上界未超过 25%。':a.within?'日线上界越线，不能确认盘中合格。':'开收盘已超过 25% 上限。'}${['conditioned','residual'].includes(key)?' 这是查看七组结果后追加的检验。':''}`);
 graph();
 put('abhead',head(['模型','累计收益','净年化','开收盘回撤','日线上界','平均仓位','成本 · 万元','20 日秩相关',recent?'两年检验':'两年达标']));
 put('ablation',keys.map((k,i)=>{const s=row(k);return `<tr class="pick ${k===key?'picked':''}" data-arm="${k}">${cells([`<button class="flat">${groups[k]}${i>=7?' *':''}</button>`,safeC(s.total,pct(s.total)),pct(s.cagr),p(s.open_dd),p(s.upper),p(s.average_weight),f(s.cost_fen/1e6),sign(ic[k].avg,4),recent?'—':s.hits+'/'+s.n])}</tr>`}).join(''));
 put('impact',`<div class="note">综合模型比「综合去新增资金项」的累计收益${candidate.total-control.total>=0?'高':'低'} ${f(Math.abs(candidate.total-control.total)*100)} 个百分点。该差值包括重新训练、持仓与交易路径变化，不能只归因于资金指标。</div>
 <p class="caption">* 查看七组结果后补充了两组误差修正。先保留原价量模型，用已到期的历史预测偏差训练带惩罚的线性模型。其中一组额外使用市场广度与个股特征的交互项。</p>
 <h3>${esc(groups[key])} · 盈亏拆解</h3>
 ${table(['时间','价格损益 · 元','净分红 · 元','费用及滑点 · 元','净损益 · 元'],[[data.sample[period],cash(pnl.price_fen),cash(pnl.dividend_fen),cash(pnl.cost_fen),safeC(pnl.net_fen,cash(pnl.net_fen))],...pnl.by_year.map(v=>[v.year,cash(v.price_fen),cash(v.dividend_fen),cash(v.cost_fen),safeC(v.net_fen,cash(v.net_fen))])])}
 ${key==='residual'&&recent&&mode==='standard'?`<p class="note warn">本组净收益中，${esc(pnl.top[0].code)} 贡献 ${cash(pnl.top[0].net_fen)} 元，占 ${p(pnl.top[0].net_fen/pnl.net_fen,1)}。单只股票贡献集中。这个比例按原成交计算。</p>`:''}
 <div class="caption">价格损益包括期末仍持有的股票及换股影响，费用为扣减项，净分红已预留税款。${recent?'2026 年仅到 12 月 11 日。':''}</div>
 <details><summary>查看盈亏贡献前五和后五的股票</summary>${table(['正向排序','贡献 · 元','反向排序','贡献 · 元'],pnl.top.map((v,i)=>[esc(v.code),cash(v.net_fen),esc(pnl.bottom[i].code),cash(pnl.bottom[i].net_fen)]))}<p>按证券汇总持有期内全部买卖、分红、费用和期末市值。涉及吸收合并的记录归到承继证券。</p></details>`);
 put('windows',a.n?`<details><summary>查看 73 个两年起点 · ${groups[key]}</summary><p>以月末现金重新起步，周收盘达到翻倍目标后下次开盘尝试退出。期末权益至少 200 万且开收盘回撤不超过 25% 的有 ${a.hits} 个。若再要求日线上界也不超过 25%，剩 ${a.conservative} 个。最多有 ${a.disjoint} 个互不重叠的开收盘达标窗口。四个固定起点中达标 ${a.fixed} 个。共有 ${a.loss} 个起点亏损。</p>
 ${table(['首个持有月','期末累计','开收盘回撤','日线上界','开收盘判定'],a.windows.map(([k,v,dd,hit,upper])=>[k,pct(v),p(dd),p(upper),chip(hit?'达标':'未达标',hit?'good':'')]),'scroll')}</details>`:'<div class="note">本段截至 2026 年 12 月 11 日，不足两年，不计翻倍达标率。</div>');
 put('study',comparison(period));
 put('method',`<h2>我们如何核验这组结果</h2>
 <p class="sub">${data.models} 次 LightGBM 拟合，另有两组误差修正。共 ${num(data.accounts_n)} 个模拟账户、${num(data.proof.days)} 个账户日、${num(data.proof.orders)} 笔模拟委托，最大对账差 ${data.proof.error_fen} 分。重复账户共享行情，不代表独立试验次数。</p>
 <ul class="methods small"><li>每个时期单独从 100 万元起步，周末算分，下个交易日按开盘价尝试调仓。对照组也执行同样的高点减仓、交易约束和分红规则。沪深 300 全收益为满仓指数参照。</li>
 <li>20 只目标，同行业最多 4 只，前 60 名的原持仓优先保留。按前收权益与历史开收盘高点限制目标仓位，遇停牌、涨跌停或金额上限时可能无法成交。连续账户不重置高点。</li>
 <li>标准成本含万分之三佣金、每笔至少 5 元、双向各万分之五滑点及各日适用的印花税和过户费。双倍成本将各项加倍重新模拟。预留现金组不使用开盘卖出款买入。</li>
 <li>回撤从期初现金起，包含成交前后开盘及收盘。日线上界假设所有持仓同时取最高和最低，只用于保守核对。新模型在已见过的历史上研发，不能把数字当作未来概率。</li></ul>
 <div class="tools"><a href="flow_nav.csv">逐日净值</a><a href="flow_weekly.csv">逐周观察</a><a href="flow_windows.csv">完整两年窗口</a><a href="flow_fits.csv">训练记录</a></div>`);
}

function library(){
 const history=data.factors;
 const keyword=by('factorQuery').value.toLowerCase().trim(),group=by('factorSet').value;
 const matches=history.filter(r=>{
   const typ=r['组别'];
   const keep=group==='hit'?r['三种分块都不跨零']==='是':group==='all'?typ!=='组合评分':typ===group;
   return keep&&[r['指标'],r['含义'],typ].some(x=>x.toLowerCase().includes(keyword));
 });
 put('factorRows',matches.map(r=>`<tr>${cells([esc(r['指标']),`<div class="leftwrap">${esc(r['含义'])}</div>`,sign(r['平均RankIC'],4),sign(r['2017至2020'],4),sign(r['2021至2024'],4),sign(r['剔除行业均值后'],4),sign(r['低减高_百分点'])])}</tr>`).join('')||'<tr><td colspan="7">没有找到。试试切换分组或清空关键词。</td></tr>');
 by('factorCount').textContent=matches.length+' 条';
 by('factorRows').closest('.scroller').scrollTop=0;
 put('families',`<p class="sub">本期综合模型保留原有 158 个价量输入，另外加入 23 个变量。这套组合替换了二期的 15 个扩展输入，其中有些字段重复使用。旧模型的 7 个组合分单列。</p>
 ${table(['本期输入','数量','最新拟合用到','观察什么'],[
 ['基础价量','158','K 线形状、价比及 5 至 60 日价格与成交量的变化、波动和相关性'],
 ['新增资金线索','9','收盘位置、涨跌成交额差占比、四段一致性、同向天数、成交额与换手变化'],
 ['基本面代理','6','估值比率的倒数、盈利能力和利润率代理，均滞后 20 个交易日'],
 ['同行比较','2','剔除自己的同行强度、与同行的涨跌差'],
 ['市场环境','6','大盘趋势、涨跌、波动、回撤、市场广度和状态']
 ].map(([n,c,s],i)=>[n,c,data.usage[partKeys[i]].latest,`<div class="leftwrap">${s}</div>`]))}
 <p class="small">综合模型的 128 次拟合中，181 项都参与过树分裂。最近一次使用 ${data.latest_used} 项。次数只衡量模型用过多少次，不能判断能赚多少钱。</p><div class="note">二期较稳的三个方向是低换手、价格和成交量相关性较低、涨跌与成交量变化相关性较低。后两类已经在 158 个价量输入中。低相关性并不能说明资金正在流入。</div>
 <details><summary>查看本期 23 个扩展指标及实际使用情况</summary>
 ${table(['输入','含义','128 次中用过几次','最新树分裂次数'],data.inputs.slice(158).map(v=>[esc(v['指标']),`<div class="leftwrap">${esc(v['含义'])}</div>`,v['综合模型使用次数_共128次'],v['最新综合模型分裂次数']]),'scroll')}</details>
 <h3>用近期数据再看这 8 项</h3>
 <p class="sub">近期 96 个有后续收益的信号周，8 项的平均秩相关仍为负。与其他新输入合并检验 24 项后，没有一项在三种分块下都能排除零。表中的收益差未扣成本。</p>
 ${table(['指标','2017—24 秩相关','近期秩相关','近期去行业均值','近期低减高 · 百分点'],data.followup.filter(v=>v['原八项']==='是').map(v=>[esc(v['指标']),sign(v['开发期秩相关'],4),sign(v['近期秩相关'],4),sign(v['近期去行业均值后'],4),sign(v['近期低减高_百分点'],3)]))}
 <div class="tools"><a href="flow_followup.csv">24 项跨期对照</a><a href="flow_followup_weeks.csv">逐周复核</a><a href="flow_inputs.csv">下载本期 181 个输入</a><a href="flow_corrections.csv">补充试验系数</a></div>`);
}
by('tabs').addEventListener('click',ev=>{const b=ev.target.closest('[data-view]');if(b)tabs(b.dataset.view)});
by('list').addEventListener('click',ev=>{const row=ev.target.closest('[data-code]');if(row)pick(row.dataset.code)});
by('query').oninput=()=>{if(by('query').value)by('set').value='all';listing()};
by('set').onchange=()=>{by('query').value='';selected='';if(by('set').value==='top20')by('order').value='score';if(by('set').value==='fundtop')by('order').value='funded_score';listing()};
by('order').onchange=()=>{selected='';listing()};
by('clear').onclick=()=>tabs(view);
by('factorQuery').oninput=()=>{if(by('factorQuery').value&&by('factorSet').value==='hit')by('factorSet').value='all';library()};
by('factorSet').onchange=()=>{by('factorQuery').value='';library()};
put('arm',keys.map(k=>`<option value="${k}">${esc(groups[k])}</option>`).join(''));
by('arm').value='combined';by('period').value='recent';
for(const id of ['period','mode','arm'])by(id).onchange=()=>{focusDay=null;backtest()};
by('tick').oninput=()=>{focusDay=Number(by('tick').value);graph()};
by('ablation').onclick=ev=>{
 const row=ev.target.closest('[data-arm]');
 if(row){by('arm').value=row.dataset.arm;backtest();by('research').scrollIntoView({block:'start'})}
};
window.addEventListener('resize',graph);
window.addEventListener('hashchange',()=>tabs(location.hash.slice(1)));

let exchangeFocus=null;
const exchangeChoices=()=>{
 const mode=by('exMode').value, pair=by('exPair').value, layer=pair==='learned', model=pair==='price'?'price':'combined';
 const measure=layer?'learned':'high', reference=layer?'full':'complete';
 const rows=historyStudy.accounts.filter(r=>r.mode===mode);
 const get=k=>rows.find(r=>r.model===model&&r.pool===k);
 return {mode,model,layer,measure,reference,rows,a:get(measure),b:get(reference),full:get('full')};
};
function exPlot(){
 if(view!=='exchange'||!historyStudy)return;
 const {mode,model,layer,a,b,measure,reference}=exchangeChoices();
 const axis=data.accounts.recent.dates,n=axis.length,idx=exchangeFocus===null?n-1:Math.min(n-1,Math.max(0,exchangeFocus));
 const traces=[measure,reference].map(k=>historyStudy.equity[model][k][mode]);
 const names=layer?['融资学习后','综合原分']:['只选偏高','融资可比池'];
 const colors=['#057467','#4c70b0'];
 const svg=by('exChart'),width=Math.max(215,svg.clientWidth),mobile=width<510,height=mobile?210:262,l=mobile?38:49,t=27,r=9,bottom=25;
 const min=Math.floor(Math.min(...traces.flat())/1e7)*1e7,max=Math.ceil(Math.max(...traces.flat())/1e7)*1e7;
 const X=i=>l+(width-l-r)*i/(n-1),Y=v=>t+(max-v)/(max-min||1)*(height-t-bottom);
 svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
 let path='';
 for(let i=0;i<=4;i++){
    const v=min+(max-min)*i/4;
    path+=`<path d="M${l} ${Y(v)}H${width-r}" stroke="#dce7ec"/><text x="${l-6}" y="${Y(v)+4}" text-anchor="end" font-size="10.7" fill="#4f7084">${p(v/1e8-1,((max-min)/4)%1e6?1:0)}</text>`;
 }
 for(let i=0;i<=(mobile?2:6);i++){
   const last=mobile?2:6,k=Math.round(i/last*(n-1));
   path+=`<text x="${X(k)}" y="${height-5}" font-size="10.5" fill="#4f7084" text-anchor="${!i?'start':i===last?'end':'middle'}">${axis[k].slice(0,7)}</text>`
 }
 path+=`<path d="M${l} ${Y(1e8)}H${width-r}" stroke="#89a4ad" stroke-dasharray="4 5"/>`;
 if(layer){
   const start=axis.indexOf(a.active_from);
   path+=`<path d="M${X(start)} ${t-3}V${height-bottom}" stroke="#9f6e32" stroke-dasharray="4 3"/><text font-size="11" fill="#815120" x="${X(start)}" y="14" text-anchor="middle">${a.active_from} 起应用调整</text>`;
 }
 for(const j of [1,0]){
   path+=`<path stroke="${colors[j]}" stroke-width="${j?1.8:2.2}" fill="none" stroke-linejoin="round" d="${traces[j].map((v,i)=>(i?'L':'M')+X(i).toFixed(2)+' '+Y(v).toFixed(2)).join('')}"/>`;
 }
 path+=`<path d="M${X(idx)} ${t}V${height-bottom}" stroke="#5d7b85"/>`;
 traces.forEach((values,i)=>{path+=`<circle cx="${X(idx)}" cy="${Y(values[idx])}" r="3.5" stroke="white" fill="${colors[i]}"/>`});
 svg.innerHTML=path;
 svg.onclick=e=>{exchangeFocus=Math.round((e.clientX-svg.getBoundingClientRect().left-l)/(width-l-r)*(n-1));exPlot()};
 by('exTick').max=n-1;by('exTick').value=idx;
 put('exLegend',names.map((s,i)=>`<span class="barLegend" style="--swatch:${colors[i]}">${s} <strong>${pct(traces[i][idx]/1e8-1)}</strong></span>`).join(''));
 put('exCursor',`<b>${axis[idx]}　相差 ${pp((traces[0][idx]-traces[1][idx])/1e8)}</b><span>点曲线或拖动滑块查看当天</span>`);
}
function monthCompare(){
 const m=historyStudy.monthly[by('exPair').value][by('exMode').value];
 const sums=Object.entries(m.by_year_fen).map(([year,val])=>year+' 年 '+(val>0?'+':'')+cash(val)+' 元').join('，');
 const label=by('exPair').value==='learned'?'融资学习生效后':'按月比较收益率';
 const signedCash=v=>(v>0?'+':'')+cash(v)+' 元';
 return `<details id="monthly"><summary>${label} · 跑赢 ${m.wins} 个月，落后 ${m.losses} 个月${m.ties?'，持平 '+m.ties+' 个月':''}</summary>
 <p>从 ${m.first} 到 ${m.last}，试验组减对照组，累计盈亏相差 <strong>${signedCash(m.delta_fen)}</strong>。分年看，${sums}。最后一个月只计到截止日。</p>
 ${table(['月份','试验组','对照组','收益率差','盈亏差 · 元'],m.rows.filter(r=>r.active).toReversed().map(r=>[r.period_cutoff?r.last+' 止':r.month,pct(r.trial_return),pct(r.reference_return),safeC(r.spread,pp(r.spread)),(r.delta_fen>0?'+':'')+cash(r.delta_fen)]),'scroll')}
 <p class="caption">试验组和对照组均已扣费，各自按期初权益计算月收益率。盈亏差来自两本账当月增减的金额，期初权益不同，两个差额的正负方向可能不同。这里仅对照已有账本，没有据此调整策略。</p>
 <a href="flow_exchange_monthly.csv" download>下载三种对照的月度明细</a></details>`;
}
function exCompare(){
 const {mode,model,layer,a,b,full,rows}=exchangeChoices();
 const card=(label,x,y)=>`<div><small>${label}</small><b>${x}</b><small>${y}</small></div>`;
 const diff=a.total-b.total;
 put('exAccount',`<div class="comparefee">
 ${card(layer?'综合模型 · 调整前':'同模型 · 融资可比池',pct(b.total),'回撤 '+p(b.open_dd))}
 ${card(layer?'学习融资权重后':'仅选融资偏高股票',pct(a.total),'回撤 '+p(a.open_dd))}
 ${card('累计净收益差',safeC(diff,sign(100*diff)+' 个百分点'),data.cost[mode])}</div>
 <p class="caption">${layer?`两组从同一天的 100 万元现金出发，启用前的交易和持仓一致。只计 ${a.active_from} 开始的阶段，原综合模型 ${pct(b.active_total)}，学习权重后 ${pct(a.active_total)}。`:`相同模型下，只因缺数据而剔除股票，相比全池的收益变化为 ${pp(b.total-full.total)}。再只保留占比持续偏高的股票，股票池缩小，换手和仓位也可能发生变化。`}</p>`);
 exPlot();
 const rejected=Object.entries(a.reasons).map(([key,n])=>(({cash:'现金不足',cash_reserve:'预留现金不足',limit_up:'涨停',limit_down:'跌停',suspended:'停牌',liquidity:'成交额限制',special_price_rule:'特殊价格规则',converted:'换股',risk_warning:'风险警示',buy_limit:'买入限制',unavailable_shares:'可卖数量不足',invalid_lot:'手数限制'})[key]||esc(key))+' '+n+' 笔').join('、');
 put('exLedger',`${monthCompare()}<details open><summary>查看同一成本下的七个账户</summary>
 ${table(['模型和股票池','累计净收益','开收盘回撤','日线上界','2025 年','2026 年至 12-11','平均仓位','交易成本 · 元','未成交单'],rows.map(v=>[`<div class="rowsub">${v.model==='price'?'原价量':'综合'} · ${v.name.split(' · ')[1]}${a===v?' ①':b===v?' ②':''}</div>`,safeC(v.total,pct(v.total)),p(v.open_dd),p(v.upper),pct(v.period_2025),pct(v.period_2026),p(v.average_weight,1),cash(v.cost_fen),v.rejected]))}
 <p class="caption">① 当前试验，② 对照组。2026 年截至 12 月 11 日。两年尚未走完。开盘前后和收盘都计算回撤。日线上界保守假设全部持仓在同一时刻取最高价或最低价。</p></details>
 <details><summary>${a.name} · 成交与损益</summary>
 <p>${num(a.orders)} 笔委托中成交 ${num(a.fills)} 笔。${rejected?'未成交原因包括'+rejected+'。':'没有拒单。'}</p>
 ${table(['年','价格损益 · 元','净分红 · 元','费用与滑点 · 元','净额 · 元'],a.yearly.map(v=>[v.year,cash(v.price_fen),cash(v.dividend_fen),cash(v.cost_fen),cash(v.net_fen)]))}
 ${table(['正向排序','贡献 · 元','反向排序','贡献 · 元'],a.top.map((v,i)=>[esc(v.code),cash(v.net_fen),esc(a.bottom[i].code),cash(a.bottom[i].net_fen)]))}
 <p>分红预留税款，价格损益包含持仓市值变化。各股按原账本净额汇总，未对剔除后持仓重新分配。</p></details>
 <div class="tools"><a href="flow_exchange_nav.csv">逐日净值</a><a href="flow_exchange_rejected.csv">未成交原因</a><a href="flow_exchange_stocks.csv">个股逐周融资与评分</a></div>`);
}
function exchange(){
 const h=historyStudy,s=h.details,c=s.coverage,raw=h.summary;
 const limits=(v,mult=100,digits=3)=>v.range.every(finite)?v.range.map(x=>sign(x*mult,digits)).join(' 至 '):'样本不足';
 const a=s.effects.alignment,high=s.effects.financing, delta=s.change.ic_delta;
 put('exchangeStrip',strip([['交易所公开明细',raw.sessions+' 日',num(raw.rows)+' 条股票记录'],['可比股票记录',p(c.complete/c.available,2),`${num(c.complete)} / ${num(c.available)} 条`],['有后续表现',c.valid_weeks+' 周',c.weeks+' 个调仓周中'],['权重生效后',c.mature_active+' 周','可观察后续 20 日表现']]));
 put('exchangeNote',`<strong>融资偏高组比同周可比池平均相差 ${pp(high.avg,3)}。</strong> 在量价已经偏强的股票中，加上融资条件后，20 日平均差为 ${pp(a.avg,3)}，约 95% 区间为 ${limits(a)} 个百分点。${a.range[0]<=0&&a.range[1]>=0?'区间跨零，尚不能确定有稳定改善。':'仍须检查成本、年份和其他候选组。'}这里是未扣费分组，下面的账户已扣费。`);
 exCompare();
 put('exStats',`<p class="sub">先按当时已知的条件分组，随后比较下一交易日开盘到第 21 个交易日开盘的收益。表中数值为左边一组减去右边一组，各周等权。单位为百分点。</p>
 ${table(['同周比较','平均差','95% 区间','2025 年','2026 年','跑赢周 / 可比周'],Object.keys(h.tests).map(k=>{const v=s.effects[k];return [esc(h.tests[k]),sign(v.avg*100,3),limits(v),sign(v.annual['2025'].avg*100,3),sign(v.annual['2026'].avg*100,3),v.positive+' / '+v.n]}))}
 <p class="caption">可比池要求 20 日全部有融资买入和有效成交额。剔除余额异常日的复算在两市同步进行，每段至少要保留三日。另把融资数据再滞后一个交易日复算，首周数据不足时单列。同行比较排除自己。</p>
 <details><summary>逐周查看融资观察组及表现</summary>
 ${table(['信号','融资截至','可比股票','融资高','两项强','偏高减可比池','两项强减量价强'],h.periods.toReversed().map(r=>[r.signal,r.credit_last,r.complete,r.high,r.both,pp(r.financing_spread,3),pp(r.alignment_spread,3)]),'scroll')}
 <p>没有符合条件的股票或没有后续完整收益时留空。最后可观察的信号周为 ${c.last_mature}。同一公司会在多个周内出现，不把它们当独立样本。按连续 13 周循环分块重抽 5,000 次，区间只用于历史诊断。</p></details>`);
 const coef=h.coefficients.at(-1);
 put('exEstimator',`<p class="sub">先用 181 项综合模型给出基础预测。等至少 52 个历史周都能看到各自的 20 日后表现，再用带惩罚的线性回归学习基础模型的预测偏差。每四个信号周更新一次，缺少融资记录时保留基础预测。下表的系数作用于当周居中的排名。</p>
 ${table(['融资信息','近期平均秩相关','约 95% 区间','最近拟合系数'],Object.entries(h.signals).map(([k,v])=>[esc(v),sign(s.rank[k].avg,4),limits(s.rank[k],1,4),sign(coef[v],5)]))}
 <p class="caption">秩相关反映指标与后续排名的关系。三个输入共同拟合，系数和单项相关方向可能不同。</p>
 <div class="note">从 ${c.first_active} 开始调整。有后续收益的 ${c.mature_active} 周里，综合排名的平均秩相关由 ${sign(s.change.combined_ic.avg,4)} 变为 ${sign(s.change.funded_ic.avg,4)}。差值为 ${sign(delta.avg,4)}，约 95% 区间为 ${limits(delta,1,4)}。</div>
 <p class="sub">最近一次拟合在 ${coef['拟合日']}，只使用 ${coef['最新目标可见日']} 及以前到期的 ${coef['已到期周']} 个信号周。模型未使用融资偿还额、余额变化、其他渠道的交易或大模型点评。这项检验是在原有历史已知之后追加的。</p>`);
 put('exCoverage',`<p class="sub">从 ${raw.first} 至 ${raw.last}，复核 ${num(raw.files)} 份公开原件。起初 25 日原件另外保存。所有信号周只用上一交易日及更早的融资记录。${c.weeks} 周中，可比池最少有 ${c.complete_min} 只，融资偏高组最少有 ${c.high_min} 只。</p>
 ${facts([['只缺交易所明细',num(c.missing_report_only)+' 条'],['只有成交额不可用',num(c.missing_value_only)+' 条'],['两者均缺',num(c.both_missing)+' 条'],['余额跨日核对有差异',raw.alerts+' 日']])}
 <p class="sub">沪市使用整数元明细，核对每日全部证券的买入合计和汇总。深市用带日期的报表检验工作簿，未披露的偿还额留空。交易所公布的融资买入只描述融资交易，不能推断全部资金的流向。</p>
 <details><summary>查看沪市余额核对标记</summary>
 ${table(['交易日','余额核对差 · 元','超 100 元差异的股票数'],raw.flags.toReversed().map(r=>[r['日期'],num(r['沪市全证券余额日核对差_元']),num(r['沪市超100元差异的股票数'])]),'scroll')}
 <p>汇总差额为当日余额减去前日余额和当日买入，再加偿还。汇总绝对差超过 1,000 元或单股绝对差超过 100 元时标记。观察起点无前日值，不能核对。标记用于排查，无法仅据此断言哪一列有错。</p></details>
 <p class="caption">两种基础模型、三种候选池与一个学习调整模型，分别按三种成本情形运行。21 个账户中 6 个对照逐表复现前次结果，新增 ${h.extra_accounts} 个账户。核验 ${num(h.account_days)} 个账户日，最大账差 0 分。</p>
 <div class="tools"><a href="flow_exchange_source.csv">逐日来源检查</a><a href="https://www.sse.com.cn/market/othersdata/margin/detail/" target="_blank" rel="noreferrer noopener">上交所明细 ↗</a><a href="https://www.szse.cn/disclosure/margin/margin/index.html" target="_blank" rel="noreferrer noopener">深交所明细 ↗</a></div>`);
}
if(historyStudy){
 by('exchangeTab').hidden=false;
 by('fundOrder').disabled=false;by('fundOrder').hidden=false;
 by('fundTop').disabled=false;by('fundTop').hidden=false;
 for(const id of ['exMode','exPair'])by(id).onchange=()=>{exchangeFocus=null;exCompare()};
 by('exTick').oninput=()=>{exchangeFocus=Number(by('exTick').value);exPlot()};
 window.addEventListener('resize',exPlot);
}
tabs(location.hash.slice(1));
