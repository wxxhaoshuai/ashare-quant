"use strict";
// All text and series come from the local, sealed evidence. No network access.
(() => {
const $ = id => document.getElementById(id);
const D = JSON.parse($("evidence").textContent);
const E = x => String(x ?? "—").replace(/[&<>"']/g,t=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[t]));
const N = x => x.toLocaleString("zh-CN");
const fmt = (x,d=2,sign=true) => !Number.isFinite(x) ? "—" : (x>0&&sign?"+":x<0?"−":"") + Math.abs(x).toFixed(d);
const pc = (x,d=2,s=true) => !Number.isFinite(x)?"—":fmt(x*100,d,s)+"%";
const rate = x => pc(x,2,false);
const pp = x => fmt(x*100)+" 个百分点";
const num = x => fmt(x,4);
const write = (id,value) => {$(id).innerHTML = value};
const text = (id,value) => {$(id).textContent = value};
const st = {k:"b_quiet",epoch:"validation",mode:"standard",curve:"return",sort:"id",dir:1,page:0};
const acct = (k=st.k,e=st.epoch,m=st.mode) => D.accounts.find(r=>r.factor===k && r.sample===e && r.scenario===m);

const block = (a,b,c,cls="stat") => `<div class="${cls}"><label>${E(a)}</label><b>${b}</b><small>${E(c)}</small></div>`;
const stat = (a,b,c) => block(a,`${b} <span>/ ${D.order.length}</span>`,c);
const group = (id,val) => $(id).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.value===val));
function init(){
  const cnt=D.counts, passed=D.passed;
  const total = Object.values(cnt.goals);
  const both = cnt.standard_ahead.filter(k=>cnt.double_ahead.includes(k));
  text("verdict",`标准成本下有 ${cnt.standard_ahead.length} 项在两段历史都胜过原价量。成本加倍后，仍胜出的有 ${both.length} 项。${!passed.stable.length?"本轮不调整模拟盘。":""}`);
  write("gates", [
    stat("数据覆盖达标",passed.coverage.length,"两段均启用至少 80% 的周"),
    stat("两段都盈利",cnt.standard_profitable.length,"计入标准交易成本"),
    stat("两段都跑赢",cnt.standard_ahead.length,"标准成本下胜过原价量"),
    stat("通过全部检验",passed.stable.length,"含双倍成本和删周检验"),
  ].join(""));
  text("goal",`两年翻倍目标　${total.reduce((a,b)=>a+b.doubled,0)} / ${N(total.reduce((a,b)=>a+b.n,0))} 个候选窗口翻倍。每项每种情景有 13 个重叠窗口，仅覆盖 2022–2024 年。窗口不独立，近期还不足两年。`);
  const options= Object.entries(D.families).map(([tag,title])=>`<optgroup label="${E(title)}">${D.order.filter(k=>D.catalog[k].family===tag).map(k=>`<option value="${E(k)}">${E(D.catalog[k].name)}</option>`).join("")}</optgroup>`).join("");
  for(const id of ["factor","watchFactor"]){
    write(id,options); $(id).onchange=ev=>select(ev.target.value,id==="watchFactor");
  }
  write("family",`<option value="all">全部类别</option>`+Object.entries(D.families).map(([k,v])=>`<option value="${E(k)}">${E(v)}</option>`).join(""));
  for(const [id,key] of [["epochs","epoch"],["modes","mode"],["curves","curve"]]){
    $(id).onclick=ev=>{
      const b=ev.target.closest("button");
      if(b){st[key]=b.dataset.value; review()}
    }
  }
  $("find").oninput=pool;
  $("screen").onchange=$("family").onchange=pool;
  $("reset").onclick=()=>{$("find").value=""; $("screen").value=$("family").value="all";st.sort="id";st.dir=1;pool()};
  $("stock").oninput=$("bucket").onchange=()=>{st.page=0;watch()};
  $("back").onclick=()=>{st.page--;watch()};
  $("next").onclick=()=>{st.page++;watch()};
  $("factorHead").onclick=ev=>{
    const btn=ev.target.closest("button");
    if(btn){
      const col=btn.dataset.key;
      st.dir=st.sort===col?-st.dir:(col==="id"||col==="risk"?1:-1);st.sort=col;
      pool();$("factorHead").querySelector(`[data-key="${col}"]`).focus({preventScroll:true});
    }
  };
  $("factors").onclick=ev=>{
    const btn=ev.target.closest("button");
    if(btn){select(btn.dataset.key);$("review").scrollIntoView();$("factor").focus({preventScroll:true})}
  };
  new ResizeObserver(()=>draw()).observe($("chart"));
  audit();select(st.k);
}
function select(k,member=false){
  if(!D.order.includes(k))return;
  st.k=k;st.page=0;
  if(member)$("bucket").value="member";
  $("factor").value=$("watchFactor").value=k;
  review();pool();watch();
}
const line=(a,b)=>`<div class="compare"><span>${E(a)}</span><b>${E(b)}</b></div>`;
function review(){
  const {k,epoch:e,mode:m,curve}=st, c=D.checks[k], info=D.catalog[k];
  const a=acct(),b=acct("price"),v=c.periods[e];
  group("epochs",e);group("modes",m);group("curves",curve);
  const metrics=[
    ["加入信号后",pc(a.total),`相对原价量 ${pp(a.vs_price)}`],
    ["原价量",pc(b.total),`沪深 300 全收益 ${pc(a.bench)}`],
    ["开收盘最大回撤",rate(a.open_dd),`日内保守上界 ${rate(a.upper)}`],
    ["实际启用",`${v.active} / ${v.weeks} 周`,`含 ${v.weeks-v.active} 周回退 · 总费用 ${N(Math.round(a.cost_fen/100))} 元`],
  ];
  write("metrics",metrics.map(x=>block(...x,"metric")).join(""));
  const conclusion= (a.total<=0?"本段扣费后未盈利。":a.vs_price<=0?"本段有盈利，但落后于原价量。":"本段扣费后盈利，也超过原价量。")+
    (!c.net?"两段合看，未能同时通过标准与双倍成本要求。":"")+
    (!c.coverage?"部分时段有效周不足，回退周也保留在账户里。":"");
  write("note",`<strong>${E(info.name)}　</strong>${E(conclusion)}${m==="prefunded"?"预留现金场景不使用当日卖出所得买入。":""} ${E(a.first)} 至 ${E(a.last)}，各段独立起算。图中回撤用收盘净值，风控另查开收盘及日内上界。`);
  const yy=D.annual.filter(x=>x.factor===k && x.mode===m);
  const scale=Math.max(.01,...yy.map(x=>Math.abs(x.total)));
  const bars=yy.map(x=>{
    const width=Math.abs(x.total)*49/scale;
    return `<div class="yrow"><span>${E(x.year)}${x.year=="2026"?"*":""}</span><div class="bar"><i class="${x.total<0?"neg":""}" style="width:${width}%;left:${x.total<0?50-width:50}%"></i></div><b>${pc(x.total)}</b><span>原 ${pc(x.price)}</span></div>`;
  }).join("");
  write("years",bars+`<p class="small">所选情景下 ${yy.filter(x=>x.total>0).length} / 5 年盈利，${yy.filter(x=>x.difference>0).length} / 5 年胜过原价量。*2026 年只到 12 月 11 日。</p>`);
  const drop=D.stress.find(x=>x.sample===e && x.factor===k);
  const tests=["standard","double","prefunded"].map((mode,i)=>line(["标准成本","双倍成本","预留现金"][i],pc(acct(k,e,mode).total)));
  write("stress",line(`去掉 ${drop.best_week} 那周后，累计收益`,pc(drop.after_drop))+line(`去掉 ${drop.best_edge_week} 那周后，相对财富`,pc(drop.edge_after_drop))+
      `<p class="small">按标准成本，分别拿掉绝对收益最好和相对原价量最强的一周。相对财富按两者的期末净值之比减 1 计算。</p>`+tests.join(""));
  const stats=[20,5].map(n=>D.ranking.find(x=>x.factor===k && x.epoch===e && x.horizon===n));
  const primary=stats[0], near=D.close[e][k], extra=D.nonoverlap[e].factors[k],test=v[m]?.test;
  const intervals=[8,13,26].map(n=>line(`${n} 周分块 · 控制后 20 日排序相关`,`[${num(primary["low"+n])}, ${num(primary["high"+n])}]`)).join("");
  const gain=test?[8,13,26].map(n=>line(`${n} 周分块 · 周对数收益差`,`[${pc(test["lower"+n],3)}, ${pc(test["upper"+n],3)}]`)).join(""):`<p>预留现金只做压力检验，没有为它计算增量置信区间。</p>`;
  write("explain",`<p><strong>${E(info.name)}　<code>${E(k)}</code></strong>　${E(info.formula)} 预设按${info.direction>0?"高":"低"}值优先。混合评分由 80% 原价量排名和 20% 当前信号排名组成。</p>
    <p>先控制行业、原价量、成交额、动量、波动与换手，查看信号能否提前排出未来涨幅。排序相关越接近 0，关系越弱。按次日开盘至到期开盘计算，端点受限时留空。分组差是前后各 20% 的平均毛收益之差。</p>
    ${stats.map(x=>line(`${x.horizon} 日 · 有效 ${x.valid}/${x.weeks} 周 · 相关 / 分组差`,`${num(x.residual)} / ${pc(x.spread)}`)).join("")}
    <p>20 日为主检验，5 日为补充。固定取不重叠起点后剩 ${extra.n} 周，控制后相关 ${num(extra.partial)}。与旧信号中最相近的「${E(near.old.name)}」的平均排名相关为 ${num(near.old.value)}。</p>
    <p>多项一起测时，偶然胜出的可能性也变大。下列 95% 区间同时调整了同轮多项比较。下界都高于零才满足该项要求，空白代表未满足计算条件。</p>${intervals}${gain}
    <p>每段登记 76 项排序假设，当段 ${D.calibration[e][0].effective} 项可校正。增量同时比较 73 个方案的标准和双倍成本，共 146 列。每种分块随机重抽 5,000 次，无法覆盖此前所有研究尝试。</p>`);
  draw();
}

function draw(){
  const nav=D.nav[st.epoch], dates=nav.dates, r=nav.arms;
  const colors=["#116457","#5564a6","#9a773b"],titles=["加入信号","原价量","沪深 300 全收益"];
  const series=[r[D.arms[st.k]][st.mode],r.price[st.mode],nav.bench].map(seq=>{
    let peak=seq[0];return seq.map(x=>{peak=Math.max(peak,x);return x/(st.curve==="dd"?peak:seq[0])-1})
  });
  write("legend",titles.map((name,i)=>`<span><i style="--color:${colors[i]}"></i>${name}</span>`).join(""));
  const w=$("chart").clientWidth,h=$("chart").clientHeight;
  if(w<100 || h<100)return;
  const pad={l:44,r:12,t:17,b:32},width=w-pad.l-pad.r,height=h-pad.t-pad.b;
  const low=Math.min(...series.flat()),high=Math.max(...series.flat());
  const step=[.01,.02,.025,.05,.1,.15,.2,.25,.3,.4,.5,1].find(n=>n*5>=(high-low))||1;
  const min=Math.floor(low/step)*step, max=Math.max(min+step,Math.ceil(high/step)*step);
  const X=i=>pad.l+width*i/(dates.length-1),Y=x=>pad.t+height*(max-x)/(max-min);
  const content=[];
  for(let i=0;i<=Math.round((max-min)/step);i++){
    const val=max-step*i, at=Y(val),zero=Math.abs(val)<1e-8;
    content.push(`<line x1="${pad.l}" x2="${w-pad.r}" y1="${at}" y2="${at}" stroke="${zero?"#9fafa9":"#e4eae7"}" stroke-dasharray="${zero?"none":"3 4"}"/><text x="${pad.l-8}" y="${at+4}" text-anchor="end">${pc(zero?0:val,step===.025?1:0,false)}</text>`)
  }
  const nx=w<525?3:6;
  for(let t=0;t<nx;t++){
    const i=Math.round((dates.length-1)*t/(nx-1));
    content.push(`<text x="${X(i)}" y="${h-7}" text-anchor="${t===0?"start":t===nx-1?"end":"middle"}">${E(dates[i].slice(0,7))}</text>`)
  }
  for(const j of [2,1,0]){
    const points=series[j].map((v,i)=>`${X(i).toFixed(2)},${Y(v).toFixed(2)}`).join(" ");
    content.push(`<polyline fill="none" stroke="${colors[j]}" opacity="${j===0?1:.8}" stroke-linejoin="round" stroke-width="${j===0?2:1.35}" points="${points}"/>`)
  }
  $("plot").setAttribute("viewBox",`0 0 ${w} ${h}`);
  write("plot",content.join("")+'<g id="cursor"></g>');
  let index=dates.length-1;
  const hide=()=>{$("tip").hidden=true;write("cursor","")};
  function show(n){
    index=Math.max(0,Math.min(dates.length-1,n));
    const x=X(index);
    write("cursor",`<line x1="${x}" x2="${x}" y1="${pad.t}" y2="${h-pad.b}" stroke="#78938b" stroke-dasharray="3 3"/>`+series.map((s,i)=>`<circle cx="${x}" cy="${Y(s[index])}" r="4" stroke="white" stroke-width="1.8" fill="${colors[i]}"/>`).join(""));
    write("tip",`<b>${E(dates[index])}</b>`+series.map((s,i)=>`<span>${titles[i]}　${pc(s[index])}</span>`).join(""));
    const tip=$("tip");
    tip.hidden=false;
    tip.style.left=Math.max(2,Math.min(w-tip.offsetWidth-2,x<w/2?x+12:x-tip.offsetWidth-12))+"px";
  }
  hide();
  const event=ev=>show(Math.round((ev.clientX-$("chart").getBoundingClientRect().left-pad.l)*(dates.length-1)/width));
  $("chart").onpointermove=$("chart").onpointerdown=event;
  $("chart").onpointerleave=$("chart").onblur=hide;
  $("chart").onkeydown=ev=>{
    if(ev.key==="Escape")hide();
    if(!["ArrowRight","ArrowLeft","Home","End"].includes(ev.key))return;
    ev.preventDefault();show(({ArrowRight:index+1,ArrowLeft:index-1,Home:0,End:dates.length-1})[ev.key]);
  }
}
function pool(){
  const finder=$("find").value.trim().toLowerCase(), filter=$("family").value,screen=$("screen").value;
  const rows=D.order.map((k,id)=>{
    const c=D.checks[k],meta=D.catalog[k],std=e=>acct(k,e,"standard"), dbl=e=>acct(k,e,"double");
    return {
      k,id,meta,c,category:D.families[meta.family],v:std("validation").total,r:std("recent").total,
      d:dbl("validation").total,u:dbl("recent").total,
      risk:Math.max(std("validation").open_dd,std("recent").open_dd),
      years:c.positive_years,enabled:Math.min(...Object.values(c.periods).map(p=>p.active/p.weeks)),
    }
  }).filter(({k,meta,c})=>{
    const pick={all:true,coverage:c.coverage,short:!c.coverage,profitable:D.counts.standard_profitable.includes(k),ahead:D.counts.standard_ahead.includes(k),stress:D.counts.double_profitable.includes(k),stable:c.stable};
    return pick[screen] && (filter==="all"||filter===meta.family) &&
        (meta.name.toLowerCase().includes(finder)||k.toLowerCase().includes(finder));
  });
  rows.sort((a,b)=>st.dir*(a[st.sort]-b[st.sort])||a.id-b.id);
  $("factors").closest(".tablebox").scrollTop=0;
  const headers={id:"因子 / 预设顺序",v:"标准 22–24",r:"标准 25–26*",d:"双倍 22–24",u:"双倍 25–26*",risk:"标准最大回撤",years:"标准盈利年",enabled:"最低启用率"};
  write("factorHead","<tr>"+Object.entries(headers).map(([k,x])=>`<th aria-sort="${st.sort===k?(st.dir===1?"ascending":"descending"):"none"}"><button data-key="${k}">${x} ${st.sort===k?(st.dir===1?"↑":"↓"):"↕"}</button></th>`).join("")+"</tr>");
  write("factors",rows.map(x=>`<tr class="${x.k===st.k?"selected":""}"><td><button type="button" data-key="${E(x.k)}">${E(x.meta.name)}</button><small>${E(x.category)} · ${E(x.k)}</small></td>
      ${[x.v,x.r,x.d,x.u].map(z=>`<td>${pc(z)}</td>`).join("")}
      <td>${rate(x.risk)}</td><td>${x.years} / 5</td><td class="${x.c.coverage?"":"low"}">${pc(x.enabled,1,false)}</td></tr>`).join("")||'<tr><td colspan="8" class="empty">没有符合条件的候选</td></tr>');
  text("listed",`显示 ${rows.length} / ${D.order.length} 项`);
}
function watch(){
  const {k}=st, filter=$("bucket").value,q=$("stock").value.trim().toLowerCase(),o=D.observation;
  write("flow",block("两类数据都完整",N(o.paired),"全池 300 只") + block("四段都满足",N(o.plain),"每段五个交易日")+block("删一天仍全部满足",N(o.robust),"每段轮流去掉一天"));
  const threshold=D.stocks.find(s=>s.margin_cut!=null).margin_cut;
  text("pairText",`在每个五日段，成交额加权的收盘强度要大于零，融资买入占比要高于同期全池中位数 ${rate(threshold)}。删日时保持门槛不变，表中显示最弱一段和最不利的删日结果。融资买入至少滞后一天，量价只反映成交与价格的关系，无法识别机构身份或确认净流入。`);
  const rows=D.stocks.map((s,i)=>{
    const [used,rank,member,score]=D.ranks[k][i];
    return {s,used,rank,member,score};
  }).filter(({s,member})=>{
    const pick={plain:s.plain_pair,strict:s.strict_pair,all:true,member,new:member&&!s.member_price,out:!member&&s.member_price,missing:!s.eligible_pair};
    return pick[filter] && [s.name,s.code,s.industry].some(t=>String(t||"").toLowerCase().includes(q));
  });
  if(["member","new","out"].includes(filter))rows.sort((a,b)=>a.rank-b.rank);
  const per=10,pages=Math.max(1,Math.ceil(rows.length/per));
  st.page=Math.min(Math.max(st.page,0),pages-1);
  const limit=st.page*per;
  const current=o.items[k];
  $("watchList").closest(".tablebox").scrollTop=0;
  text("watchLabel",`${D.catalog[k].name} · ${current.used} 只实际使用信号，观察 20 只，与原组重合 ${current.overlap} 只。分段筛查独立于排名。日期表示删去该日后最弱。`);
  function unit(x,cut,fn,date=""){
    return `<td class="${Number.isFinite(x)&&x<=cut?"low":""}">${fn(x)}${date?`<small>${E(date)}</small>`:""}</td>`;
  }
  write("watchList",rows.slice(limit,limit+per).map(({s,rank,used,member})=>{
    const status=member?(s.member_price?"重合":"新进"):(s.member_price?"退出":"未入组");
    return `<tr><td>${E(s.name)}<small>${E(s.code)} <span class="industry" title="${E(s.industry)}"> ${E(s.industry)}</span></small></td>
      ${unit(s.pressure_raw,0,num)}${unit(s.r_pressure,0,num,s.pressure_day)}
      ${unit(s.margin_raw,threshold,rate)}${unit(s.r_margin,threshold,rate,s.margin_day)}
      <td>${s.rank_price} → ${rank}</td><td>${status}<small>${used?"已用信号":"原价量回退"}</small></td></tr>`;
  }).join("")||'<tr><td colspan="7" class="empty">没有符合条件的股票。可切换分组或清除搜索。</td></tr>');
  $("back").disabled=st.page===0; $("next").disabled=st.page>=pages-1;
  text("page",`${rows.length} 只 · ${st.page+1} / ${pages} 页`);
  text("maturity",`这是开盘前封存的研究观察组，与模拟委托分开。以 ${D.clock.entry} 开盘为起点，按本地交易日历在 ${D.clock.ends[0]} 和 ${D.clock.ends[1]} 收盘后核算 5 日、20 日的开盘到开盘毛收益。每组至少 16 / 20 只、全池至少 240 / 300 只可用，不补位。此页为静态记录，最新进度请用「复查资金因子」。`);
}

function audit(){
  const m=D.bars,b=m.focus_2024,fix=D.revision,lg=D.ledger;
  const card=(h,body)=>`<section><h3>${E(h)}</h3><p>${E(body)}</p></section>`;
  write("audit",card("滚动学习如何避免提前知道答案",`2017–2021 年可用于预热。模型每周仅使用此前已到期的 20 日结果，至少 24 周、最多 104 周。2022 年后仍按同样规则更新。两段历史都曾用于研究，重复检验不能消除选择偏差。`)+
    card("分时数据少在哪里",`${N(m.bars)} 根五分钟记录对应 ${N(m.rows)} 个股票日，通过 ${N(m.valid)} 个。2024 年 ${b.weeks} 周均低于 80%。仅深市成交量与日线不符就将最高可能覆盖率限制在 ${rate(b.max_coverage_ceiling_sz_volume)}，未判定成因或恢复隔离样本。`)+
    card("如何避免把口径差异当资金",`历史档案共 ${N(D.funding.days)} 个融资交易日。本轮融资字段仅取买入额，另用成交额和价格。观察截面有 ${D.observation.alert} 只带旧口径提示，余额和偿还推算不参与本轮新融资因子。历史行情事后取得，无法排除上游修订。`)+
    card("如何核平收益与回撤",`按已记录的成交重算 ${N(lg.accounts)} 本历史账、${N(lg.days)} 个账户日，金额最大差 ${lg.max_money_error_fen} 分。核对支持账面一致性，不能证明实际成交能力。精度修订影响 ${N(fix.history.ranks)} 个历史名次，观察名次改变 ${fix.watch.ranks} 个。`));
  write("files",Object.entries(D.files).map(([key,label])=>`<a download href="p0_${E(key)}.csv">↓　${E(label)}</a>`).join(""));
}
init();
})();
