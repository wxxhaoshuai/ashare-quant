"use strict";
(() => {
const $ = sel => document.querySelector(sel);
const D = JSON.parse($("#source").textContent);
const R = D.r, S = R.statistics, K = R.catalog, A = R.arms, B = D.book, M = D.search, F = R.portfolios, O = R.origin;
const epochs = ["validation","recent"], samples = {validation:"2022–2024",recent:"2025–2026.12"}, periods = {validation:"2022–2024 年",recent:"2025 年初至 2026 年 12 月 11 日"};
const states = {rise:"上涨",mixed:"震荡",fall:"下跌",stress:"压力"};
const all = Object.keys(K), fresh = all.filter(k=>K[k].family!=="base"), passed = fresh.filter(k=>S.checks[k].pass);
const labels={price:"原价量",daily_mix:"日线行为",genetic_mix:"遗传公式",micro_mix:"五分钟量价",money_mix:"融资行为",all_mix:"四组合并"};
const tabs = {home:"结果总览",factors:"因子验证",mining:"公式搜索",accounts:"收益与风险",observe:"前瞻观察",audit:"数据核验"};
const issues={net:"扣费后未盈利",baseline:"未超原价量",dd:"开收盘回撤超限",upper:"回撤上界超限",coverage:"有效覆盖不足"};
const cats={all:"全部类别",daily:"日线行为",minute:"五分钟量价",funding:"交易所融资",genetic:"遗传组合",base:"原有参照"};
const op={random:"随机",crossover:"交叉",mutation:"变异"};
const presets=["all_mix","daily_mix","genetic_mix","micro_mix","money_mix","price"];
const state={tab:"home",sample:"recent",mode:"standard",arm:"all_mix",chart:"return",family:"all",h:20,query:"",order:"family",condition:"all",fpage:0,gpage:0,spage:0,gen:"all",operation:"all",ruling:"all",expression:"",gp:"gp_01",stock:"",universe:"all",watchArm:"all_mix",region:"year"};
const title=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const int=x=>Number.isFinite(x)?x.toLocaleString("zh-CN",{maximumFractionDigits:0}):"—";
const num=(x,n=4,sign=true)=>Number.isFinite(x)?(x<0?"−":x>0&&sign?"+":"")+Math.abs(x).toFixed(n):"—";
const pc=(x,n=2,sign=true)=>Number.isFinite(x)?num(x*100,n,sign)+"%":"—";
const pct=(x,n=2)=>pc(x,n,false);
const ddText=(item,upper=false)=>{
 const s=pct(upper?item.upper:item.open_dd);
 if(s!=="25.00%")return s;
 return s+((upper?item.upper_within:item.open_within)?"（合格）":"（超限）");
};
const pp=(x,n=2)=>Number.isFinite(x)?num(x*100,n)+" 个百分点":"—";
const amount=x=>Number.isFinite(x)?(x<0?"−":"")+Math.abs(x/100).toLocaleString("zh-CN",{minimumFractionDigits:2,maximumFractionDigits:2}):"—";
const when=ts=>(ts||"").slice(0,16).replace("T"," ");
const color=x=> !Number.isFinite(x)||x===0?"":x>0?"positive":"negative";
const signed=(x,text)=>`<span class="${color(x)}">${text}</span>`;
const badge=(x,cls="")=>`<span class="badge ${cls}">${title(x)}</span>`;
const button=(action,value,text,cls="link")=>`<button type="button" class="${cls}" data-act="${action}" data-value="${title(value)}">${title(text)}</button>`;
const row=(heading,sub="",extra="")=>`<div class="row"><div class="subtitle"><h2>${heading}</h2>${sub?`<p class="sub">${sub}</p>`:""}</div>${extra}</div>`;
const stat=(label,value)=>`<div class="stat"><small>${label}</small><b>${value}</b></div>`;
const labelName=k=>K[k]?.name||A[k]||k;
const select=(id,opts,chosen,caption)=>`<select id="${id}" aria-label="${caption}">${Object.entries(opts).map(([k,v])=>`<option value="${title(k)}" ${String(chosen)===k?"selected":""}>${title(v)}</option>`).join("")}</select>`;
const pills=(key,opts)=>`<div class="pills">${Object.entries(opts).map(([v,t])=>`<button type="button" data-act="${key}" data-value="${v}" aria-pressed="${String(state[key])===v}">${title(t)}</button>`).join("")}</div>`;
const field=(key,placeholder)=>`<input type="search" id="${key}" autocomplete="off" placeholder="${placeholder}" aria-label="${placeholder}" value="${title(state[key])}">`;
const download=(file,caption)=>`<a href="alpha_${file}.csv" download>${caption} ↓</a>`;
const table=(header,body,cls="")=>body.length?`<div class="tablebox" tabindex="0" aria-label="数据表，可左右滚动查看更多列"><table class="${cls}"><thead><tr>${header.map(h=>`<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${body.join("")}</tbody></table></div>`:`<div class="noresults">没有符合条件的记录，请调整筛选条件。</div>`;
const td=(s,c="")=>`<td class="${c}">${s}</td>`;
const tr=(cells,on=false)=>`<tr class="${on?"chosen":""}">${cells.map(x=>typeof x==="string"&&x.startsWith("<td ")?x:td(x)).join("")}</tr>`;
const paginate=(items,key,size,fn)=>{
 const count=items.length, pages=Math.max(1,Math.ceil(count/size));
 state[key]=Math.min(Math.max(0,state[key]),pages-1);
 const index=state[key], start=index*size;
 return fn(items.slice(start,start+size))+`<div class="pager"><span>共 ${int(count)} 条${count?` · 显示 ${start+1}–${Math.min(count,start+size)}`:""}</span><div class="flex"><button data-act="${key}" data-value="${index-1}" ${index<=0?"disabled":""}>上一页</button>${index+1} / ${pages}<button data-act="${key}" data-value="${index+1}" ${index+1>=pages?"disabled":""}>下一页</button></div></div>`;
};
const account=(arm=state.arm,sample=state.sample,mode=state.mode)=>B.accounts.find(x=>x.arm===arm&&x.sample===sample&&x.scenario===mode);
const total=(key,sample=state.sample,h=20)=>S.totals.find(x=>x.factor===key&&x.epoch===sample&&x.horizon===h);
const jumpTo=k=>button("tab",k,tabs[k]+" ↗");
const tablink=key=>`<button type="button" data-act="tab" data-value="${key}" ${state.tab===key?'aria-current="page"':""}>${tabs[key]}</button>`;
const armOpts=()=>Object.fromEntries(presets.map(k=>[k,A[k]]));
const filters=()=>`<div class="tools"><div class="flex">${pills("sample",samples)}${select("mode",D.modes,state.mode,"成本情形")}</div>${select("arm",armOpts(),state.arm,"查看组合")}</div>`;
function top(){
 const reference=account("all_mix","validation","standard");
 const metric=(tab,label,count,unit,desc)=>`<button type="button" class="metric" data-act="tab" data-value="${tab}"><span class="metric-top">${label}<span aria-hidden="true">↗</span></span><strong>${count}<em>${unit}</em></strong><small>${desc}</small></button>`;
 $("#asof").textContent=(R.id==="QA ONLY"?"界面测试 · 示例数据 · ":"")+"沪深 300　/　周度研究　/　历史截至 2026.12.11";
 $("#metrics").innerHTML=metric("mining","公式搜索",M.attempts,"条表达式",`训练 ${M.train.weeks} 周 · 保留 ${M.selected.length} 条`)
   +metric("factors","新增因子通过",passed.length,"/ "+fresh.length,"含日线、分时、融资和公式")
   +metric("accounts","组合通过",F.passed.length,"/ 5","两段历史 · 两种费用门槛")
   +metric("accounts","两年翻倍且回撤合格",reference.hits,"/ "+reference.n,"四组合并 · 重叠窗口");
}
function openDetail(label,html){
 const el=$("#details");
 $("#dialogtitle").textContent=label; $("#dialogbody").innerHTML=html;
 if(!el.open)el.showModal();el.scrollTop=0;
}
function close(){if($("#details").open)$("#details").close();}
function explain(k){
 if(k==="price")return "原价量是同一批交易约束下的对照组。";
 const usage=F.coverage[state.sample][k];
 const caveat=usage&&usage.active===0?"本段没有一周用上新增评分，收益全部来自原价量方案。":usage&&usage.active<usage.weeks?"本段 "+usage.active+" / "+usage.weeks+" 周启用新增组，其余周回到原排名。":"";
 const c=F.checks[k];
 if(c.pass)return caveat+"两段历史都达到收益和风险门槛。仍需进一步前瞻观察。";
 return caveat+"未通过。"+epochs.map(e=>{
   const text=[...new Set(c.issues.filter(x=>x[0]===e).map(([,mode,id])=> (id==="coverage"?labels[mode]:D.modes[mode])+issues[id]))];
   return text.length?D.samples[e]+text.join("、"):"";
 }).filter(Boolean).join("。")+"。";
}
function matrix(){
 const r=account(), blockOutside=state.arm==="price",dd=state.chart==="dd";
 const leg=[labels[state.arm],...(blockOutside?[]:["原价量"]),"全收益指数"];
 return row(state.chart==="return"?"扣费后累计收益":"收盘回撤","独立账户起点均为 100 万元",pills("chart",{return:"收益",dd:"回撤"}))
 +`<div class="result-line"><strong class="equity ${color(dd?-r.drawdown:r.total)}">${dd?pc(-r.drawdown):pc(r.total)}</strong><span class="price-sub">${dd?"最大收盘回撤 · ":""}期末权益 <b>${num(r.end_fen/1e6,2,false)} 万元</b></span></div>
 <div class="legend">${leg.map((s,i)=>`<span><i style="background:${i===0?"#08745f":s==="原价量"?"#3564ce":"#9a7d55"}"></i>${s}</span>`).join("")}</div>
 <div id="curve" class="viz" tabindex="0" role="img" aria-label="每日曲线。可用左右方向键查看日期及数值。"></div>
 <p class="foot">基准日 ${r.anchor}，截至 ${r.last} · ${D.modes[state.mode]}。${state.chart==="return"?"指数按满仓全收益计，策略可持现金。":"这里仅用每日收盘点。风险门槛另含开盘及日内保守上界。"}左右键可逐日查看。</p>`;
}
function draw(){
 const container=$("#curve");if(!container)return;
 const choices=B.nav[state.sample], dates=choices.dates;
 const w=Math.round(container.clientWidth);if(w<100)return;
 const mobile=w<540, h=mobile?215:255, left=mobile?45:51, right=w-12, top=17,bottom=h-29;
 const series=[
   [labels[state.arm],choices.arms[state.arm][state.mode],"#08745f"],
   ...(state.arm==="price"?[]:[["原价量",choices.arms.price[state.mode],"#3564ce"]]),
   ["全收益指数",choices.bench,"#9a7d55"]
 ].map(([key,nav,c])=>{let peak=nav[0];return {key,c,data:nav.map(v=>{peak=Math.max(peak,v);return v/(state.chart==="dd"?peak:nav[0])-1;})};});
 const points=series.flatMap(s=>s.data);
 let low=Math.min(0,...points),high=Math.max(0,...points);
 const base=Math.max(.02,high-low)/4;
 const unit=10**Math.floor(Math.log10(base));
 const step=([1,1.5,2,2.5,3,4,5,7.5,10].find(n=>n*unit>=base)||10)*unit;
 high=Math.ceil(high/step)*step;low=Math.floor(low/step)*step;
 if(low===high){low-=step;high+=step;}
 const px=i=>left+(right-left)*i/(dates.length-1),py=x=>bottom-(x-low)/(high-low)*(bottom-top);
 const path=data=>data.map((y,i)=>(i?"L":"M")+px(i).toFixed(2)+","+py(y).toFixed(2)).join("");
 let svg=`<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><defs><linearGradient id="shade" x2="0" y2="1"><stop stop-color="#0c9378" stop-opacity=".105"/><stop offset="1" stop-color="#0c9378" stop-opacity=".012"/></linearGradient></defs>`;
 for(let i=0;i<=Math.round((high-low)/step);i++){
   const value=low+step*i,y=py(value),zero=Math.abs(value)<1e-8;
   svg+=`<line x1="${left}" x2="${right}" y1="${y}" y2="${y}" stroke="${zero?"#becccd":"#e5ecec"}" stroke-dasharray="${zero?"":"3 3"}"/><text x="${left-8}" y="${y+4}" text-anchor="end">${zero?"0%":pct(value,Math.abs(step*100-Math.round(step*100))>.001?1:0)}</text>`;
 }
 const ticks=mobile?3:5;
 for(let j=0;j<ticks;j++){
   const i=Math.round(j*(dates.length-1)/(ticks-1));
   svg+=`<text x="${px(i)}" y="${h-5}" text-anchor="${j===0?"start":j===ticks-1?"end":"middle"}">${dates[i].slice(0,7).replace("-",".")}</text>`;
 }
 svg+=`<path d="${path(series[0].data)}L${right},${py(0)}L${left},${py(0)}Z" fill="url(#shade)"/>`;
 for(let j=series.length-1;j>=0;j--){
   const s=series[j];svg+=`<path d="${path(s.data)}" stroke="${s.c}" stroke-width="${j?1.5:2.3}" opacity="${j?.85:1}" fill="none" stroke-linejoin="round" stroke-linecap="round"/><circle cx="${right}" cy="${py(s.data.at(-1))}" r="${j?2.4:3.8}" fill="${s.c}"/>`;
 }
 container.innerHTML=svg+'<g id="marker"></g></svg><div class="tip" hidden></div>';
 let pos=dates.length-1;
 const display=i=>{
    pos=Math.max(0,Math.min(dates.length-1,i)); const x=px(pos),tip=container.querySelector(".tip");
    $("#marker").innerHTML=`<line class="cursor" x1="${x}" x2="${x}" y1="${top}" y2="${bottom}"/>`+series.map(s=>`<circle cx="${x}" cy="${py(s.data[pos])}" r="3.5" stroke="white" stroke-width="1.5" fill="${s.c}"/>`).join("");
    tip.innerHTML=`<b>${dates[pos]}</b>`+series.map(s=>`<span><i style="color:${s.c}">${s.key}</i> ${pc(s.data[pos])}</span>`).join("");
    tip.hidden=false;
    tip.style.left=Math.max(2,Math.min(w-tip.offsetWidth-3,x+13+tip.offsetWidth>w?x-tip.offsetWidth-12:x+13))+"px";
    tip.style.top="10px";
 };
 const clear=()=>{$("#marker").innerHTML="";container.querySelector(".tip").hidden=true;};
 container.onpointermove=e=>display(Math.round((e.clientX-container.getBoundingClientRect().left-left)/(right-left)*(dates.length-1)));
 container.onpointerleave=clear;container.onblur=clear;
 container.onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();display(pos+(e.key==="ArrowLeft"?-1:1));}if(e.key==="Escape")clear();};
}


function home(){
 const summary=D.order.map(k=>{
   const x=account(k);
   return tr([button("pick",k,labels[k]),signed(x.total,pc(x.total)),k==="price"?"—":signed(x.vs_price,num(100*x.vs_price,2)),ddText(x)],k===state.arm);
 });
 const r=account();
 const position=state.arm==="price"?"原价量基线":labels[state.arm];
 const text=state.arm==="price"?`相对同期全收益指数 ${pp(r.vs_bench)}`:`相对原价量 ${pp(r.vs_price)}`;
 const results=F.passed.length?`${F.passed.length} 个组合通过了两段历史考验`:"五种组合均未同时达到覆盖、收益和风险要求";
 return filters()+`<div class="grid overview">
    <section class="panel">${matrix()}</section>
    <section class="panel">${row("同一起点，六种评分","点击评分名称，在图中对比",jumpTo("accounts"))}
    ${table(["评分","累计收益","领先¹","回撤²"],summary,"summary")}
    <p class="foot">¹ 相对原价量的百分点差。² 开盘与收盘估值的最大回撤。同期全收益指数 ${pc(r.bench)}。</p>
    </section></div>
    <div class="note ${(state.arm==="price"?r.total<0:!F.checks[state.arm].pass)?"warn":""}"><b>${position}</b> 在${periods[state.sample]}的${D.modes[state.mode]}下，${r.net_fen>=0?"净赚":"净亏"} ${amount(Math.abs(r.net_fen))} 元，${text}。${explain(state.arm)}</div>
    <div class="grid equal"><section class="panel">${row("这些结果意味着什么","检验的是过去的数据。新行情单独记。",jumpTo("factors"))}
    <ol class="points">
    <li><b>能提前区分强弱吗？</b> 41 项新因子里，${passed.length} 项通过历史筛查。${passed.length?"仅说明历史排序关系，尚需验证能否转化为扣费收益。":"本轮没有新增因子同时满足两段历史的排序和组差要求。"}</li>
    <li><b>扣掉费用还能赚钱吗？</b> ${results}。组合须在两个时期都盈利、胜过原价量，并经得起双倍费用与回撤检查。</li>
    <li><b>是否接近两年翻倍？</b> 2022–2024 年可计算 13 个滚动窗口，但最多只有 1 个互不重叠的样本。近期区间不足两年。</li>
    </ol></section>
    <section class="panel">${row("从哪里找额外信息","固定保留原价量排名的 80%，新增组共占 20%。",jumpTo("mining"))}
    ${table(["分组","因子数","通过筛查","覆盖周数¹"],Object.entries(D.cfg.mix.families).map(([arm,fam])=>{
       const list=fresh.filter(k=>K[k].family===fam),cov=F.coverage[state.sample][arm];
       return tr([button("familyGo",fam,cats[fam]),list.length,list.filter(k=>S.checks[k].pass).length,cov.active+" / "+cov.weeks]);
    }))}
    <p class="foot">¹ 所选时期达到混合条件的周数。四组合并时每组占 5%，信息不足的权重退回原价量。另有 8 项原始参照可对比。</p>
    </section></div>${singleExamples()}`;
}
function ruling(key){
 const c=S.checks[key];
 if(c.pass)return ["通过","ok"];
 if(key==="turn_20")return ["控制项","info"];
 if(c.issues.some(x=>x[1]==="coverage"))return ["样本不足","warn"];
 if(c.issues.some(x=>x[1]==="uncertain"))return ["证据不足",""];
 return ["分组未过","warn"];
}
function why(key){
 if(key==="turn_20")return "换手率本身就在控制项中。剔除自身影响后没有剩余变化，无法检验其独立贡献。";
 const c=S.checks[key];
 if(c.pass)return "两个时期的三种同时区间下界都大于零，分组收益差也为正。通过历史筛查仍需观察组合成本和前瞻表现。";
 const words={coverage:"有效周数不足",spread:"前后组收益差未能确认大于零",uncertain:"联合区间未能全部高于零"};
 return epochs.map(e=>{
   const p=c.issues.filter(row=>row[0]===e).map(row=>words[row[1]]);
   return p.length?D.samples[e]+p.join("，"):"";
 }).filter(Boolean).join("。")+"。";
}
const sortModes={family:"按类别",ic:"控制后相关由高到低",raw:"原始相关由高到低",spread:"组差由高到低",cover:"覆盖由高到低",increment:"领先百分点由高到低"};
const income=(key,sample=state.sample,mode="standard")=>R.increments.accounts.find(r=>r.arm===R.increments.arms[key]&&r.sample===sample&&r.scenario===mode);
function singleExamples(){
 const cases=Object.keys(R.increments.checks).filter(k=>{
    const z=R.increments.checks[k];return z.used&&z.net_gate;
 });
 if(!cases.length)return "";
 return cases.map(k=>{
    const conf=R.increments.checks[k];
    const rows=epochs.flatMap(e=>["standard","double","prefunded"].map(m=>{
      const a=income(k,e,m);
      return tr([D.samples[e]+" · "+D.modes[m],signed(a.total,pc(a.total)),signed(a.vs_price,pp(a.vs_price)),ddText(a),ddText(a,true)]);
    }));
    const tail=conf.joint?"历史联合检验通过，仍待后续验证。":"证据仍不足，不能排除偶然性。";
    return `<section class="panel single-example">${row("单独加入一个因子，收益能改善吗？","从 41 项中按覆盖、标准和双倍成本的账户条件筛出。每次只加入一项，权重 20%。",button("factor",k,"查看 "+title(K[k].name)+" ↗"))}
    <p class="note plain"><b>${title(K[k].name)}</b> · ${title(k)}　两段的标准和双倍成本下，组合都赚钱并领先原价量。${tail}</p>
    ${table(["时期与费用","累计净收益","相对原价量","开收盘回撤","回撤上界"],rows)}
    <p class="foot">预留现金只作为补充检查，未计入筛选。以上是整个账户的历史结果。点击上方名称查看逐年表现与检验区间。</p></section>`;
 }).join("");
}
function yearRows(k,mode="standard"){
 if(!D.annual)return "";
 const values=D.annual.filter(v=>v.key===k&&v.mode===mode);
 if(!values.length)return "";
 const years=values.map(x=>tr([x.year+" 至 "+x.last.slice(5),signed(x.total,pc(x.total)),signed(x.price,pc(x.price)),signed(x.difference,pp(x.difference)),amount(x.cost_fen)]));
 return `<h3>分年比较 · ${D.modes[mode]}</h3>${table(["年份","扣费收益","同期原价量","差额","费用（元）"],years)}
 <p class="foot">同一时期逐年接续。2025 年从现金重新开始，2026 年只到 12 月 11 日。年度收益率不能直接相加。</p>
 <div class="downloads">${download("annual","所有组合的分年结果")}</div>`;
}
function singleWatch(k){
 const registration=D.paper?.solo;
 const m=registration?.single[k];
 if(!m)return "";
 const detail=m.active?`${m.rows} 只股票中 ${m.used} 只用了该项。当周从空仓选出的 20 只中，有 ${m.overlap} 只与原价量相同。`:"当周股票覆盖不足，保留原价量的全部排名，不计算单项贡献。";
 return `<h3>12 月 25 日的单项观察</h3><p>${detail}</p><p class="foot">在 ${when(registration.created)} 另行留档全部 41 组，当时历史结果已知、未来尚未开盘。后续只看静态等权毛收益，无法代表扣费成交。到期后运行 <code>quant.py alpha follow ${title(k)}</code> 查看。</p><div class="downloads">${download("single_watch","全部单项观察")}</div>`;
}

function tradingEffects(k){
 const d=R.increments.checks[k];
 if(!d)return '<div class="note plain">原有参照只用于对比因子表现，未另开单项增量账户。</div>';
 const rows=epochs.flatMap(sample=>["standard","double","prefunded"].map(mode=>{
   const r=income(k,sample,mode), a=d.periods[sample];
   return tr([D.samples[sample]+" · "+D.modes[mode],signed(r.total,pc(r.total)),signed(r.vs_price,num(r.vs_price*100,2)),ddText(r),ddText(r,true),a.active+" / "+a.weeks]);
 }));
 const changes=epochs.flatMap(sample=>Object.keys(D.modes).map(mode=>{
   const r=income(k,sample,mode),x=r.difference;
   return tr([D.samples[sample]+" · "+D.modes[mode],signed(r.net_fen,amount(r.net_fen)),signed(x.net_fen,amount(x.net_fen)),amount(x.price_fen),amount(x.dividend_fen),amount(x.cost_fen)]);
 }));
 const verdict=[["evidence","因子筛查"],["used","实际使用"],["net_gate","收益与风险"],["lower_gate","联合区间"]].map(([key,label])=>badge(label+(d[key]?"通过":"未过"),d[key]?"ok":"warn")).join("");
 const detail=epochs.flatMap(e=>["standard","double"].map(mode=>{
   const t=d.periods[e].scenarios[mode];
   return tr([D.samples[e]+" · "+D.modes[mode],pc(t.mean,3),...[8,13,26].map(b=>pc(t.intervals[String(b)][0],3))]);
 }));
 return `<h3>把这个因子单独加入后，扣费能否盈利？</h3><p>保留原价量排名的 80%，其余 20% 只加入这一项。净收益属于整个账户，比较贡献要看相对原价量的变化。</p>
 ${table(["时期与费用","账户净收益","领先百分点","开收盘回撤","回撤上界","启用周"],rows)}
 <div class="tags">${verdict}</div>
 <p class="foot">两段历史的标准、双倍成本都须盈利、胜过原价量并通过回撤要求。预留现金仅供补充查看，不计入上述判定。启用周一列按调仓周计算。</p>
 <h3>比原价量多赚或少赚了多少？</h3>
 ${table(["时期与费用","净盈亏","净盈亏差","价格贡献差","净分红差","费用差"],changes)}
 <p class="foot">单位为元。比较同一时期、同一费用规则的两个账户。价格贡献差加上净分红差，再减去费用差，就是净盈亏差。费用差为正表示花得更多。</p>
 <details class="more"><summary>周对数收益增量与校正后的区间下界</summary>
 ${table(["时期与费用","周均增量","8 周下界","13 周下界","26 周下界"],detail)}
 <p class="foot">按每个自然周末最后一次估值计算。验证期 152 周，近期 101 周，其中首周只持有现金。41 个新增因子乘标准和双倍两种费用情形共同校正。重抽已有周收益，不重排交易。</p></details>
 ${yearRows(k)}${singleWatch(k)}`;
}

function factors(){
 return `<section class="panel">${row("逐项检验选股线索","共 49 项，包含 8 项原有参照。点击名称可看公式、区间、分年和各市场环境。",download("factors","下载因子表"))}
 <div class="note plain">相关值为正，说明按预设方向排在前面的股票，后来通常也排得靠前。控制后相关剔除了行业、基线分数、成交额、动量、波动和换手的影响。组差是前后各 20% 的平均毛收益之差，未扣费。</div>
 <div class="note">逐项加入 20% 权重试算，41 项中 ${Object.values(R.increments.checks).filter(v=>v.used&&v.net_gate).length} 项覆盖充足并通过两段收益与风险要求。再考虑因子筛查和联合区间，剩 ${R.increments.passed.length} 项。单项组合按所选历史时期计算标准成本下的累计收益，切换 5 日和 20 日只改变排序检验。点名称可看各项费用测试。</div>
 <div class="tools section"><div class="flex">${pills("sample",samples)}${pills("h",{20:"20 日主检验",5:"5 日参考"})}</div>
 <div class="flex">${field("query","查名称或因子标识")}${select("family",cats,state.family,"类别")}${select("condition",{all:"全部结论",pass:"筛查通过",fail:"未通过",insufficient:"样本不足"},state.condition,"历史双段结论")}${select("order",sortModes,state.order,"排序")}</div></div>
 <div id="flist"></div>
 <p class="foot">相关值已按高值或低值优先统一方向。覆盖是有因子值的股票周比例。有效周还要求有合格端点、行业可比且控制后有变化。双段结论始终依据 20 日检验。</p>
 <div class="downloads">${download("increments","单项组合收益")}${download("groups","分年和市场状态")}${download("weekly","逐周原始统计")}${jumpTo("audit")}</div></section>`;
}
function factorList(){
 let items=all.filter(k=>{
   const v=K[k],check=S.checks[k].pass;
   const match=state.condition==="all"||(state.condition==="pass"?check:state.condition==="fail"?!check:ruling(k)[0]==="样本不足");
   return match&&(state.family==="all"||v.family===state.family)&&(k+" "+v.name).toLowerCase().includes(state.query.toLowerCase().trim());
 });
 const mode={ic:"residual",raw:"raw",spread:"spread",cover:"coverage"}[state.order];
 if(state.order==="increment")items.sort((a,b)=>(income(b)?.vs_price??-Infinity)-(income(a)?.vs_price??-Infinity));
 else if(mode)items.sort((a,b)=>(total(b,state.sample,state.h)[mode]??-Infinity)-(total(a,state.sample,state.h)[mode]??-Infinity));
 else items.sort((a,b)=>Object.keys(cats).indexOf(K[a].family)-Object.keys(cats).indexOf(K[b].family)||a.localeCompare(b));
 $("#flist").innerHTML=paginate(items,"fpage",12,group=>table(["因子","类别","方向","覆盖","有效周","原始相关","控制后相关","前后组差","双段结论","单项组合净收益","领先百分点"],group.map(k=>{
    const r=total(k,state.sample,state.h),m=K[k];
    return tr([button("factor",k,m.name)+`<small>${k}</small>`,cats[m.family],m.direction===1?"高值优先":"低值优先",pct(r.coverage,1),r.valid+" / "+r.weeks,
       num(r.raw),signed(r.residual,num(r.residual)),signed(r.spread,pc(r.spread)),badge(...ruling(k)),pc(income(k)?.total),num(income(k)?.vs_price*100,2)]);
 })));
}
function intervals(k){
 let rows=[];
 for(const e of epochs)for(const b of [8,13,26]){
   const r=total(k,e),a=r["low"+b],z=r["high"+b];
   rows.push([D.samples[e]+" · "+b+" 周",a,r.residual,z]);
 }
 const scale=Math.max(.01,...rows.flatMap(([,a,,b])=>[Math.abs(a||0),Math.abs(b||0)]))*1.08;
 const pos=x=>(50+50*x/scale).toFixed(3)+"%";
 const list=rows.map(([label,a,v,b])=>tr([label,td(`<div class="band">${Number.isFinite(a)?`<i style="left:${pos(a)};width:${((b-a)/scale*50).toFixed(3)}%;background:${a>0?"#08745f":"#879ca6"}"></i><b style="left:${pos(v)}"></b>`:""}</div>`,"bandbox"),Number.isFinite(a)?num(a)+" 到 "+num(b):"不可计算"]));
 return table(["分块","中线为 0","95% 同时区间"],list);
}
function showFactor(k){
 const m=K[k],r0=R.diagnostics;
 const heads=["时期","原始相关","控制后相关","有效周","组差","组差周","前组超全池"];
 const periodsRows=[20,5].flatMap(h=>epochs.map(e=>{
   const r=total(k,e,h);
   return tr([D.samples[e]+" "+h+" 日",num(r.raw),signed(r.residual,num(r.residual)),r.valid+"/"+r.weeks,pc(r.spread),r.spread_weeks+"/"+r.weeks,pc(r.edge)]);
 }));
 const groupTable=key=>table([key==="year"?"按年":"市场状态","时期","控制后相关","有效周","前后组差"],S.groups[key].filter(r=>r.factor===k&&r.epoch!=="train").map(r=>tr([key==="year"?r.year:states[r.state]||r.state,D.samples[r.epoch],num(r.residual),r.valid+" / "+r.weeks,pc(r.spread)])));
 const robustness=epochs.map(e=>{
   const t=r0.nonoverlap[e],u=t.factors[k],v=r0.similar[e][k];
   return tr([D.samples[e],num(u.partial),u.n+" / "+t.count,num(v.price),v.closest?title(labelName(v.closest.factor))+" "+num(v.closest.value,2):"—"]);
 });
 let more="";
 if(m.family==="genetic"){
    const q=r0.formula_inputs[k];
    more=`<h3>再控制公式使用的原始指标</h3><p>固定同一批股票和交易周后，再剔除 ${q.leaves.map(a=>title(labelName(a))).join("、")} 的排名影响。这是训练后补充诊断，不改变原门槛。</p>`
     +table(["时期","原控制","增加原始指标后","可比周"],epochs.map(e=>tr([D.samples[e],num(q[e].baseline),num(q[e].adjusted),q[e].matched+" / "+q[e].weeks])));
 }
 if(m.family==="minute"){
   more='<h3>仅用开高低收精确一致的记录</h3><p>先保留开高低收完全吻合的股票。每周仍须至少 100 只可用，80% 的分母是当周价格精确吻合的子样本。控制行业和风格会减少可比股票。精确吻合率是这段时期精确样本占全池的比例。该子样本可能偏向部分股票或市况。</p>'
     +table(["时期","精确吻合率","原始相关","原始可用周","控制后相关","控制后可用周"],epochs.map(e=>{
       const t=r0.strict[e],z=t?.factors?.[k];return tr([D.samples[e],pct(t?.fraction,1),num(z?.raw),z?.raw_n??0,num(z?.partial),z?.partial_n??0]);
     }));
 }
 openDetail(m.name,`<div class="flex"><code>${k}</code>${badge(cats[m.family])}${badge(m.direction===1?"高值优先":"低值优先","info")}${badge(...ruling(k))}</div>
 <h3>计算方法</h3><div class="formula">${title(m.formula)}</div><div class="note ${S.checks[k].pass?"":"plain"}">${why(k)}</div>
 <h3>方向统一后的结果</h3>${table(heads,periodsRows)}
 ${tradingEffects(k)}<h3>20 日主检验的同时区间</h3>${intervals(k)}<p class="foot">每种长度各抽样 5,000 次。同一批因子一起校正，两个时段的六个下界都大于零才满足区间要求。</p>
 ${more}${exitFactor(k)}<h3>去除时间重叠后</h3>${table(["时期","控制后相关","有效周","与原价量相关","最相似项（绝对值最大）"],robustness)}
 <p class="foot">前两项数字按互不重叠的 20 日持有期计算。后两项用完整周历，要求至少 60 个可比周。</p>
 <h3>分年与市场环境</h3>${groupTable("year")}${groupTable("state")}<p class="foot">按执行日期划分年份，按信号日识别市场。少数时段样本很小，仅帮助解释。</p>`);
}


function mining(){
 const pick=M.selected.find(r=>r.id===state.gp);
 const max=Math.max(...M.generations.map(g=>g.best_score),1e-10);
 const gens=M.generations.map(g=>`<button data-act="generation" data-value="${g.generation}" aria-pressed="${String(g.generation)===state.gen}"><small>第 ${g.generation} 代</small><b>${num(g.best_score,4,false)}</b><i style="width:${100*g.best_score/max}%"></i><small>${g.tried} 条表达式</small></button>`).join("");
 const predictions=epochs.map(e=>{
    const t=total(pick.id,e), x=R.diagnostics.formula_inputs[pick.id][e];
    return tr([D.samples[e],num(t.raw),num(t.residual),num(x.adjusted),x.matched]);
 });
 return `<section class="panel">${row("如何从 26 个输入找到 6 条公式","只使用执行日在 2017–2021 年且 20 日结果已到期的记录。",download("search","全部尝试"))}
 <div class="stats">${stat("有效训练标签",int(M.train.labels))}${stat("不同表达式",int(M.attempts))}${stat("排名重复或完全反向",M.duplicates)}${stat("因相似度跳过",M.repeated)}${stat("保留验证",M.selected.length)}</div>
 <div class="gens">${gens}</div>
 <p class="foot">每代卡片显示当代最高训练分，点击筛选。训练分会奖励方向稳定的相关性，惩罚复杂度和缺值。训练分不代表收益率。共随机生成 ${M.operations.random} 条、交叉 ${M.operations.crossover} 条、变异 ${M.operations.mutation} 条。</p></section>
 <section class="panel">${row("入选公式","先固定方向，再用同一规则做后续检验。",button("factor",pick.id,"查看完整检验 ↗"))}
 <div class="tags">${M.selected.map(t=>`<button data-act="gp" data-value="${t.id}" aria-pressed="${state.gp===t.id}">${K[t.id].name} · ${t.trial}</button>`).join("")}</div>
 <div class="grid equal section"><div><h3>原始表达式 · ${pick.direction===1?"高值优先":"低值优先"}</h3>
 <div class="formula">${title(pick.formula)}</div>
 <div class="tags">${R.diagnostics.formula_inputs[pick.id].leaves.map(k=>button("factor",k,labelName(k),"")).join("")}</div>
 <p class="foot">先将每周各输入转为 −1 至 1 之间的排名分数，再计算表达式。半差为两数之差的一半，竖线表示绝对值。</p>
 <p class="foot">训练期原方向相关 ${num(pick.ic)}，最相似的输入或已选公式是 ${title(labelName(pick.compared_to))}，周均绝对相关 ${num(pick.correlation,3,false)}。</p></div>
 <div><h3>额外的信息来自哪里</h3>
 ${table(["时期","原始相关","控制后","再控输入¹","可比周"],predictions)}
 <p class="foot">¹ 在行业和风格控制之外，进一步剔除公式用到的原始指标。用于解释信息重叠，不改变筛查条件。</p>
 </div></div>
 <div class="note warn">${M.occurrences.CORR20||0} 条入选公式都用到 CORR20。它衡量价格和成交量的相关程度。多种写法可能依赖同一条线索。</div></section>
 <section class="panel">${row("全部搜索记录","原方向相关可为负。方向在训练期固定，后面不会根据收益翻转。")}
 <div class="tools section"><div class="flex">${field("expression","搜索编号或公式中的输入")}${select("gen",{all:"所有代次",...Object.fromEntries(M.generations.map(g=>[g.generation,"第 "+g.generation+" 代"]))},state.gen,"代次")}${select("operation",{all:"所有产生方式",...op},state.operation,"产生方式")}${select("ruling",{all:"全部记录",chosen:"保留验证",same_rank:"排名重复",correlated:"相似度过高"},state.ruling,"筛选过程")}</div></div><div id="glist"></div></section>`;
}
function trialList(){
 const list=M.trials.filter(t=>(state.gen==="all"||state.gen===String(t.generation))&&(state.operation==="all"||state.operation===t.operation)
   &&(state.ruling==="all"||(state.ruling==="chosen"?t.retained:state.ruling===t.reason))&&(t.id+" "+t.formula).toLowerCase().includes(state.expression.toLowerCase().trim()));
 $("#glist").innerHTML=paginate(list,"gpage",15,items=>table(["编号","来源","表达式","原方向相关","训练分","状态"],items.map(t=>
   tr([button("trial",t.id,t.id),op[t.operation],td(title(t.formula),"formcell"),num(t.ic),num(t.score,4,false),
       t.retained?badge("保留","ok"):t.reason==="same_rank"?badge("排名重复","warn"):t.reason==="correlated"?badge("高度相似","warn"):badge("未入选")]))));
}
function trialDetail(id){
 const t=M.trials.find(w=>w.id===id);
 openDetail("搜索记录 · "+id,`<div class="formula">${title(t.formula)}</div>
 <div class="stats">${stat("产生方式",op[t.operation])}${stat("原方向相关",num(t.ic))}${stat("训练分",num(t.score,4,false))}${stat("节点数",t.nodes)}</div>
 <h3>四个连续训练时段</h3>
 ${table(["信号区间","原方向相关"],M.train.folds.map(([a,b],i)=>tr([a+" 至 "+b,num(t.fold_ic[i])])))}<p class="foot">四段都参与了搜索，不是独立验证。${title(M.rules.score)}。</p>
 <p>父公式　${t.parents.length?t.parents.map(k=>button("trial",k,k)).join("　"):"无"}　${t.retained?button("factor",t.retained,"入选检验 ↗"):t.duplicate_of?"相同或反向排名对象 "+title(t.duplicate_of):"未入选"}</p>`);
}
function accounts(){
 const r=account(), x=r.pnl, v=account(state.arm,"validation"), windows=B.windows.filter(t=>t.sample==="validation"&&t.arm===state.arm&&t.scenario===state.mode);
 const outcomes=D.order.map(arm=>{
   const a=account(arm);
   return tr([button("pick",arm,labels[arm]),signed(a.total,pc(a.total)),pc(a.cagr),arm==="price"?"—":num(100*a.vs_price,2),pc(a.bench),ddText(a),ddText(a,true),amount(a.cost_fen),pct(a.average_weight,1),arm==="price"?badge("对照"):F.checks[arm].pass?badge("通过","ok"):badge("未通过","warn")],arm===state.arm);
 });
 return filters()+`<section class="panel">${row("收益和风险要同时过关","所有组合用相同的行业限制、持仓规则和交易费用。累计收益扣除了成本。",download("comparison","扣费账户"))}
 ${table(["评分","累计收益","年化","领先原价量¹","同期指数","开收盘回撤","回撤上界","费用（元）","平均仓位","双段结论"],outcomes)}
 <p class="foot">¹ 单位为百分点。回撤上界假设持仓股票的极端高低点以不利顺序出现，实际可能未达到。双段结论综合考虑覆盖、标准及双倍成本、相对原价量表现和 25% 风险门槛。</p>
 <div class="note ${state.arm!=="price"&&!F.checks[state.arm].pass?"warn":""}"><b>${A[state.arm]}</b>　${explain(state.arm)}${state.mode==="prefunded"?" 预留现金情形限制当日卖出款用于买入，只作压力观察。":""}</div></section>
 <div class="grid equal"><section class="panel">${row("净盈亏从哪里来",periods[state.sample]+" · "+A[state.arm]+" · "+D.modes[state.mode])}
 <div class="stats">${stat("价格变化贡献（元）",signed(x.price_fen,amount(x.price_fen)))}${stat("分红净额（元）",amount(x.dividend_fen))}${stat("交易费用（元）",amount(x.cost_fen))}${stat("净盈亏（元）",signed(x.net_fen,amount(x.net_fen)))}</div>
 ${table(["年份","价格贡献","分红净额","费用","净盈亏"],x.by_year.map(v=>tr([v.year,amount(v.price_fen),amount(v.dividend_fen),amount(v.cost_fen),signed(v.net_fen,amount(v.net_fen))])))}
 ${r.arm!=="price"?`<p class="note plain">与同期原价量相比，净盈亏差 <b>${amount(r.net_fen-account("price").net_fen)} 元</b>。其中价格贡献差 ${amount(x.price_fen-account("price").pnl.price_fen)} 元，净分红差 ${amount(x.dividend_fen-account("price").pnl.dividend_fen)} 元，另减费用差 ${amount(r.cost_fen-account("price").cost_fen)} 元。</p>`:""}
 <p class="foot">共 ${int(r.orders)}  条订单，${int(r.fills)} 笔模拟成交。佣金 ${amount(r.costs.commission)}、印花税 ${amount(r.costs.stamp)}、过户费 ${amount(r.costs.transfer)}、滑点成本 ${amount(r.costs.impact)} 元。</p>
 </section><section class="panel">${row("对成本变化有多敏感",A[state.arm]+" · "+periods[state.sample])}
 ${table(["情形","累计收益","相对原价量¹","开收盘回撤"],Object.keys(D.modes).map(mode=>{const q=account(state.arm,state.sample,mode);return tr([D.modes[mode],signed(q.total,pc(q.total)),num(q.vs_price*100,2),ddText(q)],state.mode===mode);} )) }
 <h3>实际用上了多少新增信息</h3>
 ${table(["来源","满足混合条件的周","回到基线比例"],Object.keys(D.cfg.mix.families).map(k=>{const z=F.coverage[state.sample][k];return tr([labels[k],z.active+" / "+z.weeks,pct(z.fallback)],state.arm===k);}))}
 <p class="foot">比例按股票周记录计算。某组缺失时，仅该组的权重回到基线。整段未启用表明该段表现只来自原价量。</p>
 <div class="downloads">${download("usage","逐周评分使用情况")}</div>
 </section></div>
 <section class="panel">${row("两年翻倍检验","仅验证期具备完整的两年区间。"+A[state.arm]+" · "+D.modes[state.mode],download("windows","逐窗口明细"))}
 <div class="stats">${stat("满足翻倍和回撤",v.hits+" / "+v.n)}${stat("回撤上界也合格",v.conservative_hits+" / "+v.n)}${stat("最多互不重叠",v.disjoint_n+" 个窗口")}${stat("窗口最高期末收益",pc(Math.max(...windows.map(z=>z.total))))}</div>
 <p class="foot">每月从 100 万元现金重启。达到目标后按规则尝试退出，期末权益至少 200 万元且开收盘回撤不超过 25% 才达标。连续账户不设翻倍止盈。重叠窗口不能当作独立成功概率。</p>
 ${table(["起止日","期末权益（元）","净收益","开收盘回撤","回撤上界","结果"],windows.map(z=>tr([z.first+" 至 "+z.last,amount(z.end_fen),signed(z.total,pc(z.total)),ddText(z),ddText(z,true),z.qualified?badge("达标","ok"):badge("未达标")])))}
 ${yearRows(state.arm,state.mode)}
 <div class="downloads">${download("curves","每日收盘权益")}${jumpTo("home")}</div></section>`;
}


function persistencePanel(x){
 if(!x)return "";
 const dates=v=>v.map(s=>title(s.slice(5))).join("、")||"无";
 const shared=x.common_price.length===1?x.common_price[0].slice(5).replace("-"," 月 ")+" 日":dates(x.common_price)+" 中的任一天";
 const message=x.common_price.length?`单独去掉 ${shared}，表中所有股票都不再满足量价条件。`:"";
 const rows=x.pairs.map(z=>tr([title(z.name),title(z.prior),z.kept+" / "+z.known,dates(z.price_lost),dates(z.funding_lost)]));
 return `<section id="persistence" class="panel">${row("双信号能持续吗","单独去掉一天，复算两类信号。日期列展示去掉哪一天后条件不再满足。",download("persistence","分日复算"))}
 <p class="section">上一段从 ${x.prior_first} 到 ${x.before}，本段从 ${x.first} 到 ${x.day}，两段没有重叠。当前同时满足两项的股票中，上一段可以核对 ${x.prior_known} 只，仍同时满足的有 ${x.prior_both} 只。</p>
 ${table(["股票","上一段","保留 / 可判断","量价未满足","融资未满足"],rows)}
 <p class="note warn">${message}在全部 ${x.cases} 次复算中都保留双信号的有 ${x.always} 只。</p>
 <p class="foot">量价和融资各看 20 天，融资数据按规则滞后一天，合计 ${x.cases} 个交易日。每次仅略过当天的贡献，保留各日的参考前收和五日分段，重新计算融资占比中位数。复算之间大量重复，保留比例不能当成上涨概率。这项解释不改变当周评分。</p></section>`;
}

function observe(){
 if(!D.paper)return `<section class="panel"><h2>独立观察数据尚未齐备</h2><p>待 12 月 25 日完整原件核对后再生成旁路排名。无需变更既有模拟盘。</p></section>`;
 const p=D.paper.info,o=p.inputs.origin,q=p.pressure, obs=D.paper.stocks;
 const exact=obs.filter(x=>x._strict).length;
 const usable=obs.filter(x=>Number.isFinite(x.f_balance)).length;
 const buy=obs.filter(x=>Number.isFinite(x.f_fraction)).length;
 const positive=obs.filter(x=>x.pressure===1&&x.participation===1&&x.m_flow>0&&x.m_tail_flow>0).length;
 return `<section class="panel">${row("独立观察 · "+p.date,"在 "+when(p.locked)+" 留档，采用当周已封存的 300 只股票。",badge("无委托 · 无成交","info"))}
 <div class="stats">${stat("量价持续偏强",q.pressure+" 只")}${stat("融资参与持续偏高",q.participation+" 只")}${stat("同时出现",q.both+" 只")}${stat("同时出现且余额存疑",q.alert+" 只")}</div>
 <div class="note warn">同时出现两类信号的股票中，${q.positive_balance} 只还能确认观察期末融资余额高于期初。其中 ${positive} 只的全天与尾盘成交方向都为正。融资买入额只是部分交易，无法确认某类机构持续净买入。</div>
 <p class="section">全池有 ${buy} 只的融资买入占比可用，${usable} 只的余额变化可观察。余额差异超出容差时留空。深市数据缺逐股偿还额，不能完成相同核对。只有当周至少 80% 的股票可用，才会将该项计入混合评分。</p>
 <p class="foot">量价截至 ${p.date}，融资至 ${o.credit.last}，分时核对通过 ${p.inputs.minute.valid}/300，其中 ${exact} 只的开、高、低、收精确吻合。原价量目标为 20 只，其中一只不足一手，实际原计划共 19 笔价量委托。</p>
 <h3>什么时候能看到结果</h3>
 <p>计划从 ${p.entry} 开盘起算。5 日、20 日观察端点分别为 ${p.due["5"]}、${p.due["20"]} 开盘。到期后要有完整的已核验日线，才能运行 <code>quant.py alpha follow</code>。这份静态排名没有回填将来的涨跌。</p>
 <p class="foot">原模拟盘仍有三组独立虚拟账户。下面仅比较各自从空仓挑选 20 只、每个细分行业最多 4 只的观察名单，不使用下个交易日价格或成交数据。</p>
 <div class="downloads"><a href="alpha_observation.md">阅读信号证据 ↗</a>${download("values","49 项当日数值")}</div></section>
 ${D.paper.solo?`<section class="panel">${row("逐一加入 41 项的观察","历史回测后另行冻结于 "+when(D.paper.solo.created)+"，观察结果尚未写入本页。",download("single_watch","单项排名"))}
 <p class="section">${Object.values(D.paper.solo.single).filter(v=>v.active).length} 项达到当周覆盖要求。各项以 20% 权重单独加入原价量，每个细分行业上限为 4 只。未达覆盖的保留原价量，不用其收益评价缺失的指标。</p></section>`:""}
 ${persistencePanel(D.paper.repeat)}
 <section class="panel">${row("排名有多大变化","选择组合后，表格按这组的名次显示。点击证券名称查看证据。",download("observation","观察排名"))}
 <div class="tags">${presets.filter(k=>k!=="price").map(k=>`<button data-act="watchArm" data-value="${k}" aria-pressed="${k===state.watchArm}">${labels[k]} · 与基线相同 ${p.reference_overlap[k]} / 20</button>`).join("")}</div>
 <div class="tools section"><div class="flex">${field("stock","查证券代码、名称或行业")}${select("universe",{all:"全部股票",basket:"本组入选",added:"相对基线新增",lost:"相对基线移出",joint:"量价和融资同时偏强",alert:"余额核对警报"},state.universe,"观察名单")}</div><span class="hint">名次变化为正表示名次提前</span></div><div id="watchlist"></div></section>`;
}
function stockList(){
 const k=state.watchArm;
 const list=D.paper.stocks.filter(x=>{
   const yes=x["member_"+k];
   const gate={all:true,basket:yes,added:yes&&!x.member_price,lost:!yes&&x.member_price,joint:x.pressure===1&&x.participation===1,alert:x._credit_alert};
   return gate[state.universe]&&(x.code+" "+x.name+" "+x.industry).toLowerCase().includes(state.stock.trim().toLowerCase());
 }).sort((a,b)=>a["rank_"+k]-b["rank_"+k]);
 $("#watchlist").innerHTML=paginate(list,"spage",15,items=>table(["证券","行业","基线名次",labels[k]+"名次","变化","本组入选","融资买入占比","融资余额核对"],items.map(x=>{
    const move=x.rank_price-x["rank_"+k];
    return tr([button("stockDetail",x.code,x.name)+`<small>${x.code}</small>`,title(x.industry),x.rank_price,x["rank_"+k],signed(move,num(move,0)),x["member_"+k]?badge("入组","ok"):"—",pct(x.f_fraction),x._credit_alert?badge("差异警报","warn"):Number.isFinite(x.f_balance)?"可观察":"不完整"]);
 })));
}
function stockDetail(code){
 const x=D.paper.stocks.find(r=>r.code===code),labelsFlow={"-1":"偏弱","0":"不一致","1":"偏强","2":"资料不足"};
 openDetail(x.name+" · "+x.code,`<p>${title(x.industry)} · 独立观察，未创建订单。排名靠前仍可能因行业上限未入组。</p>
 <div class="stats">${stat("量价方向",labelsFlow[x.pressure])}${stat("融资参与相对强度",labelsFlow[x.participation])}${stat("融资买入占比",pct(x.f_fraction))}${stat("余额变化占成交额",pc(x.f_balance))}</div>
 <div class="note ${x._credit_alert?"warn":"plain"}">${x._credit_alert?"融资余额变化与买入、还款记录有差异，相关特征留空。":x.code.startsWith("sz.")?"深市仅能直接观察余额，未提供逐股还款字段。":"融资信息不能用来推断全部交易者的方向。"}</div>
 ${table(["组别","名次","与基线相比","行业上限后"],D.order.map(k=>tr([A[k],x["rank_"+k],num(x.rank_price-x["rank_"+k],0),x["member_"+k]?"入组":"未入组"])))}
 <p class="foot">当日五分钟成交方向 ${num(x.m_flow)}，尾盘半小时 ${num(x.m_tail_flow)}。以价格涨跌为成交额赋方向，不能识别下单者身份。${x._strict?"开高低收与日线精确吻合。":"开高低收未全部精确吻合，该记录不进严格子样本。"}</p>
 <details class="more"><summary>查看本周 49 项原始指标</summary>
 <p class="foot">显示股票当周指标值，不代表模型权重。高低方向用于统一排名。缺失值显示横线。</p>
 ${table(["类别","名称","原值","方向"],all.slice().sort((a,b)=>K[a].family.localeCompare(K[b].family)||a.localeCompare(b)).map(k=>tr([cats[K[k].family],title(K[k].name)+"<small>"+title(k)+"</small>",num(x[k],6),K[k].direction===1?"高优先":"低优先"])))}
 </details>`);
}
function exitAudit(){
 if(!D.exit_risk)return "";
 const rows=D.exit_risk.rows;
 const total=key=>rows.reduce((n,v)=>n+v[key],0);
 const measured=rows.filter(v=>v.matched>0);
 const note=measured.length?`<p class="note warn">有 ${total("locked")} 条在原定卖出日开盘跌停。${total("matched")} 条有后续合格开盘可比，其中 ${total("down")} 条毛收益更低。对比原定日按跌停开盘价计价，单只股票的最小差值为 ${pp(Math.min(...measured.map(v=>v.worst)))}。这个差值不能当作账户亏损。</p>`:"";
 return `<section id="exits" class="panel">${row("如果卖出当天没有可用开盘","复查 20 日主检验排除的股票周。买不进的仍跳过，卖不出的逐日往后查，遇到日线缺口或时期结束就停。",download("exits","逐条核对"))}
 ${table(["时期","原排除","入场受限","可延后计价","日线有缺口","期内未等到","最长延后交易日"],rows.map(v=>tr([D.samples[v.epoch],v.total,v.entry,v.late,v.gaps,v.pending,v.longest??"—"])))}
 ${note}
 <p class="foot">事后补入下一次符合规则的开盘，持有期随之变化。开盘价仅供估算，无法证明能成交。正式检验、扣费账户和模拟计划均保持原样。</p>
 <div class="downloads">${download("exit_effects","查看 49 项补入前后对照")}</div></section>`;
}
function exitFactor(k){
 if(!D.exit_risk)return "";
 const items=epochs.map(e=>D.exit_risk.effects.find(v=>v.epoch===e&&v.factor===k));
 return `<h3>延后卖出会改变排序吗</h3>
 <p>对已满足入场要求但退出受限的股票，补入同一时期内后续首次符合规则的开盘。部分持有期超过 20 日，补充检查不改变正式结论。</p>
 ${table(["时期","原控制后相关","补入后相关","有效周数变化","原前后组差","补入后组差"],items.map(v=>tr([D.samples[v.epoch],num(v.ic),num(v.ic_late),v.n+" → "+v.n_late,pc(v.spread),pc(v.spread_late)])))}`;
}
function audit(){
 const m=O.minute, f=O.financing, a=R.audit, control=R.diagnostics.regression;
 const egrid=O.epochs.map(e=>tr([D.samples[e.epoch],e.first+" 至 "+e.last,int(e.rows),e.weeks,int(e.n5),int(e.n20),e.weeks20]));
 const rejected=O.epochs.filter(e=>e.epoch!=="snapshot").map(e=>{
   const t=e.rejected["20"];return tr([D.samples[e.epoch],int(t.no_open||0),int(t.limit_up||0),int(t.limit_down||0),int((t.special_price_rule||0)+(t.risk_warning||0)),int(e.n20)]);
 });
 const blocks=epochs.flatMap(s=>S.calibration[s].map(z=>tr([D.samples[s],z.block+" 周",z.weeks,z.threshold,z.effective,num(z.critical,3,false)])));
 const cpu=D.cpu, timing=cpu?.searches.map(z=>z.seconds)||[];
 return `<section class="panel">${row("数据怎样进入研究","本地方案固定于 "+when(D.locked)+"，历史计算完成于 "+when(D.stamp)+"。",badge("历史复核","info"))}
 <ol class="points"><li><b>按当时可知信息排名。</b> 周末可见的量价、历史成分与行业。融资至少滞后一个交易日。下个交易日开盘起算，标签按执行日期分段，跨段收益留空。</li>
 <li><b>限定公式搜索范围。</b> 搜索只读取训练区已到期的 20 日结果。固定公式与方向后，才比较另外两个时期。这两段历史在之前的研究中已使用。</li>
 <li><b>执行限制单独核算。</b> 开盘端点剔除停牌、涨停买入、跌停卖出等限制。因子统计用调整后毛收益，账户用实际交易规则、费用和现金流水。</li></ol>
 ${table(["阶段","信号区间","股票周","信号周","5日有效","20日有效","20日到期周"],egrid)}
 <h3>20 日标签核对</h3>
 ${table(["阶段","缺开盘","涨停无法买","跌停无法卖","风险警示等","保留标签"],rejected)}
 <p class="foot">第一轮搜索只判断开盘有无交易。${when(D.clock.locked)} 补充按方向过滤的审查记录，原结果保留作追溯。当前页面只使用修正后、相同预算的一轮结果。</p>
 </section>
 ${exitAudit()}
 <div class="grid equal"><section class="panel">${row("五分钟行情","只取每周信号日的 48 根五分钟线。")}
 <div class="stats">${stat("实测股票日",int(m.rows))}${stat("通过核对",pct(m.coverage))}${stat("有效五分钟线",int(m.valid_bars))}</div>
 <p class="section">来自 <a target="_blank" rel="noopener noreferrer" href="https://baostock.com/mainContent?file=pythonAPI.md">BaoStock</a> 的原始记录共 ${int(m.raw_rows)} 根。信号日 ${int(m.rejected)} 条未通过，${int(m.strict_ohlc)} 条开高低收全部匹配。${title(m.definitions.quality)}</p><p class="foot">五分钟指标未直接使用分时高低价。仅保留完全吻合时的结果在各分时因子详情中单列。</p>
 ${D.minute_case?`<h3>哪些年份的分时记录较少？</h3>
 ${table(["信号年份","核对通过","开高低收精确吻合","不足 80% 的周"],D.minute_case.years.map(v=>tr([v.year,pct(v.rate),pct(v.strict/v.rows),v.insufficient+" / "+v.weeks])))}
 <p class="foot">低覆盖周按通过核对的股票比例计。某项还可能因无法计算而缺失。低于门槛时退回原排名。成交量、价和金额的差异不等于错单。</p>
 <div class="downloads">${download("minutes","逐周分市场")}${download("excluded","隔离明细")}<a href="alpha.md">三方抽查 ↗</a></div>`:""}
 </section>
 <section class="panel">${row("交易所融资资料",f.first+" 至 "+f.last)}
 <div class="stats">${stat("交易日",int(f.days))}${stat("融资行数",int(f.rows))}${stat("原始文件",int(f.files))}</div>
 <p class="section">来自 <a href="https://www.sse.com.cn/market/othersdata/margin/detail/" target="_blank" rel="noopener noreferrer">上交所</a> 和 <a href="https://www.szse.cn/disclosure/margin/margin/index.html" target="_blank" rel="noopener noreferrer">深交所</a>。要求 20 个交易日买入与成交额齐全，余额变化另需 21 日余额。沪市逐日余额变化减买入加还款的差异超过 100 元时，停用该股该窗口的余额指标。</p>
 <p class="foot">深市缺少逐股还款额，仅能观察余额。与六期重叠的 ${int(O.joined_credit.reduce((n,z)=>n+z.old_check_rows,0))} 条股票周记录已独立核对。</p>
 ${D.credit_case?`<p class="note warn">${D.credit_case.date} 的 ${D.credit_case.code} 融资买入额高于日线成交额。第二家行情与日线成交额一致，具体原因待核。该股受影响的 ${D.credit_case.excluded.length} 个信号周均未使用融资数据。</p><div class="downloads">${download("credit","分市场覆盖")}<a href="alpha.md">查看异常说明 ↗</a></div>`:""}</section></div>
 <section class="panel">${row("验证门槛和重复检验","以下都是历史研究，不能据此推断未来稳定盈利。")}
 <p class="section">${title(D.cfg.control)}</p><p>对每个时期共用同一份周历。每周至少 100 只且覆盖至少 80%，每个阶段至少 60 个有效周且占到期周的 80%。每种分块重抽 5,000 次，用所有合格因子的最大绝对标准化偏差校正同时区间。有效列排除方差为零和无法重抽的列。</p>
 ${table(["时期","分块","到期周","最低周数","有效列","95% 临界值"],blocks)}
 <p class="foot">两个时期的三种区间下界均须为正，前后组差也须均为正。没有对过去所有研究尝试做校正。不同状态、5 日、非重叠和严格子样本仅用于补充解释。</p>
 <p class="foot">独立回归核对 ${int(control.checked)} 项，其中 ${int(control.defined)} 项可计算，最大绝对差 ${Number(control.max_abs_error).toExponential(2)}。</p>
 </section>
 <section class="panel">${row("逐笔对账和本机复算","交易日、持仓、现金和费用按原账本口径核对。")}
 <div class="stats">${stat("历史账户",int(a.accounts))}${stat("模拟订单",int(a.orders))}${stat("持仓估值",int(a.marks))}${stat("最大对账误差",a.max_difference_fen+" 分")}</div>
 ${D.sql?`<p class="section">用 SQL 按原持仓、未复权日线和已记费用重估两套账本，共 ${int(D.sql.days)} 个账户交易日，金额最大相差 ${D.sql.error} 分，回撤最大绝对差 ${num(D.sql.dd,6,false)}。其中包含重复的基线和重叠窗口。对账只能验证计算，无法验证真实成交。</p>`:""}
 <p class="section">另有 ${int(R.increments.audit.accounts)} 个单项增量检验账户，在 ${when(R.increments.locked)} 固定补充口径。对账最大差额 ${R.increments.audit.max_difference_fen} 分。主组合的筛选规则保持不变。</p>
 <p class="section">六期可直接核对的 ${a.matched_controls} 项原价量账户结果完全吻合。连续账户和两年重启账户分别计算。每个时期从现金开始，不拼接两段收益。</p>
 ${cpu?`<p>本机 ${title(cpu.hardware.model)}，${cpu.hardware.cores} 核、${cpu.hardware.memory_gib} GB。三次 CPU 搜索约 ${Math.min(...timing).toFixed(2)}–${Math.max(...timing).toFixed(2)} 秒，不含下载、准备数据和账户重放。SciPy 和本机 PyTorch CPU 实现分别核过 ${int(cpu.torch_cpu.pairs_checked)} 项周相关值。</p>`:""}
 ${D.trees?((runs)=>{
    const t=runs.map(r=>r.seconds),p=runs.map(r=>r.peak_mib/1024),a=runs[0].models;
    return `<h3>模拟盘使用的模型能否在本机重训？</h3>
      <p>取 ${runs[0].fit} 的最后一次拟合。包含读取、特征计算、两套模型训练和评分核对，三轮各耗时 ${num(Math.min(...t),2,false)}–${num(Math.max(...t),2,false)} 秒，进程峰值内存 ${num(Math.min(...p),2,false)}–${num(Math.max(...p),2,false)} GiB。模型逐字节一致，模拟盘保持原版。</p>
      ${table(["模型","输入","训练样本","拟合当日评分","观察日评分与排名","最大评分差"],["price","combined"].map(k=>{
        const x=a[k];return tr([k==="price"?"原价量":"多因子",x.inputs,int(x.n),x.fit_prediction.rows+" 只",x.observation.rows+" 只",Math.max(x.fit_prediction.max_error,x.observation.max_error)]);
      }))}
      <p class="foot">复现只验证计算一致。可在本机运行 <code>.venv/bin/python -s quant.py alpha refit</code> 复查，无法由此判断盈利能力。</p>`;
 })(D.trees.runs):""}
 <p class="foot">当前页面是离线档案。查看实时状态请打开本机模拟盘，或在项目中运行 <code>.venv/bin/python -s quant.py alpha guard</code>。</p>
 <div class="downloads">${download("factors","因子汇总")}${download("search","搜索记录")}${download("weekly","周度统计")}${download("groups","分年与市况")}${download("comparison","连续账户")}${download("windows","两年窗口")}${download("curves","权益曲线")}${download("increments","逐项加入后")}${D.paper?download("observation","前瞻观察"):""}</div></section>`;
}


const screens={home,factors,mining,accounts,observe,audit};
function render(){
 $("#tabs").innerHTML=Object.keys(tabs).map(tablink).join("");
 $("#content").innerHTML=screens[state.tab]();
 if(state.tab==="home")draw();
 if(state.tab==="factors")factorList();
 if(state.tab==="mining")trialList();
 if(state.tab==="observe"&&D.paper)stockList();
}
function move(tab){
 if(!Object.hasOwn(tabs,tab))return;
 state.tab=tab;close();render();
 const curr=$("#tabs [aria-current]");
 $("#tabs").scrollLeft=Math.max(0,curr.offsetLeft-$("#tabs").offsetLeft-40);
 if($("#tabs").getBoundingClientRect().top<0)$("#tabs").scrollIntoView({block:"start"});
 try{if(location.hash!=="#"+tab)history.replaceState(null,"","#"+tab);}catch{}
}
function refreshList(target){
 if(["query","condition","family","order","fpage"].includes(target)){if(target!=="fpage")state.fpage=0;factorList();return;}
 if(["gen","ruling","operation","expression","gpage"].includes(target)){if(target!=="gpage")state.gpage=0;trialList();return;}
 if(["stock","universe","spage"].includes(target)){if(target!=="spage")state.spage=0;stockList();return;}
 render();
}
document.addEventListener("input",e=>{
 if(e.target.type!=="search"||!Object.hasOwn(state,e.target.id))return;
 state[e.target.id]=e.target.value; refreshList(e.target.id);
});
document.addEventListener("change",e=>{
 if(e.target.tagName!=="SELECT"||!Object.hasOwn(state,e.target.id))return;
 state[e.target.id]=e.target.value;refreshList(e.target.id);
});
document.addEventListener("click",e=>{
 const b=e.target.closest("button[data-act]");if(!b)return;
 const {act,value}=b.dataset;
 if(act==="tab"){move(value);return;}
 if(act==="familyGo"){Object.assign(state,{family:value,query:"",condition:"all",fpage:0});move("factors");return;}
 if(act==="factor"){showFactor(value);return;}
 if(act==="stockDetail"){stockDetail(value);return;}
 if(act==="trial"){trialDetail(value);return;}
 if(act==="generation"){state.gen=state.gen===value?"all":value;state.gpage=0;render();$("#glist").closest("section").scrollIntoView({block:"start"});return;}
 if(act==="pick"){state.arm=value;render();return;}
 if(!Object.hasOwn(state,act))return;
 state[act]=["fpage","gpage","spage","h"].includes(act)?Number(value):value;
 if(act==="watchArm")state.spage=0;
 refreshList(act);
});
$("#details .close").addEventListener("click",close);
$("#details").addEventListener("click",e=>{
 const r=e.currentTarget.getBoundingClientRect();
 if(e.target===e.currentTarget&&(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom))close();
});
function fitColumns(){
 for(const box of document.querySelectorAll(".tablebox")){
  const wide=box.scrollWidth>box.clientWidth+1;
  box.classList.toggle("wide",wide);
  box.classList.toggle("pin",wide&&box.querySelector("th").offsetWidth<box.clientWidth*0.48);
 }
}
let frame;
function fitSoon(){cancelAnimationFrame(frame);frame=requestAnimationFrame(fitColumns);}
const changes=new MutationObserver(fitSoon);
for(const target of [$("#content"),$("#dialogbody")])changes.observe(target,{childList:true,subtree:true});
document.addEventListener("toggle",fitSoon,true);
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{draw();fitColumns();},100);});
window.addEventListener("hashchange",()=>move(location.hash.slice(1)));
if(Object.hasOwn(tabs,location.hash.slice(1)))state.tab=location.hash.slice(1);
top();render();
})();
