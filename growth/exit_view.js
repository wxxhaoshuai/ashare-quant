// A separate paired view for weekly target exits. It cannot change the primary table.
const exitData=D.exit_diagnostic||[];
let exitArm=exitData.some(r=>r.id===asked[1])&&exitAsked?asked[1]:"peaks_leader";
let exitKey=exitAsked?asked[3]:"",exitCurve=null,exitMarker=null;
const exitChoice=()=>exitData.find(r=>r.id===exitArm)||exitData[0];

function saveExit(){
 if(exitData.length)history.replaceState(null,"","#"+["exit",exitArm,mode,exitKey].join("/"));
}
function unpackFen(payload){
 const b=Uint8Array.from(atob(payload),v=>v.charCodeAt(0));
 const view=new DataView(b.buffer);
 return Array.from({length:b.length/4},(_,i)=>view.getUint32(i*4,true));
}
function exitSeries(e){
 if(!e.signal){
   const source=e.original||D.results[exitArm][mode].rows[e.index].path;
   const path=unpackFen(source),n=path.length,days=D.dates.slice(e.start,e.start+n);
   if(path[0]!==1e8||path.at(-1)!==e.after||days.at(-1)!==windows[e.index].last)throw new Error("未触发账户的日期或金额有误");
   return {before:path,after:path,days,n,record:e}
 }
 const before=unpackFen(e.original),after=before.slice(0,e.first).concat(unpackFen(e.replacement));
 const n=before.length,days=D.dates.slice(e.start,e.start+n);
 if(after.length!==n||days[e.first]!==e.date||days[e.first-1]!==e.signal||
   e.prior_fen!==before[e.first-1]||e.before!==before[n-1]||e.after!==after[n-1]||
   e.after!==e.end_cash_fen+e.end_market_fen+e.end_pending_fen)
    throw new Error("退出图表与触发日不一致");
 return {before,after,days,n,record:e}
}
function availableStarts(a){
 return [...a.events,...(a.unchanged||[])].sort((left,right)=>left.key.localeCompare(right.key))
}
function exitPicks(a,all){
 const sort=[...all].sort((x,y)=>x.after-y.after);
 return {first:a.events[0]?.key,worst:sort[0].key,median:sort[Math.floor(sort.length/2)].key,last:all.at(-1).key}
}
function exitGrid(rows,active,passed){
 let grid='<span class="month">起点</span>';
 for(let i=1;i<=12;i++)grid+='<span class="month">'+i+' 月</span>';
 for(const r of rows){
   const year=r.key.slice(0,4),month=Number(r.key.slice(-2));
   if(month===1)grid+='<span class="year">'+year+'</span>';
   const ret=r.after/1e8-1,hit=passed.includes(r.key);
   const title=r.key+' 入场，'+(r.signal?'触发退出':'未触发')+'，收益 '+pct(ret)+'，含开盘回撤 '+pct(r.open_dd,2,false)+(hit?'，达标':'，未达标');
   const cls=(hit?'hit':ret<0?'loss':ret>=.5?'rich':'')+(r.open_dd>.25?' risky':'');
   grid+='<button class="'+cls+'" title="'+title+'" aria-label="'+title+'" data-exit-month="'+r.key+'" data-month="'+month+'月" aria-pressed="'+(active===r.key)+'">'+pct(ret,1)+'</button>';
 }
 el("exitCalendar").innerHTML=grid;
}
function sharedPeriod(){
 const data=D.episodes?.results[exitChoice().id]?.[mode],span=data?.interval;
 el("shared").hidden=!span;
 if(!span){el("sharedPlot").replaceChildren();return}
 el("sharedTitle").textContent=data.hits.length+" 个达标账户共同经历 "+span.sessions+" 个交易日，贡献两年净利润的中位数为 "+pct(span.share,1,false);
 el("sharedReason").textContent="从最晚起点的前一日收盘（"+span.anchor+"）到最早退出信号或到期日（"+span.last+"）统一从 0% 起算。这段时间的净收益中位数为 "+pct(span.gain)+"，沪深 300 全收益为 "+pct(span.benchmark)+"。";
 el("sharedEvidence").textContent=span.pairs+" 对账户的股票仓位重合度中位数为 "+pct(span.common_equity,1,false)+"。每天逐股取两个账户中较低的权重并加总，再对整段取平均，现金不计入。"+
   (span.correlation==null?"":"同期日收益相关系数中位数为 "+span.correlation.toFixed(4)+"。");
 el("sharedRange").max=span.sessions;el("sharedRange").value=span.sessions;
 drawShared();
}
function drawShared(){
 const area=el("shared");
 if(area.hidden||!area.open)return;
 const host=el("sharedPlot"),w=Math.floor(host.getBoundingClientRect().width),h=208;
 if(w<160)return;
 const r=D.episodes.results[exitChoice().id][mode].interval,s=r.band,n=r.sessions;
 const low=Math.floor(Math.min(...s.low,...s.index)*10),hi=Math.ceil(Math.max(...s.high,...s.index)*10);
 const x=i=>42+(w-55)*i/n,y=v=>14+(hi-10*v)*(h-49)/Math.max(1,hi-low);
 const dots=seq=>seq.map((v,i)=>x(i).toFixed(2)+","+y(v).toFixed(2));
 const label=(a,b,t,side)=>'<text x="'+a+'" y="'+b+'" text-anchor="'+side+'">'+t+'</text>';
 let svg='<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="达标账户在共同区间的累计收益范围、中位数和基准">';
 for(let i=low;i<=hi;i+=Math.max(1,Math.ceil((hi-low)/5))){
   const yy=y(i/10);svg+='<path d="M42,'+yy+'H'+x(n)+'" stroke="#dfebe8"/>'+label(36,yy+4,i*10+"%","end");
 }
 const start=D.dates.indexOf(r.anchor),marks=w<470?2:5;
 for(let j=0;j<marks;j++){
   const i=Math.round(j*n/(marks-1));svg+=label(x(i),h-10,D.dates[start+i].slice(0,7),j===0?"start":j===marks-1?"end":"middle");
 }
 svg+='<polygon points="'+dots(s.high).concat(dots(s.low).reverse()).join(" ")+'" fill="#a7decd" opacity=".8"/>';
 for(const [key,color] of [["index","#7387a1"],["middle","#006c61"]])
   svg+='<polyline points="'+dots(s[key]).join(" ")+'" fill="none" stroke="'+color+'" stroke-width="1.8"/>';
 const i=Number(el("sharedRange").value);
 svg+='<path d="M'+x(i)+',10V'+(h-35)+'" stroke="#627c7b" stroke-dasharray="2 3"/><circle cx="'+x(i)+'" cy="'+y(s.middle[i])+'" r="3.5" fill="#006c61" stroke="white"/></svg>';
 host.innerHTML=svg;
 el("sharedAxis").innerHTML="<b>"+D.dates[start+i]+"</b><span>范围 "+pct(s.low[i])+" 至 "+pct(s.high[i])+"</span><span>中位 "+pct(s.middle[i])+"</span><span>指数 "+pct(s.index[i])+"</span>";
 el("sharedRange").setAttribute("aria-valuetext",el("sharedAxis").innerText);
}
el("sharedRange").addEventListener("input",drawShared);
el("shared").addEventListener("toggle",drawShared);
new ResizeObserver(drawShared).observe(el("sharedPlot"));
function drawExit(){
 el("jumpExit").hidden=el("exitStudy").hidden=!exitData.length;
 if(!exitData.length)return;
 const spec=exitChoice(),a=spec.modes[mode],s=a.summary,o=spec.openOverlap;
 sharedPeriod();
 const full=a.fullOpen, fine=spec.id==="peaks_leader"&&D.minute?.[mode];
 const unclear=full.within&&(fine?fine.upper>.25:!full.upper_within);
 const openings=a.postOpen.hits;
 const fixed=a.fixed.filter(r=>openings.includes(r.key)).length;
 choices(el("exitArm"),spec.id,exitData.map(r=>[r.id,r.name]));
 choices(el("exitMode"),mode,plan.scenarios.map(k=>[k,policies[k]]));
 const cell=(k,v,sub,style="")=>'<div><dt>'+k+'</dt><dd class="'+style+'">'+v+'</dd><small>'+sub+'</small></div>';
 el("exitStats").innerHTML=cell("含开盘达标次数",a.priorOpen.hits.length+" → "+openings.length,"原策略与退出后，各 73 段")+
    cell("退出后中位收益",pct(s.median),s.loss_count+" 个起点亏损",signed(s.median))+
    cell("固定四段达标",fixed+" / 4","含开盘，同一执行情形")+
    cell("连续回撤含开盘",pct(full.drawdown,2,false),!full.within?"回撤超限，仍淘汰":unclear?"盘中仍可能超限":"收盘为 "+pct(a.risk,2,false),!full.within?"fail":unclear?"uncertain":"pass");
 el("exitContext").classList.toggle("breach",!o.open_ok);
 el("exitContext").textContent="计入开盘估值后，三种执行情形下"+(o.common.length?
    "都能达标的起始月份有 "+o.common.length+" 个，其中最多选出 "+o.distinct.length+" 段互不重叠的两年。共同起点为 "+o.common.join("、")+"。":
    "没有同一个入场月份能全部达标。")+
    "三本连续账户中开收盘最大回撤为 "+pct(o.worst,2,false)+(o.open_ok?"。":"，仍超过 25% 上限。");
 const p=a.periods;
 el("exitSample").textContent=p?
   (p.first?"当前情形的达标起点在 "+p.first+" 至 "+p.last+"。":"")+
   "单看 2021-01 至 2023-01 入场的 "+p.n_later+" 段，"+p.later_hits+" 段达标、"+p.later_losses+" 段亏损，两年收益中位数 "+pct(p.later_median)+"。这是事后分段观察。":"";
 el("exitBound").classList.toggle("warn",!full.within||unclear);
 el("exitBound").textContent="按"+policies[mode]+"，八年连续回撤的日线保守上界为 "+pct(full.upper,3,false)+"。"+
    (fine?"对 2021-02-18 增加五分钟快照后，模拟区间为 "+pct(fine.lower,3,false)+" 至 "+pct(fine.upper,3,false)+"，"+fine.result+"。":
        !full.within?"首次越线在 "+full.first_breach.join(" ")+"。":!full.upper_within?"日线不足以排除盘中越线。":"该模拟上界未超 25%。");
 if(fine){
   if(fine.one_minute)el("exitBound").append("疑点集中在 09:30 至 09:35。另一来源有 "+fine.one_minute.different+" 只股票的日内最高价不符，未采用其一分钟行情。");
   const link=document.createElement("a");link.href="growth_minutes.json";link.textContent="查看五分钟复核";
   el("exitBound").append(link);
   if(fine.one_minute){
     const audit=document.createElement("a");audit.href="growth_intraday.json";audit.textContent="一分钟来源核对";
     el("exitBound").append(audit);
   }
 }
 el("exitCaveat").textContent=a.events.length+" 个起点触发退出，"+a.below+" 个退出后期末权益低于目标。"+
   "若只看收盘，原有 "+a.baseline+" 个达标，退出后有 "+s.hits+" 个，其中 "+a.cash+" 个已卖完、现金达到目标。"+
   "未触发的账户沿用原账。连续八年未设置翻倍退出。";
 el("exitPeriods").innerHTML=a.fixed.map(r=>'<div class="'+(openings.includes(r.key)?"success":"")+'"><dt>'+r.key.slice(0,4)+" 年起 · "+(openings.includes(r.key)?"达标":r.open_dd>.25?"超限":"未翻倍")+
   '</dt><dd><b class="'+signed(r.total)+'">'+pct(r.total)+'</b><small>含开盘 '+pct(r.open_dd,2,false)+'</small></dd></div>').join("");
 const all=availableStarts(a);
 el("exitPeriodGrid").hidden=all.length!==73;
 el("exitExport").hidden=el("exitCase").hidden=!all.length;
 if(!all.length){
   exitCurve=exitMarker=null;exitKey="";el("exitKey").replaceChildren();el("exitPlot").replaceChildren();return;
 }
 const picks=exitPicks(a,all);
 const pick=all.find(e=>e.key===exitKey)||a.events[0]||all.find(e=>e.key===picks.median);
 exitKey=pick.key;
 choices(el("exitKey"),exitKey,all.map(r=>[r.key,r.key+" · "+pct(r.after/1e8-1,1)+" · "+(r.signal?"已触发":"未触发")]));
 document.querySelectorAll("[data-exit-pick]").forEach(b=>{
   const k=picks[b.dataset.exitPick];b.hidden=!k;b.setAttribute("aria-pressed",k===exitKey);
 });
 exitGrid(all,exitKey,openings);
 exitCurve=exitSeries(pick);
 const same=!pick.signal;
 const start=exitCurve.days[0],end=exitCurve.days.at(-1);
 el("exitTitle").textContent=same?"本段未触发退出":"同一笔本金的两条路径";
 el("exitLabel").textContent=start+" 起算，至 "+end+"，两年净收益 "+pct(pick.after/1e8-1)+"，"+(openings.includes(pick.key)?"含开盘达标。":pick.open_dd>.25?"含开盘回撤超限。":"期末未翻倍。");
 el("exitOldLegend").hidden=same;
 el("exitLegend").textContent=same?"两条路径重合":"尝试退出";
 el("exitExport").textContent=same?"导出本段净值 CSV":"导出两条路径 CSV";
 const item=(k,v)=>'<div><dt>'+k+'</dt><dd>'+v+'</dd></div>';
 if(same){
   el("exitCosts").innerHTML=item("两年末权益",money(pick.after))+item("收盘最大回撤",pct(pick.drawdown,2,false))+
     item("含开盘最大回撤",pct(pick.open_dd,2,false))+item("日线保守上界",pct(pick.upper,3,false));
   el("exitSignal").textContent=(pick.touch?"曾在 "+pick.touch+" 收盘翻倍，但没有在本段内能执行的退出信号。":"本段收盘权益没有达到 200 万元。")+"原策略与退出对照的逐日权益一致。";
   el("exitDay").max=exitCurve.n-1;el("exitDay").value=exitCurve.n-1;plotExit();return;
 }
 el("exitCosts").innerHTML=item("周信号日权益",money(pick.prior_fen))+item("退出交易费用与滑点",money(pick.exit_cost_fen))+
    item("继续策略的期末权益",money(pick.before))+item("尝试退出的期末权益",money(pick.after))+
    item("原回撤含开盘",pct(pick.old_open_dd,2,false))+item("退出后回撤含开盘",pct(pick.open_dd,2,false))+
    item("退出后期末现金",money(pick.end_cash_fen))+item("退出后期末持仓与应收",money(pick.end_market_fen+pick.end_pending_fen));
 el("exitSignal").textContent=pick.signal+" 收盘确认，"+pick.date+" 开盘起尝试卖出。共申请 "+pick.sale_attempts+" 笔，拒绝 "+pick.sale_rejections+" 笔。"+
    (pick.flat?pick.flat+" 首次空仓。":"到期仍未全部卖出。")+"截至 "+exitCurve.days.at(-1)+"，继续原策略"+(a.priorOpen.hits.includes(pick.key)?"达标":"未达标")+"，尝试退出"+(openings.includes(pick.key)?"达标":"未达标")+"。";
 el("exitDay").max=exitCurve.n-1;el("exitDay").value=pick.first;
 plotExit();
}
function plotExit(){
 if(!exitCurve)return;
 const {before,after,n,days,record}=exitCurve,host=el("exitPlot");
 const width=Math.max(224,Math.floor(host.getBoundingClientRect().width)),mobile=width<550;
 const height=mobile?244:272,x0=mobile?44:52,x1=width-9,y0=26,y1=height-32;
 const lo=Math.max(0,Math.floor(Math.min(...before,...after)/25e6-0.1)*25);
 const hi=Math.ceil(Math.max(...before,...after,200e6)/25e6+0.15)*25;
 const stride=hi-lo>150?50:25;
 const x=i=>x0+(x1-x0)*i/(n-1),y=v=>y1-(v/1e6-lo)/(hi-lo)*(y1-y0);
 const line=(xa,ya,xb,yb,c,d="")=>'<line x1="'+xa+'" y1="'+ya+'" x2="'+xb+'" y2="'+yb+'" stroke="'+c+'" stroke-dasharray="'+d+'"/>';
 const label=(xx,yy,text,align)=>'<text x="'+xx+'" y="'+yy+'" text-anchor="'+align+'">'+text+'</text>';
 const series=(values,from,to,color,pen)=>{
   let p="";
   for(let i=from;i<=to;i++)p+=(i===from?"M":"L")+x(i).toFixed(2)+","+y(values[i]).toFixed(2);
   return '<path d="'+p+'" fill="none" stroke="'+color+'" stroke-width="'+pen+'" stroke-linecap="round" stroke-linejoin="round"/>';
 };
 const same=!record.signal,i=same?0:record.first-1,trigger=x(i);
 let svg='<svg width="'+width+'" height="'+height+'" viewBox="0 0 '+width+' '+height+'" role="img" aria-label="继续原策略与确认翻倍后尝试退出的模拟权益对比">';
 if(!same)svg+='<rect x="'+trigger+'" y="'+y0+'" width="'+(x1-trigger)+'" height="'+(y1-y0)+'" fill="#f0f8f5"/>';
 for(let v=Math.ceil(lo/stride)*stride;v<=hi;v+=stride){
   const yy=y(v*1e6);svg+=line(x0,yy,x1,yy,"#dce7e4")+label(x0-6,yy+4,v+"万","end");
 }
 const ticks=mobile?3:6;
 for(let j=0;j<ticks;j++){
   const k=Math.round((n-1)*j/(ticks-1));
   svg+=label(x(k),height-8,days[k].slice(0,7),!j?"start":j===ticks-1?"end":"middle");
 }
 svg+=line(x0,y(200e6),x1,y(200e6),"#a26014","5 3");
 if(!same)svg+=line(trigger,y0,trigger,y1,"#6b978e","3 3")+
   label(Math.max(x0+44,Math.min(x1-48,trigger)),15,"退出信号","middle")+
   series(before,0,n-1,"#7387a1",1.8);
 svg+=series(after,i,n-1,"#006c61",2.3);
 svg+='<g id="exitMarker" pointer-events="none">'+line(0,y0,0,y1,"#61847c","2 3")+
   '<circle id="exitOld" r="3.5" fill="#7387a1" stroke="white"/><circle id="exitNew" r="4" fill="#006c61" stroke="white"/></g></svg>';
 host.innerHTML=svg;exitMarker={x,y,x0,x1};
 readExitDay(Number(el("exitDay").value));
}
function readExitDay(index){
 if(!exitCurve||!exitMarker)return;
 const {before,after,days,n}=exitCurve,i=Math.min(n-1,Math.max(0,index));
 el("exitDay").value=i;
 el("exitMarker").setAttribute("transform","translate("+exitMarker.x(i)+",0)");
 el("exitOld").setAttribute("cy",exitMarker.y(before[i]));
 el("exitNew").setAttribute("cy",exitMarker.y(after[i]));
 el("exitReadout").innerHTML="<b>"+days[i]+"</b>"+(exitCurve.record.signal?"<span>原策略 "+money(before[i])+"</span><span>尝试退出 <b>"+money(after[i])+"</b></span>":"<span>两条路径均为 <b>"+money(after[i])+"</b></span>");
 el("exitDay").setAttribute("aria-valuetext",el("exitReadout").innerText);
}
function exitPointer(e){
 if(!exitCurve||!exitMarker||(e.pointerType==="touch"&&e.type==="pointermove"&&!e.buttons))return;
 const xx=e.clientX-el("exitPlot").getBoundingClientRect().left;
 readExitDay(Math.round((xx-exitMarker.x0)/(exitMarker.x1-exitMarker.x0)*(exitCurve.n-1)));
}
function exportExit(){
 if(!exitCurve)return;
 const {before,after,days,record}=exitCurve;
 const lines=["日期,策略,情形,入场月,原策略权益_元,尝试退出权益_元,退出信号,首次尝试卖出"];
 days.forEach((d,i)=>lines.push([d,exitChoice().name,policies[mode],record.key,(before[i]/100).toFixed(2),(after[i]/100).toFixed(2),
   d===record.signal?"是":"",d===record.date?"是":""].join(",")));
 saveCSV(lines,"exit-"+exitArm+"-"+mode+"-"+exitKey+".csv");
}
el("exitArm").addEventListener("change",e=>{exitArm=e.target.value;drawExit();saveExit()});
el("exitMode").addEventListener("change",e=>{mode=e.target.value;render();saveExit()});
el("exitKey").addEventListener("change",e=>{exitKey=e.target.value;drawExit();saveExit()});
el("exitJump").addEventListener("click",e=>{
 const b=e.target.closest("[data-exit-pick]");if(!b)return;
 const a=exitChoice().modes[mode];exitKey=exitPicks(a,availableStarts(a))[b.dataset.exitPick];drawExit();saveExit();
});
el("exitCalendar").addEventListener("click",e=>{
 const b=e.target.closest("[data-exit-month]");if(!b)return;
 exitKey=b.dataset.exitMonth;drawExit();saveExit();toSection("exitSamples");
});
el("exitDay").addEventListener("input",e=>readExitDay(Number(e.target.value)));
el("exitPlot").addEventListener("pointermove",exitPointer);
el("exitPlot").addEventListener("pointerdown",exitPointer);
el("exitExport").addEventListener("click",exportExit);
el("jumpExit").addEventListener("click",e=>{e.preventDefault();saveExit();toSection("exitStudy")});
new ResizeObserver(()=>plotExit()).observe(el("exitPlot"));
