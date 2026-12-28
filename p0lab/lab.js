"use strict";
(() => {
  const $ = s => document.getElementById(s);
  const d = JSON.parse($("dataset").textContent);
  const c = {factor:"y_lead",variant:"slow",epoch:"recent",mode:"standard",reference:"avg4"};
  const E = {validation:"2022–24",recent:"2025–26"};
  const LABEL={standard:"标准成本",double:"双倍成本",prefunded:"预留现金"};
  const colors={primary:"#096959",price:"#92682b",avg4:"#7066b2"};
  const text = (id,v) => {$(id).textContent=v};
  const format=(n,digits=2)=>Math.abs(n).toLocaleString("zh-CN",{minimumFractionDigits:digits,maximumFractionDigits:digits});
  const sign=n=>n===0?"":n<0?"−":"+";
  const pct=(n,signed=true)=>n==null?"—":(signed?sign(n):"")+format(n*100)+"%";
  const money=(n,signed=true)=> (signed?sign(n):"")+format(n/100);
  const dec=n=>n==null?"—":sign(n)+format(n,4);
  const selected=()=> (c.variant==="slow"?"s_":"")+c.factor;
  const account=(arm=selected(),e=c.epoch,m=c.mode)=>d.account.find(x=>x.arm===arm&&x.sample===e&&x.scenario===m);
  const delta=(k=selected(),ref=c.reference)=>d.delta.find(v=>v.arm===k&&v.reference===ref&&v.mode===c.mode&&v.epoch===c.epoch);
  const setOption=(el,v,t)=>el.add(new Option(t,v));
  for(const name of d.cases)setOption($("factor"),name,d.names[name]);

  function buttons(){
    for(const id of ["epoch","variant"])for(const b of $(id).querySelectorAll("button")){
      b.setAttribute("aria-pressed",String(b.dataset.key===c[id]));
    }
    $("mode").value=c.mode;
    $("factor").value=c.factor;
    const ref=$("reference");
    ref.replaceChildren();
    if(c.variant==="slow"){
      setOption(ref,"avg4","对四期价量");
      setOption(ref,"price","对原价量");
      setOption(ref,c.factor,"对本项当期版");
    }else{
      c.reference="price";
      setOption(ref,"price","对原价量");
    }
    ref.value=c.reference;
  }

  let view;
  function chart(){
    const n=d.nav[c.epoch];
    const row=account(), code=selected();
    const width=Math.max(190,$("plot").clientWidth),height=$("plot").clientHeight;
    const thin=width<465;
    const series=[["price","原价量",colors.price],...(c.variant==="slow"?[["avg4","四期价量",colors.avg4]]:[]),[code,"加入因子",colors.primary]];
    const bag=series.map(([id,label,color])=>({id,label,color,path:n.arms[id][c.mode].map(z=>(z-1e8)/1e8)}));
    const vals=bag.flatMap(o=>o.path);
    const target=(Math.max(...vals)-Math.min(...vals))/4;
    const step=[.01,.02,.025,.05,.075,.10,.125,.15,.2,.25,.5,1].find(x=>x>=target)||1;
    const low = Math.floor(Math.min(...vals)/step)*step;
    const high = Math.ceil(Math.max(...vals)/step)*step || (low<0?0:step);
    const x0=thin?42:47, right=width-8, top=11, floor=height-25, end=n.dates.length-1;
    const X=i=>x0+i*(right-x0)/end, Y=v=>floor-(v-low)*(floor-top)/(high-low);
    const node=(tag,props,body="")=>"<"+tag+" "+Object.entries(props).map(([k,v])=>k+'="'+v+'"').join(" ")+">"+body+"</"+tag+">";
    const line=(x1,y1,x2,y2,col)=>node("line",{x1,y1,x2,y2,stroke:col,"stroke-width":1});
    const label=(x,y,t,anchor)=>node("text",{x,y,"text-anchor":anchor},t);
    let source="";
    for(let v=low;v<=high+1e-8;v+=step){
      const y=Y(v), anchor=Math.abs(v)<1e-7;
      source+=line(x0,y,right,y,anchor?"#b9cbc4":"#e4ece7");
      source+=label(x0-7,y+3.6,Math.round(v*1000)/10+"%","end");
    }
    const ticks=thin?3:6;
    for(let i=0;i<ticks;i++){
      const idx=Math.max(1,Math.round(i*end/(ticks-1)));
      source+=label(X(idx),height-5,n.dates[idx].slice(0,7).replace("-","."),i===0?"start":i===ticks-1?"end":"middle");
    }
    for(const item of bag){
      let points=item.path.map((v,i)=>X(i).toFixed(2)+","+Y(v).toFixed(2)).join(" ");
      source+=node("polyline",{points,stroke:item.color,"stroke-width":item.id===code?2.25:1.45,"stroke-linejoin":"round",fill:"none",opacity:item.id===code?1:.86});
      source+=node("circle",{cx:X(end),cy:Y(item.path[end]),r:3.2,fill:item.color,stroke:"white"});
    }
    $("graph").setAttribute("viewBox","0 0 "+width+" "+height);
    $("graph").innerHTML=source+"<g id='cursor'></g>";
    $("legend").innerHTML=bag.slice().reverse().map(x=>'<span><i style="border-color:'+x.color+'"></i>'+x.label+'<b style="color:'+x.color+'">'+pct(x.path[end])+'</b></span>').join("");
    text("duration",row.first.replaceAll("-",".")+" – "+row.last.replaceAll("-","."));
    view={n,end,bag,x0,right,X,Y,line,node,top,floor,idx:end};
    marker(end);
  }

  function marker(i){
    if(!view)return;
    const {n,end,bag,X,Y,line,node,top,floor}=view;
    view.idx=Math.min(end,Math.max(0,i));
    const t=view.idx;
    const at=X(t);
    $("cursor").innerHTML=t===end?"":line(at,top,at,floor,"#809c91")+bag.map(q=>node("circle",{cx:at,cy:Y(q.path[t]),r:3.9,stroke:"white",fill:q.color})).join("");
    text("values",n.dates[t]+"  ·  "+bag.slice().reverse().map(q=>q.label+" "+pct(q.path[t])).join("  /  "));
  }

  function attribution(){
    const row=account(),diff=delta(),matched=c.variant==="slow"?"四期价量":"原价量";
    const ref=c.reference===c.factor?"本项当期版":d.names[c.reference];
    const v=diff.net_difference_fen;
    $("edge").innerHTML='<strong class="'+(v>=0?"pos":"neg")+'" data-fen="'+v+'">'+money(v)+' <span>元</span></strong><small>相对'+ref+'，净收益相差 '+sign(v)+format(v/1e6)+' 个百分点</small>';
    const parts=[["价差变化",diff.price_difference_fen],["股息变化",diff.dividend_difference_fen],["成本节省",diff.saved_fen]];
    const largest=Math.max(1,...parts.map(p=>Math.abs(p[1])));
    $("parts").innerHTML=parts.map(([name,fen])=>{
      const size=Math.abs(fen)*49/largest;
      return '<div class="part"><span>'+name+'</span><div aria-hidden="true"><i style="background:'+(fen<0?"#c5775a":"#428979")+';left:'+(fen<0?50-size:50)+'%;width:'+size+'%"></i></div><b data-fen="'+fen+'">'+money(fen)+'</b></div>';
    }).join("");
    text("turn",format(row.turnover)+" 倍");
    text("risk",pct(row.upper,false));
    text("cost",format(row.cost_fen/100,0)+" 元");
    const active=d.checks[selected()].use[c.epoch].active;
    $("fallback").hidden=active>0;
    text("fallback","本段没有达到覆盖门槛的周，组合沿用"+matched+"。任何相对其他方案的差额均不能归功于该因子。");
    text("periodName",E[c.epoch]+" · "+LABEL[c.mode]);
    const first=pct(account("price").total),slow=pct(account("avg4").total),last=pct(row.total);
    let msg = "原价量为 "+first+"，"+(c.variant==="slow"?"仅做四期平均为 "+slow+"，":"")+"加入「"+d.names[c.factor]+"」后为 "+last+"。";
    if(c.reference===c.factor)msg+="这里同时改变了基线和信号的平滑方式，只用于对照。";
    else if(c.mode==="prefunded")msg+="买入只动用本轮卖出前已有的现金。";
    else if(c.variant==="slow")msg+="判断因子本身的增量，还要和仅做四期平均的价量对照比较。";
    else msg+="当期版只与同一时期、同一成本下的原价量比较。";
    text("plain",active>0?msg:"沿用"+matched+"的累计净收益为 "+last+"。这里没有足够的样本来判断信号优劣。");
  }


  function table(){
    const ids=["price","avg4",...d.cases.flatMap(k=>[k,"s_"+k])];
    text("tableMode",LABEL[c.mode]);
    $("matrix").innerHTML=ids.map(id=>{
      const rows=d.dates.map(e=>account(id,e));
      const cand=Boolean(d.checks[id]), picked=id===selected(), empty=cand&&!d.checks[id].coverage;
      const attr=picked?' class="active"':cand?'':' class="control"';
      const status=v=>!cand||empty?"—":v?"是":"否";
      const title=cand?'<button class="key" data-arm="'+id+'" aria-pressed="'+picked+'">'+d.names[id]+'</button>'+(empty?"<small>未启用</small>":""):d.names[id];
      return '<tr'+attr+' data-id="'+id+'"><td>'+title+'</td>'+rows.map(r=>'<td data-net="'+r.net_fen+'">'+pct(r.total)+'</td>').join("")+
          '<td>'+status(rows.every(r=>r.net_fen>0))+'</td><td>'+status(rows.every(r=>r.net_fen>account("price",r.sample).net_fen))+'</td></tr>';
    }).join("");
  }

  function gates(){
    const id=selected(), q=d.checks[id], cover=d.dates.map(e=>q.use[e].active+"/"+q.use[e].weeks),non=q.coverage;
    text("current",d.names[id]);
    const loss=d.dates.flatMap(e=>["standard","double"].map(m=>account(id,e,m))).filter(row=>row.net_fen<=0);
    const issues=loss.length?loss.map(x=>E[x.sample]+" "+LABEL[x.scenario]+" "+pct(x.total)).join("，")+"。":"";
    const stress=d.stress.find(x=>x.arm===id&&x.epoch===c.epoch&&x.reference==="price");
    const rank=d.stats.find(x=>x.factor===id&&x.epoch===c.epoch);
    const own=q.references.price.positive_years,better=q.references.price.winning_years;
    const lines=[
      [q.coverage,"有效覆盖", "前段和后段分别启用 "+cover.join("、")+" 周，要求各达到 80%。"],
      [q.rank,"选股排序", non?"两段中至少有一段未通过。当前时段有 "+rank.valid+" / "+rank.weeks+" 周可计算控制后的相关性。":"行业内合格股票不足，无法判断排序。"],
      [q.account,"扣费和风险",non?issues+"各段都要盈利、跑赢所需对照，且两项回撤均不超过 25%。":"仅沿用对照，不将其结果算作新信号的成绩。"],
      [q.increment,"相对收益",non?"扣费后的每周收益增量，未能在所有要求的同时区间中保持下界为正。":"相对匹配对照没有差异，无法估计增量区间。"],
      [q.extra,"额外压力检验",non?"五个年度中 "+own+" 年盈利，"+better+" 年胜原价量，分别至少需 4 年。"+E[c.epoch]+" 标准成本剔除最佳周后为 "+pct(stress.after_drop)+"。":"未启用的版本没有可归因于新信号的成绩。"],
    ];
    $("gateList").innerHTML=lines.map(([ok,title,why])=>'<div class="gate '+(ok?"pass":"fail")+'"><i aria-label="'+(ok?"通过":"未通过")+'">'+(ok?"✓":"×")+'</i><div><b>'+title+'</b><small>'+why+'</small></div></div>').join("");
    const show=(x,f)=>x.low13==null?"无法估计":"["+f(x.low13)+"，"+f(x.high13)+"]";
    const mode=c.mode==="prefunded"?"standard":c.mode;
    const inc=d.intervals.find(x=>x.arm===id&&x.reference===c.reference&&x.mode===mode&&x.epoch===c.epoch);
    $("stats").innerHTML="<p><b>20 日排序</b>　"+E[c.epoch]+" 控制行业、对应价量、成交额、波动、动量和换手后，相关系数均值 "+dec(rank.residual)+"，区间 "+show(rank,dec)+"。前后两组等权毛收益之差为 "+pct(rank.spread)+"。</p>"+
      "<p><b>每周收益差</b>　"+LABEL[mode]+"，"+$("reference").selectedOptions[0].text+"的周对数收益增量均值 "+pct(inc.mean)+"，区间 "+show(inc,pct)+"。"+(c.mode==="prefunded"?"预留现金只做压力检验，这里显示标准成本。":"")+"</p>"+
      "<p>上面展示首组种子和 13 周分块的同时 95% 区间。判定使用三组种子、全部分块及必需的对照。明细可在页末下载。</p>";
    const base=d.catalog[c.factor];
    text("formula",(base.direction===1?"预设偏好较高值。":"预设偏好较低值。")+base.formula+(c.variant==="slow"?d.catalog[id].formula:""));
    const watch=d.watch[id];
    text("observation","本版在 300 只股票中使用了 "+watch.used+" 只的信号。20 只入选中有 "+watch.selected_using+" 只使用该信号，与"+d.names[watch.matched]+"重合 "+watch.overlap+" 只。");
  }

  function render(){
    buttons();chart();attribution();table();gates();
  }
  function pick(variant,force=false){
    if(variant!==c.variant||force)c.reference=variant==="slow"?"avg4":"price";
    c.variant=variant;
    render();
  }

  for(const id of ["epoch","variant"])$(id).addEventListener("click",evt=>{
    const b=evt.target.closest("button");
    if(!b)return;
    if(id==="variant")pick(b.dataset.key);
    else {c.epoch=b.dataset.key;render();}
  });
  for(const id of ["factor","mode","reference"])$(id).addEventListener("change",()=>{
    const follow=c.reference===c.factor;
    c[id]=$(id).value;
    if(id==="factor"&&follow)c.reference=c.factor;
    render();
  });
  $("matrix").addEventListener("click",evt=>{
    const id=evt.target.closest("tr")?.dataset.id;
    if(!id||!d.checks[id])return;
    c.factor=id.replace(/^s_/,"");
    pick(id.startsWith("s_")?"slow":"raw",true);
    $("factor").focus({preventScroll:true});
    $("compare").scrollIntoView({block:"start"});
  });
  function point(evt){
    const box=$("plot").getBoundingClientRect();
    marker(Math.round((evt.clientX-box.x-view.x0)/(view.right-view.x0)*view.end));
  }
  $("plot").addEventListener("pointermove",point);
  $("plot").addEventListener("pointerdown",point);
  $("plot").addEventListener("pointerleave",evt=>{if(evt.pointerType!=="touch")marker(view.end)});
  $("plot").addEventListener("keydown",evt=>{
    const v={ArrowLeft:view.idx-1,ArrowRight:view.idx+1,Home:0,End:view.end};
    if(Object.hasOwn(v,evt.key)){evt.preventDefault();marker(v[evt.key]);}
  });
  $("windows").innerHTML=d.modes.map(mode=>{
    const z=d.goal[mode];
    return "<div>"+LABEL[mode]+" · "+z.doubled+" / "+z.n+" 翻倍<b>最高 "+pct(z.max)+"</b></div>";
  }).join("");
  text("receipt","本地封存时间为 "+d.sealed.slice(0,19).replace("T"," ")+"。按 630 本历史模拟账复算 "+
    d.ledger.days.toLocaleString("zh-CN")+" 个账户日，金额最大差额 "+d.ledger.max_money_error_fen+
    " 分。复算可查金额一致性，不能证明外部时间戳、原始数据从未被修订或实盘可成交。");
  $("files").innerHTML=d.tables.map(t=>'<a download href="'+t.file+'">'+t.name+'<small>'+t.rows.toLocaleString("zh-CN")+' 行 ↓</small></a>').join("");
  render();
  new ResizeObserver(chart).observe($("plot"));
})();
