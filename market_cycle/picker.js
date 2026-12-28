/* Each row stores integer quotes and references to past rows only. */
const allCodes=Object.keys(data.names)
const codes=data.groups.broad
const baseCode="000985"
const max=data.days.length-1
const titleOf={broad:"宽基指数",industry:"行业板块",board:"市场板块"}
const horizons={r1:"当日",r20:"近 20 日",r60:"近 60 日",dd244:"距一年高点",spread:"20 日相对表现"}
const preferred={broad:"000300",industry:"932083",board:"399006"}
const levels=["全部行业","一级行业","二级行业","三级行业","四级行业"]
const synonyms={
 "932087":"芯片 半导体", "932143":"军工 国防", "399975":"券商", "H30174":"传媒",
 "930910":"农业 农林牧渔", "H30164":"汽车", "932085":"通信", "932084":"科技 IT",
 "931775":"地产", "H30186":"保险", "930697":"家电", "931936":"金属",
 "931932":"电气设备", "932092":"算力", "H30214":"石油 天然气", "H30179":"生物制药",
 "931940":"医疗服务", "H30177":"食品饮料", "932086":"公用", "932082":"医药医疗"}
let idx=max,code='000300',group='broad',level=1,expanded=false,showComparison=false
const cached=Object.create(null)
function unpack(c){
 if(cached[c])return cached[c]
 const m=data.matrix[c]
 const close=j=>j==null?null:m[j][0]
 const day=j=>j==null?null:data.days[j]
 return cached[c]=m.map((row,i)=>{
  const [value,tag,a,b,p,h,sum,high244]=row
  const state=tag===-1?'bear':tag===1?'bull':'waiting'
  const extreme=close(p),ma200=sum==null?null:sum/200
  const base=close(a),high60=close(h),mature=tag?data.maturity[p]:null
  const boundary=tag===-1?Math.ceil(6*extreme/5):tag===1?Math.floor(4*extreme/5):null
  const ret=k=>i>=k?value/close(i-k)-1:null
  const r20=ret(20)
  const comp=i>=20?data.matrix[baseCode][i][0]/data.matrix[baseCode][i-20][0]-1:null
  return {day:day(i),close:value,state,r1:ret(1),r20,r60:ret(60),high60,day60:day(h),dd60:h==null?null:value/high60-1,
   high244,dd244:high244==null?null:value/high244-1,ma200,anchor:day(a),base,confirm:day(b),move:tag?value/base-1:null,extreme,pivot:day(p),
   reverse:tag?value/extreme-1:null,boundary,mature,level_ok:tag?(tag===-1?value>=boundary:value<=boundary):null,
   time_ok:tag?day(i)>=mature:null,spread:r20==null?null:r20-comp}
 })
}
const meta=c=>data.industry[c]
const label=c=>data.names[c],rows=()=>unpack(code),rec=c=>unpack(c)[idx]
const pt=n=>n==null?'—':(Math.round(n*1000)/100000).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})
const pct=n=>n==null?'—':(n>0?'+':'')+(100*n).toFixed(2)+'%'
const diff=n=>n==null?'—':(n>0?'+':'')+(100*n).toFixed(2)+' 个百分点'
const tint=v=>v==null?'':v>0?'pos':v<0?'neg':''
const gap=r=>r.ma200?r.close/r.ma200-1:null
const badge=x=>'<span class="pill '+x+'">'+data.states[x]+'</span>'
const rate=x=>'<span class="'+tint(x)+'">'+pct(x)+'</span>'
const make=(id,html)=>{$(id).innerHTML=html}
const say=(id,value)=>{$(id).textContent=value}
const kind=c=>meta(c)?'industry':codes.includes(c)?'broad':'board'
const searchKey=c=>[c,meta(c)?.name,meta(c)?.short,meta(c)?.former,meta(c)?.full,synonyms[c]].join(' ').replace(/[、\s]/g,'').toUpperCase()
const universe=()=>group==='industry'?data.groups.industry.filter(c=>!level||meta(c).level===level):data.groups[group]
const counts=keys=>Object.keys(data.states).reduce((t,s)=>{t[s]=keys.filter(k=>rec(k).state===s).length;return t},{})
const metric=()=>$('horizon').value
function matches(){
 if(group!=='industry')return universe()
 const query=$('sectorSearch').value.trim().toUpperCase().replace(/[、\s]/g,'')
 const wanted=$('statusFilter').value
 const rows=universe().filter(c=>(!wanted||rec(c).state===wanted)&&(!query||searchKey(c).includes(query)))
 return rows.sort((a,b)=>{
  const field=metric(),av=rec(a)[field],bv=rec(b)[field]
  if(av==null||bv==null)return av==null?(bv==null?0:1):-1
  return ($('sort').value==='desc'?1:-1)*(bv-av)
 })
}
function reset(){
 $('sectorSearch').value=''
 $('statusFilter').value=''
 expanded=false
}
function setGroup(g,c=''){
 if(group!=='broad'||codes.includes(code))preferred[group]=code
 group=g
 code=c||preferred[group]
 level=meta(code)?.level||1
 reset()
 draw()
}
function choose(c,focus=false){
 if(!allCodes.includes(c))return
 code=c
 if(c===baseCode)showComparison=false
 draw()
 if(focus)$('plotArea').scrollIntoView({block:'start'})
}
function applyFilter(){
 const available=matches()
 if(available.length&&!available.includes(code))code=available[0]
 expanded=false
 draw()
}
function go(n){
 idx=Math.max(0,Math.min(max,n))
 if(group==='industry'&&$('statusFilter').value&&rec(code).state!==$('statusFilter').value)$('statusFilter').value=''
 draw()
}
$('scrub').max=max
$('scrub').oninput=e=>go(Number(e.target.value))
$('back').onclick=()=>go(idx-1)
$('next').onclick=()=>go(idx+1)
$('last').onclick=()=>go(max)
$('period').onchange=()=>chart()
$('toggleCompare').onclick=()=>{showComparison=!showComparison;chart()}
$('expand').onclick=()=>{expanded=!expanded;draw()}
$('shortcut').onclick=()=>setGroup('industry')
$('sectorSearch').oninput=()=>{
 if($('sectorSearch').value.trim())level=0
 else level=meta(code)?.level||1
 applyFilter()
}
$('clear').onclick=()=>{level=1;$('horizon').value='r20';$('sort').value='desc';reset();applyFilter()}
for(const id of ['statusFilter','sort','horizon'])$(id).onchange=applyFilter
for(const el of document.querySelectorAll('[data-group]')){
 el.onclick=()=>setGroup(el.dataset.group)
}
for(const n of [1,2,3,4,0]){
 const el=document.createElement('button')
 el.dataset.level=n
 el.textContent=(n?levels[n].slice(0,2):'全部')+' '+data.groups.industry.filter(c=>!n||meta(c).level===n).length
 el.onclick=()=>{reset();level=n;applyFilter()}
 $('levels').append(el)
}
for(const c of codes){
 const el=document.createElement('button')
 el.className='pick'
 el.dataset.index=c
 el.onclick=()=>choose(c)
 $('observer').append(el)
}
function headline(keys){
 const tally=counts(keys)
 const all=rec(baseCode)
 if(group==='broad'){
  say('title',tally.bear===4?'四个宽基指数均处于技术性熊市':tally.bull===4?'四个宽基指数均处于技术性牛市':tally.bull+tally.bear===0?'牛熊周期还未确认':'各指数的周期判断出现分化')
  let lead=all.anchor?'中证全指较 '+all.anchor+' 的收盘'+(all.state==='bear'?'高点':'低点')+(all.move<0?'下跌 ':'上涨 ')+pct(all.move).replace(/^[+-]/,'')+'。':'当前记录中，中证全指尚未同时满足幅度和时间条件。'
  if(tally.bear===4){
   const moves=['000905','000852','000300'].map(c=>rec(c).reverse)
   lead+='中证 500、中证 1000 与沪深 300 较各自确认后的低点分别变动 '+moves.map(pct).join('、')+'。'
  }else if(tally.bear+tally.bull)lead+='四个指数中，'+tally.bull+' 个牛市，'+tally.bear+' 个熊市，'+tally.waiting+' 个待确认。'
  say('lead',lead)
  const primary=data.groups.industry.filter(c=>meta(c).level===1)
  const c=counts(primary)
  say('preview','11 个一级行业　'+c.bull+' 牛市 · '+c.bear+' 熊市'+(c.waiting?' · '+c.waiting+' 待确认':''))
  return
 }
 const prefix=group==='industry'?levels[level]:'市场板块'
 const summary=[tally.bull+' 个牛市',tally.bear+' 个熊市']
 if(tally.waiting)summary.push(tally.waiting+' 个待确认')
 say('title',prefix+' · '+summary.join('，'))
 const rank=keys.filter(c=>rec(c).r20!=null).sort((a,b)=>rec(b).r20-rec(a).r20)
 let lead=''
 if(rank.length){
  const a=rank[0],b=rank.at(-1)
  const up=rank.filter(c=>rec(c).r20>0).length
  lead='近 20 个交易日，'+rank.length+' 个指数中有 '+up+' 个上涨。'+label(a)+' 表现最强（'+pct(rec(a).r20)+'），'+label(b)+' 最弱（'+pct(rec(b).r20)+'）。'
 }else lead='还没有 20 日涨跌幅。可选“当日涨跌”查看已有数据。'
 if(group==='industry'&&!level)lead+='不同层级有重叠。'
 else lead+='长周期标签可能与近期涨跌方向不同。'
 say('lead',lead)
}
function renderTiles(list){
 const industry=group==='industry'
 const field=industry?metric():'r20'
 const fieldTitle=field==='spread'?'20 日超额':horizons[field]
 const limit=industry&&!expanded?(innerWidth<570?6:12):list.length
 const shown=list.slice(0,limit)
 const pinned=shown.length&&!shown.includes(code)&&list.includes(code)
 if(pinned)shown.push(code)
 $('tileArea').classList.toggle('boards',!industry)
 const abs=Math.max(0.012,...list.map(k=>Math.abs(rec(k)[field]||0)))
 $('tiles').replaceChildren()
 for(const k of shown){
  const r=rec(k),v=r[field],el=document.createElement('button')
  el.className='tile'
  el.dataset.code=k
  el.title=(meta(k)?.full||label(k))+' · '+k+' · '+fieldTitle+' '+(field==='spread'?diff(v):pct(v))
  el.setAttribute('aria-pressed',String(k===code))
  el.onclick=()=>choose(k,innerWidth<750||expanded)
  el.style.setProperty('--wash',v==null||v===0?'#f5f6f4':'rgba('+(v>0?'198,65,37,':'0,122,91,')+(.025+.105*Math.abs(v)/abs)+')')
  const move=field==='spread'&&v!=null?pct(v).slice(0,-1)+' 个百分点':pct(v)
  el.innerHTML='<div class="tileHead"><b>'+(industry?'<span class="rankNo">'+(list.indexOf(k)+1)+'</span>':'')+label(k)+'</b>'+badge(r.state)+'</div><span class="priceLine">'+pt(r.close)+'</span><span class="tileRate '+tint(v)+'">'+fieldTitle+' '+move+'</span>'
  $('tiles').append(el)
 }
 $('expand').hidden=!industry||list.length<=(innerWidth<570?6:12)
 say('expand',expanded?'收起':'显示全部 '+list.length+' 项')
 $('nothing').hidden=!!list.length
 const filter=$('sectorSearch').value.trim()||$('statusFilter').value
 const matchNote=filter?'筛选出 '+list.length+' 项':'共 '+list.length+' 项'
 say('listLabel',(industry?levels[level]:'交易所与市场板块')+' · '+matchNote+' · '+fieldTitle+(industry?($('sort').value==='desc'?'从高到低':'从低到高'):'')+(pinned?' · 前 '+limit+' 项另附当前选择':''))
}
function overview(){
 const broad=group==='broad',industry=group==='industry'
 const all=rec(baseCode)
 const list=matches()
 const empty=!list.length
 say('stamp',(idx===max?'档案截至 ':'历史回看 ')+all.day+' 收盘'+(idx===max?'':' · 最新 '+data.day))
 headline(universe())
 $('date').value=all.day
 $('scrub').value=idx
 $('scrub').setAttribute('aria-valuetext',all.day)
 $('back').disabled=idx===0
 $('next').disabled=idx===max
 $('last').disabled=idx===max
 $('observer').hidden=!broad
 $('shortcut').hidden=!broad
 $('filters').hidden=!industry
 $('tileArea').hidden=broad
 $('plotArea').hidden=empty
 $('ranking').hidden=empty
 for(const el of document.querySelectorAll('[data-group]'))el.setAttribute('aria-pressed',String(group===el.dataset.group))
 for(const el of document.querySelectorAll('[data-level]'))el.setAttribute('aria-pressed',String(level===Number(el.dataset.level)))
 if(!broad)renderTiles(list)
 if(empty)return false
 if(broad)for(const el of document.querySelectorAll('.pick')){
  const k=el.dataset.index,r=rec(k)
  el.setAttribute('aria-pressed',String(code===k))
  el.innerHTML='<div class="cardtop"><strong>'+label(k)+'</strong>'+badge(r.state)+'</div><div class="moves"><span class="price">'+pt(r.close)+'</span><span class="rate '+tint(r.move)+'">'+pct(r.move)+'</span></div><div class="caption"><span>收盘点位</span><span>'+(r.anchor?'较 '+(r.day.slice(0,4)===r.anchor.slice(0,4)?r.anchor.slice(5):r.anchor)+(r.state==='bear'?' 高点':' 低点'):'起点待定')+'</span></div>'
 }
 const r=rec(code)
 say('asof',all.day+' 收盘 · '+list.length+' 项')
 say('rankTitle',(industry?levels[level]:titleOf[group])+'对照')
 make('details',list.map(k=>{
  const v=rec(k)
  return '<tr class="'+(k===code?'active':'')+'"><td><button class="tablePick" data-symbol="'+k+'">'+label(k)+'</button><small>'+k+(meta(k)?' · '+levels[meta(k).level].slice(0,2):'')+'</small></td><td>'+badge(v.state)+'</td><td>'+pt(v.close)+'</td><td>'+rate(v.r1)+'</td><td>'+rate(v.r20)+'</td><td>'+rate(v.r60)+'</td><td>'+rate(v.dd244)+'</td><td>'+rate(gap(v))+'</td><td>'+(v.confirm||'—')+'</td><td>'+rate(v.move)+'</td><td>'+rate(v.reverse)+'</td></tr>'
 }).join(''))
 for(const e of $('details').querySelectorAll('button'))e.onclick=()=>choose(e.dataset.symbol,true)
 say('chartTitle',label(code)+' · '+data.states[r.state])
 say('asset',code+'　'+(meta(code)?levels[meta(code).level]+' · '+meta(code).full:titleOf[group])+'　'+r.day)
 $('toggleCompare').hidden=code===baseCode
 if(code===baseCode)showComparison=false
 say('selectedClose',pt(r.close))
 say('dailyLabel','当日 '+pct(r.r1))
 $('dailyLabel').className=tint(r.r1)
 const sourceLink=$('quoteSource')
 const evidence=data.sources[code]
 sourceLink.href=evidence.supplement && idx===data.days.length-1 ? evidence.supplement.source : evidence.source
 sourceLink.textContent=(['399001','399006'].includes(code)?'国证':'中证')+'行情原件 ↗'
 document.title=label(code)+' · '+r.day+' · 牛熊判断'
 return true
}
