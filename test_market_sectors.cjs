/* No network allowed. Validate all market-cycle cells against the Python CSV. */
const {chromium}=require('playwright')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const folder=process.env.CYCLE_FOLDER||'reports'
const uri=pathToFileURL(path.resolve(folder,'market_cycle.html')).href
const out='tmp/market_cycle'
fs.mkdirSync(out,{recursive:true})
const lines=fs.readFileSync(path.resolve(folder,'market_cycle.csv'),'utf8').trimEnd().split('\n').slice(1)
const summary=JSON.parse(fs.readFileSync(path.resolve(folder,'market_cycle.json')))
assert.equal(lines.length,summary.count*86)
assert.equal(summary.groups.industry.length,77)
const expected={}
for(const l of lines){
 const cols=l.split(',')
 assert.equal(cols.length,26)
 if(!expected[cols[18]])expected[cols[18]]=[]
 expected[cols[18]].push(cols)
}
;(async()=>{
 const launch={headless:true,args:['--disable-background-networking','--no-first-run','--disable-default-apps']}
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(chrome))launch.executablePath=chrome
 const browser=await chromium.launch(launch)
 try{
  const pg=await browser.newPage({viewport:{width:1440,height:1100},acceptDownloads:true})
  const errors=[]
  pg.setDefaultTimeout(12000)
  pg.on('pageerror',e=>{errors.push(String(e));console.error(String(e))})
  pg.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}})
  await pg.route(/https?:\/\//,r=>{errors.push('external');return r.abort()})
  const $=s=>pg.locator(s), text=selector=>$(selector).innerText()
  async function clean(){
   assert.deepEqual(errors,[])
   const v=await pg.evaluate(()=>({
    viewport:innerWidth,width:document.documentElement.scrollWidth,
    invalid:/NaN|Infinity|undefined|null|\u0000/.test(document.body.innerText),
    badPath:[...document.querySelectorAll('path')].some(p=>/NaN|Infinity|undefined/.test(p.getAttribute('d'))),
    overflow:[...document.querySelectorAll('.panel,.pick,.mark,#events button,.tile,.tools,.pickerBar,.groupbar,.tileHead,nav,.quoteRow,.replay')].filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>[e.nodeName,e.id,e.className,e.scrollWidth,e.clientWidth]),
   }))
   assert.ok(v.width<=v.viewport&&!v.invalid&&!v.badPath&&v.overflow.length===0,JSON.stringify(v))
  }
  const snap=async(name,target)=>{
   if(target)await $(target).evaluate(el=>el.scrollIntoView({block:'start'}))
   else await pg.evaluate(()=>window.scrollTo(0,0))
   await pg.screenshot({path:out+'/'+name+'.png'})
  }
  const tab=async g=>$('[data-group="'+g+'"]').click()
  const level=async n=>$('[data-level="'+n+'"]').click()
  const target=async (hash)=>{await pg.goto(uri+'#'+hash);await pg.waitForFunction(h=>location.hash==='#'+h,hash)}
  await target('000300/2026-10-22')
  await $('.pick').first().waitFor()
  await $('#shortcut').click()
  assert.equal(await text('#date'),'2026-10-22')
  await $('#last').click()
  for(const [width,height] of [[1440,1100],[1120,960],[1024,800],[990,820],[768,990],[610,810],[390,844],[360,820],[320,737]]){
   await pg.setViewportSize({width,height})
   await level(1)
   await clean()
   if([1440,390,320].includes(width))await snap('sectors-'+width)
   await level(2)
   await clean()
   await $('#horizon').selectOption('spread')
   await clean()
   await $('#horizon').selectOption('r20')
   await level(0)
   assert.equal(await $('#details tr').count(),77)
   await $('#expand').click()
   assert.equal(await $('#tiles button').count(),77)
   await clean()
   await tab('board')
   await clean()
   assert.equal(await $('#tiles button').count(),5)
   if([1440,390].includes(width))await snap('boards-'+width)
   await tab('broad')
   await clean()
   await tab('industry')
   console.log('responsive',width)
  }
  await pg.setViewportSize({width:1440,height:1000})
  await pg.goto(uri+'#932081/2026-12-25')
  await pg.reload()
  assert.match(await text('#chartTitle'),/主要消费/)
  assert.match(await text('#title'),/2 个牛市，9 个熊市/)
  assert.equal(await text('#details tr:first-child .tablePick'),'主要消费')
  assert.match(await text('#lead'),/3.19%/)
  await $('#sort').selectOption('asc')
  assert.equal(await text('#details tr:first-child .tablePick'),'通信服务')
  await $('#clear').click()
  await $('#statusFilter').selectOption('bull')
  assert.equal(await $('#details tr').count(),2)
  await $('#clear').click()
  for(const [query,short] of [['券商','证券公司'],['半导体','集成电路'],['化学制品','化工'],['h30182','计算机'],['0000',''],['电子元件','电子元件'],['银行','银行']]){
   await $('#sectorSearch').fill(query)
   if(!short){assert.ok(await $('#nothing').isVisible());assert.ok(!(await $('#plotArea').isVisible()));continue}
   assert.ok((await text('#chartTitle')).includes(short),await text('#chartTitle'))
   assert.ok((await $('#details tr').count())>=1)
   if(query==='电子元件')assert.match(await text('#asset'),/官方回算/)
   await clean()
  }
  await $('#toggleCompare').click()
  await $('#period').selectOption('21')
  assert.match(await text('#key2'),/中证全指/)
  await clean()
  await snap('comparison','#plotArea')
  const ret=expected['399986'].find(x=>x[0]==='2026-12-25')
  assert.ok((await text('#read')).includes((Number(ret[13])*100).toFixed(2)+'%'))
  await $('#toggleCompare').click()
  await $('#clear').click()
  for(const [n,m] of [[1,11],[2,31],[3,30],[4,5],[0,77]]){
   await level(n)
   assert.equal(await $('#details tr').count(),m)
  }
  await $('#horizon').selectOption('dd244')
  await $('#sort').selectOption('asc')
  let [dl]=await Promise.all([pg.waitForEvent('download'),$('#exportDay').click()])
  const snapshot=fs.readFileSync(await dl.path(),'utf8').trim().split('\n').slice(1).map(x=>x.split(','))
  assert.equal(snapshot.length,77)
  const defect=snapshot.findIndex((x,i)=>x[0]!=='2026-12-25'||(i&&Number(x[10])<Number(snapshot[i-1][10])))
  if(defect>=0)console.log('bad sorting',defect,JSON.stringify(snapshot.slice(Math.max(0,defect-1),defect+1)),await text('#date'),await $('#horizon').inputValue(),await $('#sort').inputValue())
  assert.equal(defect,-1)
  await level(1)
  await $('#scrub').focus()
  await pg.keyboard.press('Home')
  assert.equal(await text('#date'),'2024-01-02')
  assert.ok(!(await text('#details')).includes('2026-'))
  await clean()
  await $('#last').click()
  const [fileDownload]=await Promise.all([pg.waitForEvent('download'),$('a[href="market_cycle_snapshot.csv"]').click()])
  assert.deepEqual(fs.readFileSync(await fileDownload.path()),fs.readFileSync(path.join(folder,'market_cycle_snapshot.csv')))
  for(const k of Object.keys(summary.indices)){
   await pg.evaluate(c=>{window.setGroup(window.kind?window.kind(c):data.groups.broad.includes(c)?'broad':data.groups.board.includes(c)?'board':'industry',c)},k)
   assert.equal(await text('#date'),summary.day)
   assert.ok((await text('#chartTitle')).includes(summary.indices[k].name))
   assert.equal(Math.round(Number((await text('#selectedClose')).replaceAll(',',''))*100),summary.indices[k].close)
   const source=summary.sources[k]
   assert.equal(await $('#quoteSource').getAttribute('href'),(source.supplement||source).source)
   if(source.supplement){
    await $('#back').click()
    assert.equal(await text('#date'),expected[k].at(-2)[0])
    assert.equal(await $('#quoteSource').getAttribute('href'),source.source)
    await $('#last').click()
    assert.equal(await text('#date'),summary.day)
    assert.equal(await $('#quoteSource').getAttribute('href'),source.supplement.source)
   }
   await clean()
  }
  console.log('86 index views and filtering passed')
  let count=0
  for(const c of Object.keys(expected)){
   const values=await pg.evaluate(c=>window.unpack(c).map(r=>[r.day,r.close/100,r.state,r.confirm,r.anchor,r.base==null?null:r.base/100,r.move,r.pivot,r.extreme==null?null:r.extreme/100,r.reverse,r.boundary==null?null:r.boundary/100,r.mature,r.r20,r.day60,r.high60==null?null:r.high60/100,r.dd60,r.ma200==null?null:r.ma200/100,r.r1,r.r60,r.dd244,r.spread]),c)
   assert.equal(values.length,expected[c].length)
   const ids=[0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,21,22,23,24]
   for(let i=0;i<values.length;i++){
    const cols=expected[c][i]
    for(let j=0;j<values[i].length;j++){
     const v=values[i][j],src=cols[ids[j]]
     if(v===null)assert.equal(src,'')
     else if(ids[j]===3)assert.equal(src,{bear:'熊市',bull:'牛市',waiting:'待确认'}[v])
     else if(typeof v==='string')assert.equal(src,v)
     else assert.ok(src!==''&&Math.abs(Number(src)-v)<1e-9,c+' '+i+' '+ids[j]+' '+src+' vs '+v)
     count++
    }
   }
  }
  console.log('Browser / CSV cells matched:',count)
  assert.deepEqual(errors,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
