/* Exercise a static report without network or a running trading server. */
const {chromium}=require('playwright')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const base=process.env.CYCLE_FOLDER||'reports'
const file=pathToFileURL(path.resolve(base,'market_cycle.html')).href
const out='tmp/market_cycle'
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const launch={headless:true,args:['--disable-background-networking','--no-first-run','--disable-default-apps']}
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(chrome))launch.executablePath=chrome
 const browser=await chromium.launch(launch)
 try{
  const pg=await browser.newPage({viewport:{width:1400,height:1000},acceptDownloads:true})
  const errors=[]
  pg.setDefaultTimeout(13000)
  pg.on('pageerror',e=>{errors.push(String(e));console.error(String(e))})
  pg.on('console',e=>{if(e.type()==='error'){errors.push(e.text());console.error(e.text())}})
  await pg.route(/https?:\/\//,r=>{errors.push('external');return r.abort()})
  const $=s=>pg.locator(s), text=selector=>$(selector).innerText()
  const change=async d=>pg.evaluate(day=>{
   const el=document.getElementById('scrub')
   const i=JSON.parse(document.getElementById('series').textContent).days.indexOf(day)
   if(i<0)throw new Error(day)
   el.value=i;el.dispatchEvent(new Event('input'))
  },d)
  const snap=async name=>{
   await pg.evaluate(()=>window.scrollTo(0,0))
   await pg.screenshot({path:out+'/'+name+'.png'})
   await pg.evaluate(()=>window.scrollTo(0,document.documentElement.scrollHeight))
   await pg.screenshot({path:out+'/'+name+'-b.png'})
   await pg.evaluate(()=>window.scrollTo(0,0))
  }
  async function clean(){
   assert.deepEqual(errors,[])
   const v=await pg.evaluate(()=>({
    viewport:innerWidth,width:document.documentElement.scrollWidth,
    invalid:/NaN|Infinity|undefined|null|\u0000/.test(document.body.innerText),
    badPath:[...document.querySelectorAll('path')].some(p=>/NaN|Infinity|undefined/.test(p.getAttribute('d'))),
    overflow:[...document.querySelectorAll('.panel,.pick,.mark,#events button,nav')].filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>[e.nodeName,e.id,e.className,e.scrollWidth,e.clientWidth]),
   }))
   assert.ok(v.width<=v.viewport&&!v.invalid&&!v.badPath&&v.overflow.length===0,JSON.stringify(v))
  }
  await pg.goto(file)
  await $('.pick').first().waitFor()
  assert.equal(await $('.pick').count(),4)
  assert.equal(await $('#details tr').count(),4)
  const latest=await text('#date')
  for(const [width,height] of [[1400,1020],[1024,800],[768,990],[600,810],[390,844],[320,737]]){
   await pg.setViewportSize({width,height})
   await clean()
   if([1400,390,320].includes(width))await snap('cycle-'+width)
   for(const c of ['000985','000905','000852','000300']){
    await $('[data-index="'+c+'"]').click()
    await clean()
   }
   console.log('Clean at',width)
  }
  await pg.setViewportSize({width:1320,height:960})
  await change('2026-12-25')
  assert.match(await text('#title'),/熊市/)
  assert.match(await text('#tactical'),/115/)
  assert.match(await text('#decision'),/4,677.89/)
  assert.match(await text('#compare'),/10.44%/)
  assert.match(await text('#compare'),/22.86%/)
  await $('#events button').nth(1).click()
  assert.equal(await text('#date'),'2026-10-22')
  await $('#back').click()
  assert.equal(await text('#phase'),'牛市')
  await $('#next').click()
  assert.equal(await text('#phase'),'熊市')
  await $('#next').click()
  assert.equal(await text('#phase'),'熊市')
  assert.match(await text('#compare'),/18.86%/)
  assert.doesNotMatch(await text('#tactical'),/115|2026-12-25/)
  await $('#scrub').focus()
  await pg.keyboard.press('Home')
  assert.equal(await text('#date'),'2024-01-02')
  assert.match(await text('#title'),/尚未|还未/)
  await clean()
  await pg.keyboard.press('End')
  assert.equal(await text('#date'),latest)
  const result=await pg.evaluate(()=>{
   const source=JSON.parse(document.getElementById('series').textContent)
   let checked=0
   for(const c of source.groups.broad){
    document.querySelector('[data-index="'+c+'"]').click()
    const slider=document.getElementById('scrub')
    for(let j=0;j<source.days.length;j++){
     const r=window.unpack(c)[j]
     if(j%13!==0&&r.day!==r.confirm&&r.day!==r.pivot) continue
     slider.value=j;slider.dispatchEvent(new Event('input'))
     if(document.getElementById('date').value!==source.days[j]||document.getElementById('phase').innerText!==source.states[r.state]||document.querySelector('#graph').innerHTML.includes('NaN'))throw Error(c+' '+source.days[j])
     checked++
    }
   }
   return checked
  })
  console.log('historical selections',result)
  await pg.goto(file+'#000985/2026-12-25')
  assert.equal(await text('#date'),'2026-12-25')
  assert.match(await text('#chartTitle'),/中证全指/)
  for(const n of [0,120,244]){
   await $('#period').selectOption(String(n))
   await $('#graph').hover()
   await clean()
  }
  await $('#graph').click()
  assert.notEqual(await text('#date'),'2026-12-25')
  await $('#last').click()
  assert.equal(await text('#date'),latest)
  await $('a[href="#method"]').click()
  assert.equal(await $('#method').evaluate(e=>e.open),true)
  await clean()
  for(const ext of ['json','csv']){
   console.log('Checking file',ext)
   let [dl]=await Promise.all([pg.waitForEvent('download'),$('a[href="market_cycle.'+ext+'"]').click()])
   assert.deepEqual(fs.readFileSync(await dl.path()),fs.readFileSync(path.join(base,'market_cycle.'+ext)))
  }
  console.log('dates, confirmations, chart, downloads and offline checks passed',latest)
  if(base==='reports')for(const name of ['index','reserved','research']){
   await pg.goto(pathToFileURL(path.resolve('reports',name+'.html')).href)
   assert.equal(await $('#cycleLink').getAttribute('href'),'market_cycle.html')
   await $('#cycleLink').click()
   await $('#phase .pill').waitFor()
   assert.equal(await text('#date'),latest)
   await clean()
  }
  console.log('entry points passed')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
