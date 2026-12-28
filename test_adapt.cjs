/* Run against the local file only. Browser network requests fail the test. */
const path=require('node:path')
const fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const {chromium}=require('playwright')
const out=path.resolve('tmp/adapt/browser')
fs.mkdirSync(out,{recursive:true})
const pageUrl=pathToFileURL(path.resolve('reports/adapt.html')).href
const book=JSON.parse(fs.readFileSync('artifacts/adapt/v1.1/ledgers/summary.json'))
const receipt=JSON.parse(fs.readFileSync('artifacts/adapt/v1.1/assessment/summary.json'))
const pct=x=>(x*100).toFixed(2)+'%'
;(async()=>{
 const launch={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(chrome))launch.executablePath=chrome
 const browser=await chromium.launch(launch)
 try{
  const pg=await browser.newPage({viewport:{width:1360,height:954},acceptDownloads:true})
  const errors=[]
  pg.on('pageerror',e=>{errors.push(String(e)); console.error(String(e))})
  pg.on('console',e=>{if(e.type()==='error')errors.push(e.text())})
  await pg.route(/https?:\/\//,route=>{errors.push('outbound connection');return route.abort()})
  const $=s=>pg.locator(s), txt=sel=>$(sel).innerText()
  const snap=(name)=>pg.screenshot({path:path.join(out,name+'.png')})
  const tab=async k=> $('[data-tab="'+k+'"]').click()
  pg.setDefaultTimeout(4800)
  await pg.goto(pageUrl)
  await $('#full tbody tr').first().waitFor()
  async function clean(){
    assert.deepEqual(errors,[])
    const check=await pg.evaluate(()=>({viewport:innerWidth,width:document.documentElement.scrollWidth,
        err:/undefined|NaN|Infinity|null|\u0000/.test(document.body.innerText),
        path:[...document.querySelectorAll('#chart path')].every(p=>!p.getAttribute('d').includes('NaN'))}))
    assert.ok(check.width<=check.viewport,JSON.stringify(check))
    assert.ok(!check.err&&check.path)
  }
  for(const [width,height] of [[1360,954],[848,1040],[768,990],[390,844],[320,736]]){
    await pg.setViewportSize({width,height})
    for(const id of ['returns','week','goal','audit']){
      await tab(id)
      await clean()
      if([1360,390,320].includes(width))await snap(id+'-'+width)
      if(id==='week')assert.match(await txt('#weekView'),/10\.44%/)
      if(id==='returns')assert.equal(await $('#chart path.series').count(),3)
      if(id==='goal')assert.equal(await $('[data-month]').count(),73)
    }
    console.log('viewport',width,'ok')
  }
  await pg.setViewportSize({width:1360,height:954})
  await tab('returns')
  for(const mode of ['standard','double','prefunded']){
    await $('#mode').selectOption(mode)
    for(const sample of ['recent','dev']){
      await $('[data-sample="'+sample+'"]').click()
      for(const a of book.accounts.filter(a=>a.sample===sample&&a.scenario===mode)){
        await $('#arm').selectOption(a.arm)
        const line=await txt('#kpi')
        for(const x of [a.total,a.open_dd,a.upper])assert.ok(line.includes(pct(x)),a.arm+' '+line)
        assert.equal(await $('#states tbody tr').count(),5)
        assert.equal(await $('#years tbody tr').count(),sample==='dev'?8:2)
        assert.equal(await $('#full tbody tr').count(),12)
        await clean()
      }
    }
  }
  console.log('account views',book.accounts.length)
  await $('#arm').selectOption('route')
  await $('#mode').selectOption('standard')
  await $('[data-sample="recent"]').click()
  await $('#plot').focus()
  await pg.keyboard.press('ArrowLeft')
  assert.match(await txt('#tip'),/2026-12-10/)
  await pg.keyboard.press('Enter')
  assert.match(await txt('#weekView'),/2026-12-04/)
  await $('#latest').click()
  await $('#arm').selectOption('smart')
  assert.match(await txt('#weekView'),/14 个同类周/)
  assert.match(await txt('#weekView'),/25\.84%/)
  await $('#prev').click()
  await $('#next').click()
  assert.ok(await $('#next').isDisabled())
  await $('#weekDate').selectOption('0')
  assert.match(await txt('#weekView'),/2017-01-03/)
  assert.ok(await $('#prev').isDisabled())
  for(const key of ['rise','mixed','fall','repair','stress']){
    const c=$('#definitions [data-regime="'+key+'"]')
    await c.click()
    assert.equal(await c.getAttribute('aria-pressed'),'true')
  }
  const weekResult=await pg.evaluate(()=>{
   const d=document.getElementById('weekDate'),seen=[]
   for(let i=0;i<d.options.length;i++){
     d.value=String(i);d.dispatchEvent(new Event('change'))
     const text=document.getElementById('weekView').textContent
     if(!text.includes(d.selectedOptions[0].text.slice(0,10))||/NaN|undefined|Infinity/.test(text))throw Error(text)
     seen.push(d.value)
   }
   return seen.length
  })
  assert.equal(weekResult,509)
  console.log('weekly views',weekResult)
  await tab('goal')
  for(const mode of ['standard','double','prefunded']){
    await $('#mode').selectOption(mode)
    for(const k of Object.keys(receipt.windows)){
      await $('#arm').selectOption(k)
      const results=book.windows.filter(r=>r.arm===k&&r.scenario===mode).sort((a,b)=>a.key.localeCompare(b.key))
      const actual=await pg.evaluate(()=>Array.from(document.querySelectorAll('[data-month]')).map(b=>[b.title,b.classList.contains('hit')]))
      assert.equal(actual.length,73)
      results.forEach((r,i)=>{
        assert.ok(actual[i][0].startsWith(r.key)&&actual[i][0].includes(pct(r.total)))
        assert.equal(actual[i][1],r.qualified)
      })
      const t=receipt.windows[k][mode]
      await $('#best').click()
      assert.ok((await txt('#trial')).includes(pct(t.best.total)))
      await $('#worst').click()
      assert.ok((await txt('#trial')).includes(pct(t.worst.total)))
    }
  }
  console.log('trial views',book.windows.length)
  await pg.goto(pageUrl+'#goal/conditional/standard/dev/2019-02')
  await pg.reload()
  assert.match(await txt('#trial'),/182\.78/)
  await tab('audit')
  const files=await $('#downloads a').all()
  assert.equal(files.length,12)
  for(const l of files){
    const [d]=await Promise.all([pg.waitForEvent('download'),l.click()])
    const src=path.join('reports',d.suggestedFilename())
    assert.ok(fs.readFileSync(await d.path()).equals(fs.readFileSync(src)))
  }
  console.log('verified downloads',files.length)
  await clean()
  console.log('OK')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})

