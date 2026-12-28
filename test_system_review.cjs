/* Offline review of the real snapshot and isolated synthetic pre-open and EOD accounts. */
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const {execFileSync}=require('node:child_process')
const temp='tmp/review'
fs.mkdirSync(temp,{recursive:true})
execFileSync('.venv/bin/python',['-B','-s','-c',`
from test_system_review import TemporaryDirectory, fixture, capture, session, review, OPEN, CLOSE, Path, timedelta
with TemporaryDirectory() as scratch:
 j=fixture(scratch)
 review.publish(capture(j, OPEN-timedelta(seconds=90)),Path("tmp/review/preopen"))
 session(j)
 review.publish(capture(j, CLOSE+timedelta(seconds=10)),Path("tmp/review/synthetic"))
`],{stdio:'inherit'})
const px=[320,375,414,768,900,1024,1440]
;(async()=>{
 const opts={headless:true,args:['--disable-background-networking','--no-first-run','--disable-default-apps']}
 const bin=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(bin))opts.executablePath=bin
 const browser=await chromium.launch(opts)
 let cases=0
 try{
  const pg=await browser.newPage()
  const errs=[]
  pg.setDefaultTimeout(5000)
  pg.on('pageerror',e=>errs.push(String(e)))
  pg.on('console',e=>{if(e.type()==='error')errs.push(e.text())})
  await pg.route(/^https?:/,r=>{errs.push('network');return r.abort()})
  for(const dir of ['reports',temp+'/preopen/reports',temp+'/synthetic/reports']){
   const file=path.resolve(dir,'system_review.html')
   const d=JSON.parse(fs.readFileSync(path.resolve(dir,'system_review.json')))
   await pg.goto(pathToFileURL(file).href)
   assert.deepEqual(errs,[])
   assert.equal(await pg.locator('#band b').count(),180)
   assert.equal(await pg.locator('#band .wait').count(),180-d.window.elapsed)
   assert.equal(await pg.locator('#band .miss').count(),d.window.elapsed-d.window.sampled)
   assert.equal(await pg.locator('#losses .card').count(),3)
   assert.equal(await pg.locator('#live').isDisabled(),!d.ready)
   const stampText=await pg.innerText('#costSub')
   assert.equal(Boolean(d.settlement),d.closed)
   if(d.closed){
    assert.ok(stampText.includes(d.settlement.received.slice(11,19)))
    assert.ok(stampText.includes(d.settlement.source==='quotes'?'盘后报价日结':'BaoStock 日线补核'))
    assert.ok((await pg.innerText('#phase')).includes('已核收盘'))
   }else assert.doesNotMatch(stampText,/盘后报价日结|BaoStock 日线补核/)
   if(d.asof)assert.ok(stampText.includes(d.asof.slice(11,19)))
   assert.equal(await pg.locator('#trades .card').count(),3)
   assert.match(await pg.innerText('#lockRule'),/T\+1/)
   for(const [i,k] of d.order.entries()){
    const c=pg.locator('#trades .card').nth(i),pos=d.books[k].positions
    assert.match(await c.innerText(),/持有 \/ 当天可卖/)
    assert.equal(pos.sellable,0)
    if(pos.contributions){
     const t=pos.contributions
     assert.equal(t.leader_sum+t.other,d.books[k].live.pnl)
     assert.equal(await c.locator('.contrib details .line').count(),t.rows.length)
    }
    cases++
   }
   if(d.controls){
    assert.equal(await pg.locator('#alts .card').count(),3)
    for(const k of d.order){
     await pg.click('#selectBook button[value="'+k+'"]')
     const expected=d.controls.books[k]
     const values=await pg.locator('#alts .large').allTextContents()
     assert.deepEqual(values,['finance','uniform','pressure'].map(m=>(expected[m].planned*100/d.capital).toFixed(2)+'%'))
     const actual=await pg.innerText('#alts')
     assert.equal(actual.includes('比原组多赚'),d.controls.closed)
     if(k==='combined')assert.match(await pg.innerText('#delta'),/442\.00/)
     else assert.match(await pg.innerText('#delta'),/沿用原计划/)
     cases+=5
    }
    await pg.click('#selectBook button[value="combined"]')
   }
   if(dir==='reports'){
    for(const a of await pg.locator('a').evaluateAll(links=>links.map(a=>a.getAttribute('href')))){
     if(!a.startsWith('#')&&!a.startsWith('https://'))assert.ok(fs.existsSync(path.resolve(dir,a.split('#')[0])),a)
    }
    assert.ok(fs.readFileSync('reports/index.html','utf8').includes('id="reviewLink" href="system_review.html"'))
   }
   const entries=d.order.flatMap(k=>d.books[k].entries.map(e=>({...e,arm:k})))
   assert.equal(await pg.locator('#entriesList details').count(),entries.length)
   assert.equal(await pg.locator('#entriesList .entryBatch').count(),d.audit.fills)
   for(const k of d.order){
    await pg.click('#entryBooks button[value="'+k+'"]')
    assert.equal(await pg.locator('#entriesList details').count(),d.books[k].entries.length)
    cases++
   }
   await pg.click('#clearEntries')
   await pg.click('#splitFilter')
   assert.equal(await pg.locator('#entriesList details').count(),entries.filter(e=>e.parts.length>1).length)
   await pg.click('#clearEntries')
   await pg.fill('#entryFind','missing')
   assert.equal(await pg.locator('#entriesList details').count(),0)
   await pg.click('#clearEntries')
   for(const row of entries){
    const box=pg.locator('[data-entry="'+row.arm+'-'+row.code+'"]')
    const info=await box.locator('summary').innerText()
    assert.ok(info.includes(row.name)&&info.includes(row.first.slice(11,19))&&info.includes(row.last.slice(11,19)))
    const parts=await box.locator('.entryBatch').allTextContents()
    assert.equal(parts.length,row.parts.length)
    for(const [i,part] of row.parts.entries()){
     assert.ok(parts[i].includes(part.at.slice(11,19))&&parts[i].includes(part.qty.toLocaleString('zh-CN')))
     cases++
    }
   }
   if(dir==='reports'&&entries.length){
    for(const key of ['招商公路','001965','SZ.001965']){
     await pg.fill('#entryFind',key)
     assert.equal(await pg.locator('#entriesList details').count(),2)
     cases++
    }
    await pg.click('#entryBooks button[value="combined"]')
    await pg.locator('#entriesList summary').click()
    assert.equal(await pg.locator('#entriesList .entryBatch:visible').count(),4)
    assert.match(await pg.innerText('#entriesList'),/09:30:52/)
    await pg.click('#clearEntries')
   }
   await pg.click('#plan')
   for(const width of px){
    await pg.setViewportSize({width,height:1020})
    await pg.evaluate(()=>{window.scrollTo(0,0);document.querySelectorAll('details').forEach(n=>n.open=true)})
    const problems=await pg.evaluate(()=>Array.from(document.querySelectorAll('body,.card,.smallcard,main,section,.controls,details,.line')).filter(n=>n.scrollWidth>n.clientWidth+1).map(n=>n.tagName+'.'+n.className))
    assert.deepEqual(problems,[],dir+' '+width+' overflow '+problems)
    await pg.evaluate(()=>document.querySelectorAll('details').forEach(n=>n.open=false))
    if(dir==='reports'&&[375,1440].includes(width)){
     await pg.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
     await pg.screenshot({path:temp+'/real'+width+'.png',animations:'disabled'})
     if(d.audit.fills){
      await pg.fill('#entryFind','招商公路')
      await pg.locator('[data-entry="combined-sz.001965"] summary').click()
      await pg.locator('#entries').screenshot({path:temp+'/entries'+width+'.png',animations:'disabled'})
      await pg.click('#clearEntries')
     }
     assert.equal(await pg.locator('header').count(),1)
     const flow=await pg.evaluate(()=>['header','#risk','#controls','#window','#entries','#cost','#road','footer'].filter(q=>!document.querySelector(q).hidden).map(q=>document.querySelector(q).getBoundingClientRect()).every((node,i,rects)=>!i||node.top>=rects[i-1].bottom))
     assert.ok(flow)
    }
    cases++
   }
   await pg.setViewportSize({width:1230,height:1140})
   for(const mode of d.ready?['plan','live']:['plan']){
    await pg.click('#'+mode)
    assert.equal(await pg.getAttribute('#'+mode,'aria-pressed'),'true')
    for(const sector of Object.keys(d.sectors)){
     await pg.selectOption('#industry',sector)
     for(const [a,b] of [[10,0],[22,5],[38,40],[0,0]]){
      await pg.evaluate(([a,b])=>{for(const [id,v] of [['shock',a],['other',b]]){let n=document.getElementById(id);n.value=v;n.dispatchEvent(new Event('input'))}},[a,b])
      const shown=await pg.locator('#losses .loss').allTextContents()
      d.order.forEach((k,i)=>{
       const p=d.books[k][mode], exp=p.sectors[sector]?.value||0
       assert.equal(Math.round(Number(shown[i].replace(/[−,]/g,''))*100),Math.floor((a*exp+b*(p.invested-exp)+50)/100))
       cases++
      })
     }
    }
   }
   await pg.click('#plan');await pg.click('#reset')
   assert.match(await pg.innerText('#losses'),/38,291\.60/)
   await pg.click('#overlap summary')
   assert.match(await pg.innerText('#overlap'),/兴业银行/)
   if(dir.includes('synthetic')){
    assert.match(await pg.innerText('#trades'),/开盘买足净盈亏/)
    assert.equal(await pg.locator('#band .miss').count(),176)
    assert.match(await pg.innerText('#tiles'),/1769 秒/)
   }
   assert.doesNotMatch(await pg.innerText('body'),/undefined|NaN|Infinity|\[object Object\]/)
   assert.deepEqual(errs,[])
  }
  console.log('Review tests OK',cases,'risk and layout cases, no remote requests')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
