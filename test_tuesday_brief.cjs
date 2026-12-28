/* This check runs on file:// only, without a login or a trade service. */
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const base=path.resolve("reports","plan_20261229")
const pkg=JSON.parse(fs.readFileSync(base+'.json','utf8'))
const out='tmp/review/'
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const options={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
 const bin=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(bin))options.executablePath=bin
 const browser=await chromium.launch(options)
 try{
  const page=await browser.newPage()
  page.setDefaultTimeout(4500)
  const errors=[]
  page.on("pageerror",err=>errors.push(err.message))
  await page.route(/^https?:/,r=>{errors.push('unexpected remote connection');return r.abort()})
  const url=pathToFileURL(base+'.html').href
  await page.goto(url)
  assert.equal(await page.title(),"12 月 29 日模拟盘策略 · A 股量化系统")
  assert.deepEqual(await page.evaluate(()=>d),pkg)
  if(pkg.settlement){
   assert.match(await page.locator('#evidence').innerText(),/301 \/ 301/)
   assert.deepEqual(pkg.journal.fills,78)
   assert.deepEqual(pkg.journal.max_error_fen,0)
  }
  assert.equal(pkg.trade,false)
  assert.equal(pkg.settings.trade,false)
  assert.match(await page.locator('#stamp').innerText(),pkg.settlement?/已对账/:/估算/)
  assert.match(await page.locator('#stamp').innerText(),pkg.sealed?/已登记/:/待收盘/)
  assert.equal(await page.locator('#positions details').count(),43)
  assert.equal(await page.locator('#positions li a[href^="https:"]').count(),pkg.news.rows.length)
  assert.equal(await page.locator('#positions li a[href^="../"]').count(),pkg.news.archived)
  assert.equal(await page.locator('#stories .docs a').count(),pkg.news.notes.flatMap(r=>r.sources).length)
  assert.match(await page.locator('#stories').innerText(),/招商银行 A 股每股派 1\.043 元.*2027 年 1 月 4 日登记，1 月 5 日除息/)
  const hrefs=await page.locator('a').evaluateAll(links=>links.map(a=>a.getAttribute("href")))
  for(const link of hrefs){
   if(link.startsWith('#'))assert.equal(await page.locator(link).count(),1)
   else if(link.startsWith('https:'))assert.ok(['static.cninfo.com.cn','www.stats.gov.cn','www.hanscnc.com','www.kinwong.com','www.csrc.gov.cn','www.cnfin.com','gg.cfi.cn','www.csindex.com.cn','www.cnindex.com.cn','www.sse.com.cn','www.szse.cn'].includes(new URL(link).hostname))
   else assert.ok(fs.existsSync(path.resolve('reports',link.split('#')[0])),link)
  }
  assert.equal(await page.locator('#books .book').count(),3)
  assert.equal(await page.locator('#leaders .pulseBar span').count(),12)
  assert.equal(await page.locator('#leaders .cold').count(),9)
  assert.deepEqual(pkg.sectors.indices.map(i=>i.code),['000300','H30183','932588','H30166','932083','399986','399975','H30186'])
  assert.equal(await page.locator('#sectRows a').count(),2*pkg.sectors.indices.length)
  assert.equal(await page.locator('#broadRows a').count(),4)
  assert.equal(pkg.broad.every(r=>r.date===pkg.prior&&r.state==='熊市'),true)
  assert.match(await page.locator('#industryRisk').innerText(),/景旺电子.*19\.19%.*82\.04%/)
  assert.match(await page.locator('#overlap').innerText(),/PCB.*14\.43%.*32 天.*15 天.*4,390\.32/)
  assert.equal(pkg.leaders.returns.length,60)
  assert.equal(pkg.funding.meta.last,'2026-12-25')
  assert.deepEqual([pkg.funding.meta.both,pkg.funding.meta.strict_pair],[5,0])
  assert.match(await page.locator('#metrics').innerText(),/37 \/ 43/)
  assert.match(await page.locator('#headline').innerText(),/3,886\.80.*29 只/)
  assert.match(await page.locator('#decision').innerText(),/3,886\.80.*29 只/)
  const overflow=async()=>page.evaluate(()=>Array.from(document.querySelectorAll('body,header,main,footer,section,.metric,.watchList,.pulse,.grid,.book,.option,.group,.legend,.result,#positions,#positions details')).filter(n=>n.clientWidth>0&&n.scrollWidth>n.clientWidth+1).map(n=>[n.id,n.className,n.scrollWidth-n.clientWidth]))
  for(const width of [320,375,768,940,1440]){
   await page.setViewportSize({width,height:995})
   await page.evaluate(()=>window.scrollTo(0,0))
   assert.deepEqual(await overflow(),[])
   assert.equal(await page.locator('#calc').isHidden(),true)
   await page.click('#broadSummary')
   assert.deepEqual(await overflow(),[])
   await page.click('#broadSummary')
   await page.click('#sectSummary')
   assert.equal(await page.locator('#sectorReading').isVisible(),pkg.sectors.day===pkg.prior)
   if(pkg.sectors.day===pkg.prior)assert.match(await page.locator('#sectorReading').innerText(),/电子元件指数 \+1\.24%.*-22\.77%.*-0\.42%.*金融指数为 \+0\.17%/)
   assert.deepEqual(await overflow(),[])
   await page.click('#sectSummary')
   await page.click('#method summary')
   assert.equal(await page.locator('#flowDetail').isVisible(),true)
   await page.click('#method summary')
   for(const v of ['1','5','3','2']){
    await page.selectOption('#shock',v)
    const expected=[195600,384334,116814].map(x=>'−'+(x*Number(v)/100).toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2})+' 元')
    assert.deepEqual(await page.locator('#impact b').allTextContents(),expected)
    assert.deepEqual(await overflow(),[])
   }
   await page.evaluate(()=>window.scrollTo(0,0))
   if([375,1440].includes(width))await page.screenshot({path:out+'plan'+width+'.png'})
   for(const x of ['strong','missing','weak']){
    await page.click('[data-state='+x+']')
    assert.equal(await page.locator('#case').getAttribute('data-mode'),x)
    assert.equal(await page.locator('#calc').isVisible(),x==='weak')
   }
   assert.deepEqual(await overflow(),[])
   if([375,1440].includes(width))await page.locator('#trial').screenshot({path:out+'trial'+width+'.png'})
   for(const arm of ['price','combined']){
    const g=pkg.groups[arm]
    const block=page.locator('#group-'+arm)
    const result=block.locator('.result')
    const inputs=block.locator('input')
    const money=x=>(x/100).toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2})
    assert.equal(await inputs.count(),g.rows.length)
    for(let i=0;i<=g.rows.length;i++){
     const table=g.rows.slice(i)
     const actual=await result.innerText()
     const valid=table.length>=g.threshold
     if(valid){
      assert.ok(actual.includes(money(table.reduce((s,r)=>s+r.gross,0))))
      assert.ok(actual.includes(money(table.reduce((s,r)=>s+r.fee,0))))
     }else assert.match(actual,/试减 0 元/)
     assert.deepEqual((await block.locator('.option b').allTextContents()).map(Number),g.rows.map((r,j)=>valid&&j>=i?r.reduce:0))
     if(i<g.rows.length)await inputs.nth(i).uncheck()
    }
    for(let i=g.rows.length-1;i>=0;i--)await inputs.nth(i).check()
   }
   await page.click('[data-state=mixed]')
   const query=page.locator('#query')
   for(const value of ['603256','宏和科技']){
    await query.fill(value)
    assert.equal(await page.locator('#positions details[open]').count(),1)
    assert.match(await page.locator('#positions').innerText(),/回购/)
    assert.deepEqual(await overflow(),[])
   }
   await query.fill('<img src=bad>')
   assert.equal(await page.locator('#positions details').count(),0)
   await query.fill('')
   assert.equal(await page.locator('#positions details').count(),43)
  }
  await page.goto('about:blank')
  await page.goto(url+'#holdings')
  assert.ok((await page.locator('#holdings').boundingBox()).y<360)
  assert.deepEqual(errors,[])
  console.log('OK: five widths, four states, two independent groups, all thresholds, 43 positions, '+pkg.news.rows.length+' documents, local only')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
