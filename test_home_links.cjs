/* Offline navigation check. Live GETs to the local service require --live. */
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const url=pathToFileURL(path.resolve("reports","index.html")).href
const live="http://127.0.0.1:8769/"
const checkLive=process.argv.includes('--live')
const out='tmp/review'
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const options={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
 const bin=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(bin))options.executablePath=bin
 const browser=await chromium.launch(options)
 try{
  const page=await browser.newPage()
  page.setDefaultTimeout(8000)
  const errors=[]
  let allow=false
  page.on("pageerror",err=>errors.push(err.message))
  await page.route(/^https?:/,route=>{
   const req=route.request()
   if(allow&&req.method()==='GET'&&[live,live+'api/status',live+'favicon.ico'].includes(req.url()))return route.continue()
   errors.push('unexpected remote connection')
   return route.abort()
  })
  await page.goto(url)
  assert.equal(await page.title(),"A 股量化系统")
  assert.equal(await page.locator("h1").count(),1)
  const nav=await page.locator('#home a').evaluateAll(links=>links.map(a=>[a.id,a.getAttribute("href")]))
  assert.equal(nav.length,22)
  assert.equal(await page.locator("#nextSessionLink").getAttribute('href'),"plan_20261229.html")
  const first=JSON.parse(fs.readFileSync('artifacts/forward/signals/2026-12-25.json','utf8')).plan
  const topNames=await page.locator('.guideCases small').allTextContents()
  for(const [i,arm] of first.policy.profiles.entries()){
   const top=Object.values(first.stocks).find(s=>s[arm+'_rank']===1)
   assert.ok(topNames[i].endsWith(top.name))
  }
  const bank=first.stocks['sh.601818']
  const text=await page.locator('.guideExample').textContent()
  assert.ok(text.includes(bank.name))
  assert.deepEqual(Array.from(text.matchAll(/第 (\d+)/g),m=>Number(m[1])),first.policy.profiles.map(k=>bank[k+'_rank']))
  assert.deepEqual([first.policy.positions,first.policy.industry_limit,first.policy.keep_rank,first.policy.drawdown_pct],[20,4,60,25])
  assert.equal(await page.locator('#strategy').evaluate(el=>el.open),false)
  assert.match(await page.locator('.homeHint').innerText(), /首日记录.*实时模拟盘.*启动模拟盘\.command/)
  assert.match(await page.locator('#compareLink').innerText(), /离线对账/)
  for(const [key,href] of nav){
   if(href===live)assert.equal(key,"liveLink")
   else assert.ok(fs.existsSync(path.resolve('reports',href.split('#')[0])),href)
  }
  for(const width of [320,375,390,768,1024,1440]){
   await page.setViewportSize({width,height:990})
   await page.evaluate(()=>window.scrollTo(0,0))
   const overflow=await page.evaluate(()=>Array.from(document.querySelectorAll('body,#home,#home a,#home section')).filter(n=>n.scrollWidth>n.clientWidth+1).map(n=>n.id))
   assert.deepEqual(overflow,[])
   const y=await page.locator('#liveLink').boundingBox()
   assert.ok(y.y+y.height<340)
   if(width===1440||width===375)await page.screenshot({path:out+'/home'+width+'.png'})
   await page.click('#strategy summary')
   assert.ok(await page.locator('#strategy dl').isVisible())
   assert.equal(await page.locator('.guideCases h3').count(),3)
   assert.deepEqual(await page.evaluate(()=>Array.from(document.querySelectorAll('body,.strategyGuide,.guideCases,.guideBody,.guideBody dl,.guideBody dd')).filter(n=>n.scrollWidth>n.clientWidth+1).map(n=>n.className)),[])
   if(width===1440||width===375)await page.locator('#strategy').screenshot({path:out+'/how'+width+'.png'})
   await page.click('#strategy summary')
   assert.equal(await page.locator('#strategy').evaluate(el=>el.open),false)
  }
  await page.goto('about:blank')
  await page.goto(url+'#strategy')
  await page.locator('.guideExample').waitFor()
  assert.equal(await page.title(),'A 股量化系统')
  assert.ok((await page.locator('#strategy').boundingBox()).y<65)
  await page.goto('about:blank')
  for(const [key,href] of nav){
   if(href===live)continue
   await page.goto(url)
   const a=page.locator('#home a[href="'+href+'"]')
   await a.click()
   await page.waitForURL(new URL(href,url).href)
   assert.ok(await page.title(),key)
   if(key==='entryLink'){
    assert.ok((await page.locator('#entriesList details').count())>0)
    assert.ok((await page.locator('#entries').boundingBox()).y<80)
   }
  }
  await page.goto(url)
  await page.click('#devLink')
  await page.waitForFunction(()=>document.title.includes('开发期'))
  assert.equal(await page.locator('#rows tr').count(),8)
  await page.click('#holdLink')
  await page.waitForFunction(()=>document.title.includes('保留期'))
  assert.equal(await page.locator('#rows tr').count(),5)
  if(checkLive){
   allow=true
   await page.click('#liveLink')
   await page.waitForURL(live)
   await page.locator('#ready').waitFor()
   assert.equal(await page.locator('#accounts .account').count(),3)
   console.log('live page',await page.locator('#conn').innerText())
  }
  assert.deepEqual(errors,[])
  console.log('OK: 21 report links, two historical views, six widths, read-only')
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
