/* Optional offline interaction test. Set NODE_PATH to the location of Playwright if necessary. */
const path=require('node:path')
const fs=require('node:fs')
const {pathToFileURL}=require('node:url')
const assert=require('node:assert/strict')
const {chromium}=require('playwright')
const report=base=>pathToFileURL(path.resolve(__dirname,'reports',base+'.html')).href
const out=path.resolve(__dirname,'artifacts','browser')
fs.mkdirSync(out,{recursive:true})
;(async()=>{
 const launch={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 if(fs.existsSync(chrome))launch.executablePath=chrome
 const browser=await chromium.launch(launch)
 try{
  const page=await browser.newPage({viewport:{width:1336,height:990},acceptDownloads:true})
  const errors=[]
  page.on('pageerror',err=>errors.push(String(err)))
  page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())})
  await page.route(/https?:\/\//,route=>{errors.push('outbound connection');return route.abort()})
  const $=q=>page.locator(q)
  await page.goto(report('index'))
  page.setDefaultTimeout(5000)
  const verify=async count=>{
   await $('#rows tr').first().waitFor()
   assert.equal(await $('#rows tr').count(),count)
   assert.equal(await $('#curve path').count(),5)
   assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true)
   assert.equal(await page.evaluate(()=>Array.from(document.querySelectorAll('svg path')).every(p=>!p.getAttribute('d').includes('NaN'))),true)
   assert.equal(await page.evaluate(()=>/undefined|NaN|Infinity|\\u0000/.test(document.body.innerText)),false)
  }
  assert.match(await $('#message').textContent(),/未通过保留期/)
  for(const [width,height] of [[1336,990],[768,1024],[390,844],[320,740]]){
    await page.setViewportSize({width,height})
    await verify(5)
    assert.match(await $('#cards').innerText(),/-8,283\.61/)
    if(width===1336||width===390){
      await page.screenshot({path:path.join(out,'reserved-'+width+'.png'),fullPage:true})
      if(width===1336)await page.screenshot({path:path.resolve(__dirname,'reports','dashboard.png')})
    }
    await $('#months button').first().click()
    assert.match(await $('#monthInfo').innerText(),/2025-01/)
    await $('#months button').last().click()
    assert.match(await $('#monthInfo').innerText(),/2026-12/)
    console.log('width',width,'monthly buttons',await $('#months button').count())
  }
  await page.setViewportSize({width:1336,height:990})
  const [d]=await Promise.all([page.waitForEvent('download'),$('#csv').click()])
  const csv=fs.readFileSync(await d.path(),'utf8').trim().split(/\r?\n/)
  assert.equal(csv.length,472)
  assert.match(csv.at(-1),/2026-12-11,低波动与趋势,标准成本,991716.39/)
  for (const line of csv.slice(1)){
     const row=line.split(',')
     assert.equal(Math.round(100*Number(row[3])),Math.round(100*(Number(row[9])+Number(row[10])+Number(row[11]))))
  }
  await $('#curve').hover()
  assert.match(await $('#tooltip').textContent(),/全收益/)
  await $('#curve').click()
  assert.ok(await $('#dayResult').isVisible())
  assert.equal(await $('#pickDay option').count(),471)
  await $('#pickDay').selectOption('471')
  assert.match(await $('#dayResult').innerText(),/991,716\.39/)
  assert.equal(await $('#nextDay').isDisabled(),true)
  await $('#prevDay').click()
  assert.equal(await $('#pickDay').inputValue(),'470')
  await $('#scenario').selectOption('double')
  assert.match(await $('#cards').innerText(),/-2\.17%/)
  await $('#scenario').selectOption('prefunded')
  assert.match(await $('#cards').innerText(),/0\.96%/)
  await $('#period').selectOption('2025')
  await $('button[data-code="equal"]').click()
  assert.match(await $('#curveTitle').innerText(),/动态等权账户/)
  const method=$('main details.note:not(.inspect)')
  assert.equal(await method.locator('summary').innerText(),'查看计算方法与限制')
  await method.locator('summary').click()
  assert.ok(await method.locator('p').first().isVisible())
  await $('#devLink').click()
  await page.waitForFunction(()=>document.title.includes('开发期'))
  await verify(8)
  assert.match(await $('#cards').innerText(),/52\.40%/)
  await $('#period').selectOption('test')
  await $('#scenario').selectOption('double')
  await $('button[data-code="alpha"]').click()
  assert.match(await $('#cards').innerText(),/-4\.92%/)
  await $('#holdLink').click()
  await page.waitForFunction(()=>document.title.includes('保留期'))
  await verify(5)
  let total=0
  for(const [url,n] of [['reserved',5],['research',8]]){
    await page.goto(report(url))
    await verify(n)
    total+=await page.evaluate(()=>{
     let changes=0
     for(const p of document.querySelectorAll('#period option'))for(const n of document.querySelectorAll('#name option'))for(const s of document.querySelectorAll('#scenario option')){
        const select=(id,v)=>document.getElementById(id).value=v
        select('period',p.value);select('name',n.value);select('scenario',s.value)
        document.getElementById('period').dispatchEvent(new Event('change'))
        if(/undefined|NaN|Infinity/.test(document.body.innerText))throw Error('invalid number')
        if(document.querySelectorAll('#months button[aria-pressed=true]').length!==1)throw Error('bad month state')
        changes++
     }
     return changes
    })
  }
  assert.equal(total,123)
  assert.deepEqual(errors,[])
  console.log('Verified',total,'states, page navigation, local CSV, monthly drilldown and chart tooltip')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
