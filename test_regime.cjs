/* Offline rendering test of the self-contained V3 dashboard, no URL navigation. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const {chromium}=require('playwright')
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf8')
const archive=JSON.parse(read('artifacts/regime/result.json'))
const sample=JSON.parse(read('reports/regime_observation.json'))
const html=read('reports/regime.html')
const out=path.join(__dirname,'artifacts','browser')
fs.mkdirSync(out,{recursive:true})
;(async()=>{
  const opts={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
  const bin=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  if(fs.existsSync(bin))opts.executablePath=bin
  const browser=await chromium.launch(opts)
  try{
    const p=await browser.newPage()
    const $=s=>p.locator(s)
    const errors=[]
    p.setDefaultTimeout(4500)
    p.on('pageerror',e=>errors.push(String(e)))
    p.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())})
    await p.route('**/*',r=>{errors.push('outbound');return r.abort()})
    await p.setContent(html)
    const verify=async()=>{
      assert.deepEqual(errors,[])
      assert.deepEqual(await p.evaluate(()=>({
        overflow:document.documentElement.scrollWidth>innerWidth,
        invalid:/undefined|Infinity|NaN/.test(document.body.innerText),
        svg:[...document.querySelectorAll('svg path')].some(x=>/NaN|undefined|Infinity/.test(x.getAttribute('d')))
      })),{overflow:false,invalid:false,svg:false})
    }
    await verify()
    assert.equal(await $('#pick option').count(),408)
    assert.equal(await $('#month option').count(),73)
    assert.ok((await $('#stamp').innerText()).includes(sample.signal))
    assert.ok((await $('#metrics').innerText()).includes(sample.level.toFixed(2)))
    for(const w of [1344,1024,981,768,741,740,428,390,320]){
      await p.setViewportSize({width:w,height:950})
      await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))))
      await verify()
      if([1344,390,320].includes(w)){
        await p.screenshot({path:path.join(out,'regime-'+w+'.png')})
        if(w===1344)await $('#compare').screenshot({path:path.join(out,'regime-compare.png')})
      }
      await $('#explain').click()
      assert.ok((await $('#text').inputValue()).includes(sample.signal))
      await p.keyboard.press('Escape')
      assert.equal(await $('#brief').isVisible(),false)
      await $('#prev').click()
      await $('#next').click()
      await verify()
      await p.evaluate(()=>scrollTo(0,0))
    }
    const weeks=await p.evaluate(()=>{
      const out=[],slider=document.querySelector('#week')
      for(let i=0;i<=Number(slider.max);i++){
        slider.value=i;slider.dispatchEvent(new Event('input'))
        out.push(['when','facts','timing','badge'].map(k=>document.getElementById(k).textContent))
      }
      return out
    })
    for(let i=0;i<weeks.length;i++){
      const w=archive.weeks[i],u=weeks[i]
      assert.ok(u[0].includes(w.signal)&&u[1].includes(w.level.toFixed(2))&&u[2].includes(w.execute))
      assert.ok(u[2].includes((w.cap*100).toFixed(0)+'%'))
    }
    for(let y=2017;y<=2024;y++){
      await $('#year').selectOption(String(y))
      const dates=archive.weeks.filter(x=>x.execute.startsWith(String(y)))
      assert.equal(await $('#pick option').count(),dates.length)
      assert.ok((await $('#historyCount').innerText()).includes(String(dates.length)))
      await $('#pick').selectOption('0')
      await $('#explainWeek').click()
      const source=await $('#text').inputValue()
      assert.ok(source.includes(dates[0].signal)&&!source.includes(dates[0].execute)&&!source.includes('账户'))
      await $('#close').click()
      await verify()
    }
    await $('#year').selectOption('all')
    await p.setViewportSize({width:1280,height:900})
    for(const arm of Object.keys(archive.result))for(const scenario of Object.keys(archive.result[arm])){
      await $('#arm').selectOption(arm);await $('#cost').selectOption(scenario)
      const q=archive.result[arm][scenario]
      assert.ok((await $('#sizing').textContent()).includes((q.on.weekly.at(-1).actual*100).toFixed(2)+'%'))
      const cards=await $('#stats .stat').allTextContents()
      const tests=await p.evaluate(()=>{
        const el=document.querySelector('#month'),a=[]
        for(let i=0;i<el.options.length;i++){
          el.value=String(i);el.dispatchEvent(new Event('change'))
          a.push([...document.querySelectorAll('#trial tr')].map(tr=>tr.textContent))
        }
        return a
      })
      for(const [i,k] of ['off','on','flat'].entries()){
        assert.ok(cards[i].includes((q[k].full.end_fen/1e6).toFixed(2)))
        for(const [j,t] of q[k].trials.entries()){
          assert.ok(tests[j][i].includes((t.end_fen/1e6).toFixed(2)))
          assert.ok(tests[j][i].endsWith(t.qualified?'是':'否'))
        }
      }
      for(const k of ['best','worst']){
        await $('#'+k).click()
        assert.equal(await $('#month option:checked').innerText(),q.on.summary[k])
      }
      await verify()
    }
    console.log('9 widths · 408 weeks · 8 year filters · 6 comparisons · 1,314 trial rows · no page or network errors')
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
