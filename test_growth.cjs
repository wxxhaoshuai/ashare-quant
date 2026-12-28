/* Local Chromium smoke + data integrity. Synthetic fixture mode stays entirely in memory. */
const fs = require('node:fs')
const path = require('node:path')
const {pathToFileURL} = require('node:url')
const assert = require('node:assert/strict')
const {chromium} = require('playwright')
const fixture = process.argv.includes('--fixture')
const root = __dirname
const read = file => fs.readFileSync(path.join(root, file), 'utf8')
const pageURL = file => pathToFileURL(path.join(root, 'reports', file)).href
const out = path.join(root,'artifacts','browser',fixture?'ui-fixtures':'')
const s = fixture?'fixture':'growth'
fs.mkdirSync(out,{recursive:true})

function mockDashboard(){
  // Only for layout and keyboard tests before real data is ready, never written to reports.
  const plan=JSON.parse(read('growth/plan.json'))
  const dates=Array.from({length:97},(_,i)=>new Date(Date.UTC(2017,i,0)).toISOString().slice(0,10))
  const base=dates.map((_,i)=>Math.round(190000*Math.exp(.004*i+.14*Math.sin(i*.15))))
  const schedule=Array.from({length:74},(_,i)=>{
    const l=Math.max(0,i-1)
    return {key:i?dates[i].slice(0,7):'full',first:dates[l+1],anchor:dates[l],
      last:i?dates[l+24]:dates[96],fixed:i>0&&!(l%24)}
  })
  const benchmark={full:{drawdown:.3,cagr:.06,total:.6},trials:schedule.slice(1).map((t,i)=>({total:base[i+24]/base[i]-1})),
    summary:{worst:schedule[2].key,best:schedule[12].key,median:.12,hits:0,fixed_hits:0,full_within:false}}
  const results={},pairs={}
  for (const [a,spec] of plan.strategies.entries()){
    results[spec.id]={}
    for (const [k,sc] of plan.scenarios.entries()){
      const rows=schedule.map((t,i)=>{
        const start=Math.max(i-1,0)
        const eq=dates.slice(start,start+(i?25:97)).map((_,j)=>Math.round(1e8*Math.exp(
          (.003+.011*Math.cos(i*.2)+a*.001-k*.001)*j+(.16+a*.009)*Math.sin(j/3))))
        const buf=Buffer.alloc(eq.length*4)
        eq.forEach((x,l)=>buf.writeUInt32LE(x,l*4))
        const dd=eq.map((x,l)=>1-x/Math.max(...eq.slice(0,l+1)))
        const drawdown=Math.max(...dd),end_fen=eq.at(-1),within=drawdown<=.25
        return {start,drawdown,within,end_fen,doubled:end_fen>=2e8,hit:end_fen>=2e8&&within,
          cagr:.08,total:end_fen/1e8-1,path:buf.toString('base64'),peak:t.anchor,trough:t.last,
          max_stock:.12,max_industry:.24,average_weight:.78,mean_positions:16.1,fills:130,
          orders:158,turnover:1.8,cost_fen:1234587,gross_dividends:150000,dividend_reserve:30000,
          breach:t.last}
      })
      const ordered=schedule.slice(1).map((t,i)=>[t.key,rows[i+1].total]).sort((x,y)=>x[1]-y[1])
      const trials=rows.slice(1)
      const hits=trials.filter(r=>r.hit).length
      const fixed=trials.filter((r,j)=>r.hit&&j%24===0).length
      results[spec.id][sc]={summary:{worst:ordered[0][0],best:ordered.at(-1)[0],median:ordered[36][1],
        hits,months_touched:trials.filter(r=>r.doubled).length,finished:trials.filter(r=>r.doubled).length,
        loss_count:trials.filter(r=>r.total<0).length,full_within:rows[0].within,fixed_hits:fixed},rows}
      pairs[sc]=[['leader','guard'],['price','rich']].map(([left,right])=>({left,right,higher_return:33,
        lower_risk:58,both:24,median_delta:.09,median_risk_delta:-.1}))
    }
  }
  const exit_stress={},overlap={}
  for(const [k,q] of Object.entries(results)){
    exit_stress[k]={primary:{rejected:4,longest:{weeks:3,code:"测试代码"}},cagr:.05,drawdown:.34}
    overlap[k]={common:[],full_max_dd:Math.max(...plan.scenarios.map(s=>q[s].rows[0].drawdown))}
  }
  const budget=['price','rich','leader'].map(base=>({base,common:base==='leader'?['2019-01','2019-02']:[],
    modes:Object.fromEntries(plan.scenarios.map(s=>[s,{summary:results[base][s].summary,full:results[base][s].rows[0]}]))}))
  const payload={plan,dates,base,schedule,benchmark,results,pairs,accounts:1998,budget,exit_stress,overlap,
    extra_checks:{accounts:666,totals:{max_difference_fen:0}},
    inputs:{quotes:200,weeks:50,rows:1000,fits:30},stamp:'测试专用',audit:{orders:150,max_difference_fen:0}}
  const pack=v=>{let b=Buffer.alloc(4*v.length);v.forEach((x,i)=>b.writeUInt32LE(x,4*i));return b.toString('base64')}
  const extras=plan.strategies.filter(a=>a.risk==="full").map(a=>({id:"cushion_"+a.id,name:a.name+" · 回撤减仓"}))
  const updated=extras.map(a=>({id:a.id.replace('cushion_','peaks_'),name:a.name.replace('回撤减仓','开收盘减仓')}))
  payload.exit_diagnostic=[...plan.strategies,...extras,...updated].map((spec,i)=>{
    let modes={}
    for(const [j,sc] of plan.scenarios.entries()){
      const events=[]
      if(i>0 && !(j===1&&i===2))for(let k=1;k<=2;k++){
        const a=Array.from({length:25},(_,u)=>1e8+Math.min(17,u)*6e6-Math.max(0,u-17)*4e6)
        const first=18, start=k+20
        const n=2e8+(k===1?500000:-1000000)
        events.push({key:dates[start+1].slice(0,7),start,first,signal:dates[start+17],date:dates[start+18],
          original:pack(a),replacement:pack(a.slice(first).map(()=>n)),prior_fen:202000000,
          end_cash_fen:n,end_market_fen:0,end_pending_fen:0,remaining:0,old_hit:false,hit:k===1,
          old_dd:.13861386138613863,old_open_dd:.15,open_dd:.02,drawdown:1-n/202000000,flat:dates[start+18],before:a.at(-1),after:n,
          sale_attempts:10,sale_rejections:0,exit_cost_fen:310000})
      }
      modes[sc]={events,summary:{median:.12,loss_count:17,hits:events.length?1:0,fixed_hits:0},
        gained:events.length?1:0,lost:0,baseline:0,risk:.235,cash:events.length?1:0,below:events.length?1:0,
        fullOpen:{drawdown:.24,upper:.252,within:true,upper_within:false},priorOpen:{hits:[]},postOpen:{hits:events.filter(r=>r.hit).map(r=>r.key)},
        distinct:[],fixed:schedule.filter(t=>t.fixed).map(t=>({key:t.key,total:.08,drawdown:.23,open_dd:.24,hit:false}))}
    }
    return {...spec,modes,openOverlap:{common:['2018-10'],distinct:['2018-10'],open_ok:true,worst:.24},overlap:{common:['2018-10'],distinct:['2018-10'],full_within:true,full_max_dd:.237}}
  })
  return read('growth/dashboard.html').replace('/*EXITVIEW*/',read('growth/exit_view.js')).replace('/*GROWTH*/null',JSON.stringify(payload)).replace(
    '历史模拟　/　未接券商','界面测试　/　虚拟数据')
}

;(async()=>{
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
 const opts={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']}
 if(fs.existsSync(chrome))opts.executablePath=chrome
 const browser=await chromium.launch(opts)
 try{
  const page=await browser.newPage({viewport:{width:1376,height:1050},acceptDownloads:true})
  const errors=[]
  page.setDefaultTimeout(7000)
  page.on('pageerror',e=>errors.push(String(e)))
  page.on('console',e=>{if(e.type()==='error')errors.push(e.text())})
  await page.route(/https?:\/\//,route=>{errors.push('outbound request');return route.abort()})
  const $=selector=>page.locator(selector)
  if(fixture)await page.setContent(mockDashboard())
  else {
    await page.goto(pageURL('index.html'))
    await $('#growthLink').click()
  }
  assert.deepEqual(errors,[])
  await $('#plot svg').waitFor()
  assert.equal(await $('#calendar button').count(),73)
  assert.equal(await $('#fixed button').count(),4)
  assert.equal(await $('#compare tr').count(),9)
  assert.equal(await $('#budgetGrid article').count(),3)
  assert.equal(await $('#exitArm option').count(),15)
  assert.equal(await $('#exitMode option').count(),3)
  assert.equal(await $('#exitPeriods div').count(),4)
  assert((await $('#budgetAudit').innerText()).includes(fixture?'666':'1,332'))
  assert.equal(await $('#account select option').count(),74)
  const integrity=await page.evaluate(()=>{
    let n=0
    const remembered=wi
    for(const name of keys)for(const m of plan.scenarios){
      const q=D.results[name][m]
      let hits=0
      for(wi=0;wi<windows.length;wi++){
        const row=q.rows[wi],a=unpack(row)
        const peak=Math.max(...a.eq)
        if(a.eq[0]!==100000000 || Math.abs(a.eq.at(-1)/1e8-1-row.total)>1e-12)throw Error('incorrect net equity')
        if((row.drawdown<=.25)!==row.within)throw Error('risk gate')
        if(wi){
          const hit=row.within && a.eq.at(-1)>=2e8
          if(hit!==row.hit)throw Error('target gate')
          if(row.touch && peak<2e8)throw Error('touch gate')
          hits+=Number(hit)
        }
        n++
      }
      if(hits!==q.summary.hits)throw Error('count')
    }
    wi=remembered
    return n
  })
  assert.equal(integrity,1998)
  const dimensions=async(width,height)=>{
    await page.setViewportSize({width,height})
    await page.evaluate(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve))))
    const spill=await page.evaluate(()=>({
      main:document.documentElement.scrollWidth-innerWidth,table:el('compare').closest('table').scrollWidth-el('compare').closest('.tablewrap').clientWidth,
      heat:el('calendar').scrollWidth-el('calendar').clientWidth,svg:el('plot').scrollWidth-el('plot').clientWidth,
      budget:el('budgetGrid').scrollWidth-el('budgetGrid').clientWidth,
      exit:el('exitPlot').scrollWidth-el('exitPlot').clientWidth,
      overlap:el('shared').open?el('sharedPlot').scrollWidth-el('sharedPlot').clientWidth:0,
      exitGrid:el('exitPeriodGrid').open?el('exitCalendar').scrollWidth-el('exitCalendar').clientWidth:0
    }))
    for (const [id,x] of Object.entries(spill))assert(x<=1,id+' overflow at '+width+': '+x)
  }
  for(const w of [1376,1024,768,661,620,480,390,320]){
    await dimensions(w,1050)
    if([1376,390,320].includes(w))await page.screenshot({path:path.join(out,s+'-'+w+'.png')})
  }
  await dimensions(1376,970)
  let combinations=0
  for (const sc of ['standard','double','prefunded']){
    await $('[data-mode="'+sc+'"]').click()
    assert((await $('#budgetNote').innerText()).includes(await $('[data-mode="'+sc+'"]').innerText()))
    for (const name of await $('#arm option').evaluateAll(ops=>ops.map(o=>o.value))){
      await $('#arm').selectOption(name)
      assert.equal(await $('#compare .current button').getAttribute('data-arm'),name)
      await $('#window').selectOption('25')
      assert((await $('#accountDates').innerText()).includes('2020-12-31'))
      assert.equal(await $('#kpis dd').count(),4)
      assert.equal(await $('#fixed button[aria-pressed="true"]').count(),1)
      assert.equal(await $('#calendar button[aria-pressed="true"]').count(),1)
      await $('[data-pick="best"]').click()
      await $('[data-pick="worst"]').click()
      await $('[data-pick="median"]').click()
      await $('[data-pick="full"]').click()
      assert.equal(await $('#window').inputValue(),'0')
      assert.equal(await $('#sellStress').isVisible(),sc==='standard')
      assert((await $('#stress').innerText()).includes('三种执行情形'))
      combinations++
    }
  }
  await $('#riskOnly').check()
  const safe=await page.evaluate(()=>keys.filter(k=>fullRisk(qFor(k)).within).length)
  assert.equal(await $('#compare button').count(),safe)
  await $('#riskOnly').uncheck()
  const exits=await page.evaluate(()=>{
    let cases=0,signals=0,empty=0,unchanged=0
    for(const a of exitData)for(const m of plan.scenarios){
      const state=a.modes[m]
      cases++
      if(!state.events.length)empty++
      for(const ev of state.events){
        const p=exitSeries(ev)
        const metric=v=>{
          let peak=0,risk=0
          for(const x of v){peak=Math.max(x,peak);risk=Math.max(risk,1-x/peak)}
          return Math.abs(risk-ev.drawdown)<1e-10&&ev.hit===(v.at(-1)>=2e8&&risk<=.25)
        }
        if(p.before[0]!==1e8||p.before[p.record.first-1]<2e8||!metric(p.after))throw Error('bad exit ledger')
        signals++
      }
      for(const row of state.unchanged||[]){
        const source=row.original||D.results[a.id][m].rows[row.index].path
        const v=unpackFen(source)
        if(v[0]!==1e8||v.at(-1)!==row.after||D.dates[row.start+v.length-1]!==windows[row.index].last)throw Error('untriggered account')
        unchanged++
      }
    }
    return {cases,signals,empty,unchanged}
  })
  assert.equal(exits.cases,45)
  assert(exits.signals>0)
  if(!fixture)assert.equal(exits.signals+exits.unchanged,3285)
  await $('#jumpExit').click()
  for (const sc of ['standard','double','prefunded']){
    await $('#exitMode').selectOption(sc)
    assert.equal(await $('[data-mode="'+sc+'"]').getAttribute('aria-pressed'),'true')
    for (const id of await $('#exitArm option').evaluateAll(ops=>ops.map(o=>o.value))){
      await $('#exitArm').selectOption(id)
      const n=await page.evaluate(()=>availableStarts(exitChoice().modes[mode]).length)
      assert.equal(await $('#exitCase').isVisible(),n>0)
      assert.equal(await $('#exitKey option').count(),n)
      if(!fixture){
        assert.equal(n,73)
        assert.equal(await $('#exitCalendar button').count(),73)
        await $('[data-exit-pick="worst"]').click()
        assert.equal(await $('#exitKey').inputValue(),await page.evaluate(()=>exitChoice().modes[mode].summary.worst))
        assert(!(await $('#exitPlot').innerHTML()).includes('NaN'))
        await $('[data-exit-pick="median"]').click()
        assert(Math.abs(await page.evaluate(()=>exitCurve.record.after/1e8-1-exitChoice().modes[mode].summary.median))<1e-12)
      }
    }
  }
  await $('#exitMode').selectOption('standard')
  if(!fixture){
    await $('#exitArm').selectOption('peaks_leader')
    assert((await $('#exitBound').innerText()).includes('一分钟'))
    assert((await $('#exitSample').innerText()).includes('23 段亏损'))
    assert((await $('#sharedTitle').innerText()).includes('117 个交易日'))
    await $('#sharedTitle').click()
    await $('#sharedPlot svg').waitFor({state:'visible'})
    assert.equal(await $('#sharedRange').getAttribute('max'),'117')
    assert((await $('#sharedEvidence').innerText()).includes('81.4%'))
    await $('#sharedRange').focus()
    await $('#sharedRange').press('Home')
    assert((await $('#sharedAxis').innerText()).includes('2020-05-29'))
    await $('#sharedRange').press('End')
    assert((await $('#sharedAxis').innerText()).includes('2020-11-20'))
    assert((await $('#sharedAxis').innerText()).includes('55.89%'))
    assert(!(await $('#sharedPlot').innerHTML()).includes('NaN'))
    for(const w of [1336,390,320]){
      await dimensions(w,970)
      await $('#shared').screenshot({path:path.join(out,s+'-shared-'+w+'.png')})
    }
    await $('#exitArm').selectOption('base')
    assert(!(await $('#shared').isVisible()))
    await $('#exitArm').selectOption('peaks_leader')
    assert(await $('#shared').isVisible())
    await $('#sharedTitle').click()
    await $('#exitPeriodGrid summary').click()
    for(const w of [1376,1024,768,661,620,480,390,320])await dimensions(w,970)
    await $('#exitCalendar [data-exit-month="2021-01"]').click()
    assert.equal(await $('#exitKey').inputValue(),'2021-01')
    assert((await $('#exitTitle').innerText()).includes('未触发'))
    assert((await $('#exitLabel').innerText()).includes('−7.93%'))
    assert(!(await $('#exitPlot').innerHTML()).includes('退出信号'))
    const [nosale]=await Promise.all([page.waitForEvent('download'),$('#exitExport').click()])
    const unchanged=fs.readFileSync(await nosale.path(),'utf8').trim().split(/\r?\n/).slice(1)
    assert(unchanged.length>480 && unchanged.every(x=>x.split(',')[4]===x.split(',')[5] && x.endsWith(',,')))
    await $('#exitPeriodGrid summary').click()
    await $('[data-exit-pick="first"]').click()
    assert.equal(await $('#exitKey').inputValue(),'2019-01')
    assert((await $('#exitPlot').innerHTML()).includes('退出信号'))
    for(const w of [1336,390,320]){
      await dimensions(w,970)
      await $('#exitStudy').screenshot({path:path.join(out,s+'-focus-'+w+'.png')})
    }
  }
  await $('#exitArm').selectOption('cushion_leader')
  await $('#exitKey').selectOption(await page.evaluate(()=>exitChoice().modes[mode].events[1].key))
  const anchored=await $('#exitKey').inputValue()
  await $('#exitDay').focus()
  await $('#exitDay').press('End')
  const [paired]=await Promise.all([page.waitForEvent('download'),$('#exitExport').click()])
  const records=fs.readFileSync(await paired.path(),'utf8').trim().split(/\r?\n/)
  assert.equal(records.length,Number(await $('#exitDay').getAttribute('max'))+2)
  assert.equal(Number(records.at(-1).split(',')[5]),await page.evaluate(()=>exitCurve.record.after/100))
  assert.equal(paired.suggestedFilename(),'exit-cushion_leader-standard-'+anchored+'.csv')
  for(const w of [1336,390,320]){
    await dimensions(w,970)
    await $('#exitStudy').screenshot({path:path.join(out,s+'-exit-'+w+'.png')})
  }
  if(!fixture){
    await page.reload()
    assert.equal(await $('#exitArm').inputValue(),'cushion_leader')
    assert.equal(await $('#exitKey').inputValue(),anchored)
  }
  await dimensions(1376,970)
  await $('[data-mode="standard"]').click()
  await $('#compare [data-arm="fusion"]').click()
  await $('#fixed [data-window="25"]').click()
  await $('#calendar [data-window="1"]').click()
  assert.equal(await $('#window').inputValue(),'1')
  await $('#day').focus()
  await $('#day').press('Home')
  assert.equal(await $('#day').inputValue(),'0')
  assert((await $('#readout').innerText()).includes('1,000,000.00'))
  await $('#day').press('End')
  const [download]=await Promise.all([page.waitForEvent('download'),$('#download').click()])
  const csv=fs.readFileSync(await download.path(),'utf8').trim().split(/\r?\n/)
  assert.equal(csv.length,Number(await $('#day').getAttribute('max'))+2)
  assert.equal(Number(csv.at(-1).split(',')[4]),await page.evaluate(()=>qFor(arm).rows[wi].end_fen/100))
  assert.equal(download.suggestedFilename(),'growth-fusion-standard-2017-01.csv')
  await $('[href="#method"]').click()
  assert(await $('#method').evaluate(el=>el.open))
  await page.evaluate(()=>document.documentElement.style.scrollBehavior='auto')
  for(const w of [1336,390]){
    await dimensions(w,970)
    for(const area of ['detail','account','budget']){
      await $('#'+area).screenshot({path:path.join(out,s+'-'+area+'-'+w+'.png')})
    }
  }
  if(!fixture){
    await page.reload()
    assert.equal(await $('#arm').inputValue(),'fusion')
    assert.equal(await $('#window').inputValue(),'1')
    await $('#returnLink').click()
    assert((await page.title()).includes('沪深 300'))
  }
  assert.deepEqual(errors,[])
  console.log(JSON.stringify({fixture,integrity,combinations,exits,widths:8,csvRows:csv.length-1,exitRows:records.length-1,errors}))
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
