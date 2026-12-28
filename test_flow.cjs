/* Offline, temporary-profile tests of the generated local research dashboard. */
const fs=require('node:fs'), path=require('node:path'), {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict'),{chromium}=require('playwright');
const fixture=process.argv.includes('--fixture');
const container=fixture?path.resolve(__dirname,'tmp/flow_audit/dummy'):__dirname;
const root=path.join(container,'reports'),out=path.join(container,'artifacts/browser');
fs.mkdirSync(out,{recursive:true});
const file=path.join(root,'flow.html'),html=fs.readFileSync(file,'utf8');
const d=JSON.parse(html.match(/<script type="application\/json" id="data">(.+?)<\/script>/)[1]);
assert.deepEqual(d,JSON.parse(fs.readFileSync(path.join(root,'flow.json'),'utf8')));
assert.equal(d.trading_allowed,false);
assert.equal(Boolean(d.test_fixture),fixture);
if(d.exchange){
 const h=d.exchange;
 assert.equal(h.details.coverage.weeks,100);assert.equal(h.details.coverage.valid_weeks,96);
 assert.equal(h.accounts.length,21);assert.equal(h.periods.length,100);
 for(const a of h.accounts){
  const line=h.equity[a.model][a.pool][a.mode];
  assert.equal(line.length,472);assert.equal(line.at(-1),a.end_fen);
  assert.equal(line[0],100000000);assert.equal(a.error_fen,0);
  assert.equal(a.orders,a.rejected+a.fills);
 }
 for(const s of d.stocks){
   assert(Math.abs(s.funded-s.combined-s.delta_share-s.delta_shift-s.delta_blocks)<1e-10);
   assert.equal(h.tracks[s.code].at(-1).funded_score,s.funded_score);
   assert(s.prior_signal<d.coverage.first);
   assert.equal(s.run_weeks>0,s.both);
   assert(s.weeks_both<=s.weeks_known&&s.weeks_known<=13&&s.run_weeks<=s.weeks_both);
 }
 if(!fixture)assert.equal(h.summary.sessions,491);
}
assert.equal(d.models,896);assert.equal(d.accounts_n,2025);assert.equal(d.inputs.length,181);
assert.equal(d.coverage.aligned,9);assert.equal(d.stocks.filter(s=>s.both).length,9);
for(const s of d.stocks){
 const detail=d.detail[s.code];
 assert.equal(detail.credit.length,20);
 assert.equal(detail.quotes.length,20);
 assert(detail.credit.every(v=>v.date<s.signal));assert(detail.quotes.every(v=>v.date<=s.signal));
 assert.equal(detail.trend.at(-1).score,s.score);
 assert(!('gain' in s));assert.equal(s.execute,'');
 assert(Math.abs(s.rel_sum-Object.keys(d.parts).reduce((z,k)=>z+s['rel_part_'+k],0))<1e-10);
}
const local=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const opt={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']};
if(fs.existsSync(local))opt.executablePath=local;
(async()=>{
 const browser=await chromium.launch(opt);
 const errors=[],requests=[];
 try{
  for(const width of [1366,390,768,320]){
   const height=width>1000?945:848;
   const ctx=await browser.newContext({viewport:{width,height},locale:'zh-CN',offline:true,acceptDownloads:true});
   const page=await ctx.newPage();
   page.setDefaultTimeout(5000);
   page.on('pageerror',e=>{errors.push(String(e));console.error(e)});
   page.on('console',e=>{if(e.type()==='error')errors.push(e.text())});
   page.on('request',r=>{if(!r.url().startsWith('file:'))requests.push(r.url())});
   const $=s=>page.locator(s),click=s=>$(s).first().click(),tab=key=>click('[data-view="'+key+'"]');
   const has=async(s,text)=>assert((await $(s).first().innerText()).includes(text),s+' missing '+text+' at '+width);
   const layout=async(key,save=false)=>{
    const dims=await page.evaluate(()=>({
      left:document.documentElement.scrollWidth-window.innerWidth,
      nonfinite:/NaN|undefined|Infinity|null%|\[object Object\]/.test(document.body.innerText),
      paths:[...document.querySelectorAll('svg path')].filter(el=>/NaN|undefined/.test(el.getAttribute('d'))).length,
      bad:[...document.querySelectorAll('.strip,.tabs,.card,.slots,.col,.tools,.grid,.spread,.note,.base,.compare')].filter(v=>v.clientWidth&&v.scrollWidth>v.clientWidth+3).map(v=>[v.id||v.className,v.clientWidth,v.scrollWidth])
    }));
    if(save&&(width===390||width===1366)){
      await page.evaluate(()=>window.scrollTo(0,0));
      await page.screenshot({path:path.join(out,'flow-'+key+'-'+width+'.png')});
    }
    assert.deepEqual(errors,[]);assert.deepEqual(requests,[]);
    assert(dims.left<=1&&!dims.nonfinite&&!dims.paths&&!dims.bad.length,JSON.stringify({width,key,...dims}));
    const refs=await page.locator('a[href]').evaluateAll(as=>as.map(a=>a.getAttribute('href')));
    for(const url of refs)if(!/^https?:|^#/.test(url))assert(fs.existsSync(path.join(root,url.split('#')[0])),url);
   };
   const to=file=>pathToFileURL(path.resolve(root,file)).href;
   await page.goto(to('index.html'));await click('#flowLink');
   await page.waitForURL('**/flow.html#flow');
   await layout('flow',true);await has('#count','9 / 298');await has('#takeaway','不足以确认');
   await has('#detail','民生银行');
   await has('#roster','2026-12-14');await has('#roster','9 只中有 0 只调出');
   if(d.exchange){
     await has('#repeats',d.coverage.comparison.day);
     await has('#context','两期都符合的有 '+d.coverage.comparison.matched+' 只');
     await has('#repeats','13 周');
   }
   await click('[data-code="sz.000725"]');await has('#detail','京东方A');await has('#detail','持续减少');
   await click('#creditDetail summary');assert.equal(await $('#creditDetail tbody tr').count(),20);
   await click('#quoteDetail summary');assert.equal(await $('#quoteDetail tbody tr').count(),20);
   await layout('detail');
   await click('#crossView');await has('#detail','京东方A');assert.equal(await $('.compare').count(),5);
   await click('#crossView');await has('#detail','京东方A');
   await $('#query').fill('600919');await has('#detail','江苏银行');await has('#count','1 / 298');
   await $('#query').fill('688009');await has('#detail','已调出沪深 300');
   await $('#query').fill(d.coverage.membership.new[0].code.slice(-6));await has('#empty','未生成评分');
   await $('#query').fill('没有这家公司');assert(await $('#empty').isVisible());
   await $('#query').fill('货币金融');assert((await $('#list tr').count())>1);
   for(const [value,count] of Object.entries({pressure:40,credit:120,alert:186,weak:15,balance:7,removed:30,all:298})){
     await $('#set').selectOption(value);assert.equal(await $('#list tr').count(),count)
   }
   await $('#order').selectOption('turn_20');await has('#detail',d.stocks.toSorted((a,b)=>a.turn_20-b.turn_20)[0].name);
   await $('#set').selectOption('top20');await has('#count','20 / 298');
   await has('#context','第 42 名');await click('#inspectTogether');await has('#count','9 / 298');
   await click('#clear');await has('#count','9 / 298');
   await tab('score');await has('#detail','江苏银行');await has('#count','298 / 298');await has('#strip','110');
   await has('#roster','原综合前 20 名中有 1 只调出');await layout('score',true);
   if(width===1366){
     const [download]=await Promise.all([page.waitForEvent('download'),click('a[download][href="flow_stocks.csv"]')]);
     assert.equal(download.suggestedFilename(),'flow_stocks.csv');
     assert(fs.readFileSync(await download.path()).equals(fs.readFileSync(path.join(root,download.suggestedFilename()))));
   }
   if(d.exchange){
     await $('#set').selectOption('fundtop');await has('#count','20 / 298');await $('#order').selectOption('funded_score');
     await has('#detail',d.stocks.toSorted((a,b)=>b.funded-a.funded)[0].name);
     await has('#detail','融资买入信息');
     await click('#detail a[href="#exchange"]');await page.waitForURL('**/flow.html#exchange');await $('#exStats table').first().waitFor({state:'visible'});
     await has('#exStats','剔除异常日');await has('#exEstimator','至少 52 个');await has('#exCursor','2026-12-11');
     await has('#exCoverage','最大账差 0 分');await layout('exchange',true);
     assert.equal(await $('#exLedger details[open] tbody tr').count(),7);
     if(!fixture)await has('#exchangeStrip','99.97%');
     assert.equal(await $('#exStats details tbody tr').count(),100);
     const choices=width===1366?['standard','double','prefunded']:['double'];
     for(const m of choices){
      await $('#exMode').selectOption(m);
      for(const e of ['combined','price','learned']){
        await $('#exPair').selectOption(e);
        const target=d.exchange.accounts.find(s=>s.model===(e==='price'?'price':'combined')&&s.mode===m&&s.pool===(e==='learned'?'learned':'high'));
        await has('#exAccount',(100*target.total).toFixed(2)+'%');
        const months=d.exchange.monthly[e][m];
        await has('#monthly summary','跑赢 '+months.wins+' 个月，落后 '+months.losses+' 个月');
        await click('#monthly summary');assert.equal(await $('#monthly tbody tr').count(),e==='learned'?11:24);
        await has('#monthly','2026-12-11 止');
        await has('#monthly',Math.abs(months.delta_fen/100).toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2}));
        assert.equal(months.wins+months.losses+months.ties,months.months);
        await $('#exTick').press('Home');await has('#exCursor','2024-12-31');
        await $('#exTick').press('End');await has('#exCursor','2026-12-11');
      }
     }
     await click('#exLedger details:last-of-type summary');
     await click('#exStats details summary');await click('#exCoverage details summary');
     await layout('expandedExchange');
   }
   await tab('backtest');await has('#accountStrip','-12.10%');await has('#windows','不足两年');
   assert.equal(await $('#ablation tr').count(),9);await has('#cursor','879,027.95');await layout('backtest',true);
   await click('[data-arm="residual"] button');await has('#impact','91.8%');await has('#accountStrip','+3.61%');
   await $('#mode').selectOption('double');await has('#accountStrip','-0.32%');
   await $('#mode').selectOption('prefunded');await has('#accountStrip','+11.55%');
   await $('#mode').selectOption('standard');await $('#period').selectOption('dev');
   await $('#arm').selectOption('price');await has('#accountStrip','4 / 73');await has('#accountStrip','23.77%');
   await click('#windows summary');assert.equal(await $('#windows tbody tr').count(),73);
   await $('#tick').press('Home');await has('#cursor','1,000,000.00');await $('#tick').press('End');await has('#cursor','2,054,652.57');
   await layout('windows');
   await tab('factors');await layout('factors',true);
   for(const [k,n] of Object.entries({hit:8,all:173,Alpha158:158,'扩展项':15,'组合评分':7})){
     await $('#factorSet').selectOption(k);assert.equal(await $('#factorRows tr').count(),n)
   }
   await $('#factorSet').selectOption('hit');await $('#factorQuery').fill('CORD30');await has('#factorCount','1 条');
   await has('#factorRows','-0.0612');await $('#factorQuery').fill('XXXXX');await has('#factorRows','没有找到');
   await page.goto(to('flow.html')+'#backtest');await page.reload();await has('#accountStrip','-12.10%');await layout('link');
   await ctx.close();console.log('资金看板交互核对通过',width)
  }
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
