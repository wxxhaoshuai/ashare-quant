/* Offline desktop and narrow-screen regression tests against the actual signed accounts. */
const fs = require('node:fs'), path = require('node:path'), assert = require('node:assert/strict');
const {chromium} = require('playwright');
const read = name => fs.readFileSync(path.join(__dirname,name),'utf8');
const pref = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const options = {headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']};
if(fs.existsSync(pref))options.executablePath=pref;
const out=path.join(__dirname,'artifacts','browser'); fs.mkdirSync(out,{recursive:true});
const study=JSON.parse(read('artifacts/rotation/result.json'));
const latest=JSON.parse(read('reports/rotation_latest.json')).week;
const reports=JSON.parse(read('reports/notices.json'));
const pct=(v,k=2)=>(v*100).toFixed(k)+'%';
(async()=>{
 const browser=await chromium.launch(options);
 try {
  for(const width of [1390,390,320]){
   const p=await browser.newPage({viewport:{width,height:width<500?844:1000}});
   const $=s=>p.locator(s);
   p.setDefaultTimeout(4000);
   const errors=[],outbound=[];
   p.on('pageerror',e=>errors.push(String(e)));
   await p.route('**/*',route=>{outbound.push(route.request().url());return route.abort()});
   const layout=async()=>{
    const v=await p.evaluate(()=>[document.documentElement.scrollWidth,window.innerWidth]);
    if(v[0]!==v[1])console.log(await p.evaluate(()=>[...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().right>innerWidth&&!e.closest('.scroller')).map(e=>[e.tagName,e.id,e.className,e.getBoundingClientRect().right]).slice(0,6)));
    assert.equal(v[0],v[1],'outer page overflow '+v);
    assert.deepEqual(errors,[]);assert.deepEqual(outbound,[]);
   };
   await p.setContent(read('reports/rotation.html'));
   await layout();
   assert.ok((await $('#asof').innerText()).includes(latest.signal));
   assert.equal(await $('#ranks tr').count(),latest.rows.length);
   assert.ok((await $('#detail h3').first().innerText()).includes(latest.rows[0].name.slice(3)));
   const shots=async(x)=>p.screenshot({path:path.join(out,'phase4-'+x+'-'+width+'.png')});
   await shots('rotation');
   assert.equal(await $('#linked a').getAttribute('href'),'notices.html#'+latest.rows[0].name.slice(0,3));
   await $('#movement summary').click();
   await $('#map tbody tr').first().waitFor();
   assert.equal(await $('#map tbody tr').count(),8);
   assert.equal(await $('#map th').count(),14);
   await $('#movement').evaluate(el=>el.scrollIntoView({block:'start'}));
   await shots('movement');
   await $('#span').selectOption('26');
   await $('#toggleSectors').click();
   assert.ok((await $('#map tbody tr').count())>=latest.rows.length);
   assert.equal(await $('#map th').count(),27);
   await $('#map tbody tr').first().locator('button').first().click();
   await layout();
   await $('#movement summary').click();
   await $('#now').click();
   await $('#ranks tr').nth(2).locator('button').click();
   assert.ok((await $('#detail h3').first().innerText()).includes(latest.rows[2].name.slice(3)));
   await $('#history').click();
   assert.ok((await $('#linked').innerText()).includes(study.history.at(-1).execute));
   await $('#week').selectOption('0');
   assert.ok((await $('#asof').innerText()).includes(study.history[0].signal));
   assert.ok(await $('#back').isDisabled());
   await $('#slider').press('ArrowRight');
   assert.equal(await $('#week').inputValue(),'1');
   await $('#now').click();
   assert.equal(await $('#history').count(),1);
   for (const [k,variants] of Object.entries(study.result)){
    await $('#arm').selectOption(k);
    for(const [sc,pair] of Object.entries(variants)){
     await $('#scenario').selectOption(sc);
     assert.equal(await $('#metrics b').first().innerText(),pct(pair.rotation.full.cagr));
     assert.equal(await $('#metrics b').nth(1).innerText(),pct(pair.rotation.full.risk.drawdown));
     assert.equal(await $('#metrics b').nth(2).innerText(),pair.rotation.summary.hits.length+' / 73');
     assert.equal(await $('#metrics b').nth(3).innerText(),pct(pair.rotation.summary.median));
     assert.equal(await $('#equity path').count(),3);
     await $('#equity').press('Home');assert.ok((await $('#dateInfo').innerText()).includes(study.dates[0]));
     await $('#equity').press('End');assert.ok((await $('#dateInfo').innerText()).includes(study.dates.at(-1)));
     await $('#filter').selectOption('all');assert.equal(await $('#starts tbody tr').count(),73);
     await $('#filter').selectOption('hit');assert.equal(await $('#starts tbody tr').count(),pair.rotation.summary.hits.length);
     await $('#filter').selectOption('loss');assert.equal(await $('#starts tbody tr').count(),pair.rotation.summary.losses);
     await $('#filter').selectOption('fixed');assert.equal(await $('#starts tbody tr').count(),4);
     await $('#starts tbody tr').last().locator('button').click();
     assert.ok((await $('#startDetail').innerText()).includes(pair.rotation.trials[72].first));
     await layout();
    }
   }
   await $('#arm').selectOption('peaks_leader');await $('#scenario').selectOption('standard');
   assert.match(await $('#risk').innerText(),/25\.011%/);
   await $('#study').evaluate(el=>el.scrollIntoView({block:'start'}));await shots('study');
   await p.goto('about:blank');
   await p.setContent(read('reports/notices.html'));
   await p.evaluate(()=>window.scrollTo(0,0));
   await layout();
   assert.equal(await $('#list tr').count(),reports.rows.length);
   await shots('notices');
   for(const [k,n] of Object.entries(reports.counts)){
    await $('[data-k="'+k+'"]').click();
    assert.equal(await $('#list tr').count(),n);
    if(['correction','ignored','superseded'].includes(k)){assert.equal(await $('#rawVal').count(),0)}
    await layout();
   }
   await $('#example').click();
   assert.match(await $('#file').innerText(),/中国国航/);
   assert.match(await $('#rawVal').innerText(),/-0\.16/);
   assert.match(await $('#pdfVal').innerText(),/-2\.40/);
   await shots('conflict');
   await $('[data-k=""]').click();
   await $('#group').selectOption('扩展');
   assert.equal(await $('#list tr').count(),8);
   await $('#group').selectOption('新公司');
   assert.equal(await $('#list tr').count(),6);
   await $('#group').selectOption('');
   await $('#industry').selectOption('C15');
   assert.ok((await $('#file').innerText()).includes('舍得酒业'));
   assert.equal(await $('#list tr').count(),reports.rows.filter(r=>r.industry?.startsWith('C15')).length);
   await $('#industry').selectOption('');
   await $('#search').fill('<img onerror=bad>');
   assert.equal(await $('#list tr').count(),0);assert.equal(await $('img').count(),0);
   for(const r of reports.rows){
    await $('#search').fill(r.id);
    assert.equal(await $('#list tr').count(),1);
    assert.equal(await $('#file a').last().getAttribute('href'),r.url+'#page=1');
    if(r.reason)assert.ok((await $('#file blockquote').innerText()).includes(r.reason.text));
    await layout();
   }
   await p.close();console.log('width',width,'ok');
  }
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
