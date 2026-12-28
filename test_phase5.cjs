/* Verify the offline research UI without connecting to sites or the user's browser profile. */
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const html=fs.readFileSync(path.join(__dirname,process.argv[2]||'reports/surprise.html'),'utf8');
const data=JSON.parse(html.match(/<script type="application\/json" id="data">(.+?)<\/script>/)[1]);
assert.equal(data.trading_allowed,false);
assert.equal(data.catalog.filter(r=>r[8]).length,data.stats.files);
assert.equal(new Set(data.catalog.map(r=>r[0])).size,data.stats.catalog);
const reviewed=JSON.parse(fs.readFileSync(path.join(__dirname,'surprise/readings.json'),'utf8')).items;
const demonstration=JSON.parse(fs.readFileSync(path.join(__dirname,'surprise/manual_review_30.json'),'utf8'));
const webTrial=JSON.parse(fs.readFileSync(path.join(__dirname,'surprise/chatgpt_web_30.json'),'utf8'));
assert.deepEqual(data.quiz.web,webTrial);
assert.equal(data.checks.web.provider,'web');
assert.equal(data.checks.web.full_quotes,24);
assert.equal(data.checks.web.quotes,21);
assert.equal(data.checks.web.classified,30);
assert.equal(data.checks.web.strict,24);
assert.ok(!data.checks.scores.some(r=>r.provider==='web'));
assert.equal(demonstration.exam,data.quiz.id);
assert.equal(Object.keys(demonstration.answers).length,30);
if(!process.argv[2]){
 const file=fs.readFileSync(path.join(__dirname,'reports/surprise_test.txt'),'utf8');
 assert.equal((file.match(/【编号 \d{10}】/g)||[]).length,30);
 assert(file.includes(data.quiz.id));
 assert(!/\/Users\/|API_KEY|Qwen3|超预期组|模型得分|wrong_accepted|回测收益/.test(file));
 const hash=file=>require('node:crypto').createHash('sha256').update(file).digest('hex');
 const trial=JSON.parse(fs.readFileSync(path.join(__dirname,'reports/surprise_chatgpt_run.json'),'utf8'));
 assert.equal(hash(file),trial.input_sha256);
 const submitted=fs.readFileSync(path.join(__dirname,'reports/surprise_chatgpt_web.json'),'utf8');
 assert.equal(hash(submitted),trial.response_sha256);
 assert.deepEqual(JSON.parse(submitted),webTrial);
}
assert.equal(reviewed.length,14);
for(const doc of reviewed){
 const found=data.drivers[doc.id];
 assert.ok(found,doc.id);
 for(const x of doc.evidence)assert(found.some(v=>v.tag===x.tag&&v.page===x.page&&v.quote===x.quote));
}
for(const annual of Object.values(data.annual).filter(r=>r.file)){
 assert.match(annual.file,/^data\/surprise\/annual_pdf\/\d{10}\.pdf$/);
 assert(fs.existsSync(path.join(__dirname,annual.file)));
 if(annual.value)assert(annual.page>0);
}
for(const row of data.catalog.filter(r=>r[8])){
 assert.ok(data.proofs[row[0]],row[0]);
 if(row[7]==='双源相符')assert.equal(data.proofs[row[0]].pdf,data.proofs[row[0]].feed);
 if(row[7]==='金额冲突')assert.notEqual(data.proofs[row[0]].pdf,data.proofs[row[0]].feed);
 assert.match(row[8],/^data\/(surprise\/pdf|disclosures)\/\d{10}\.pdf$/);
 assert(fs.existsSync(path.join(__dirname,row[8])));
}
for(const paper of Object.values(data.papers).flat().filter(r=>r.archive)){
 assert.match(paper.id,/^AP\d+$/);
 assert(fs.existsSync(path.join(__dirname,'data/surprise/broker_pdf',paper.id+'.pdf')));
}
if(!process.argv[2]){
 assert(fs.readFileSync(path.join(__dirname,'reports/index.html'),'utf8').includes('id="surpriseLink" href="surprise.html"'));
 assert.deepEqual(JSON.parse(fs.readFileSync(path.join(__dirname,'reports/surprise.json'),'utf8')),data);
}
const folder=path.join(__dirname,'artifacts','browser');
fs.mkdirSync(folder,{recursive:true});
const local=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const options={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']};
if(fs.existsSync(local))options.executablePath=local;
(async()=>{
const browser=await chromium.launch(options);
try{
for(const w of [1410,390,320]){
 const p=await browser.newPage({viewport:{width:w,height:w<500?873:1060},locale:'zh-CN',offline:true});
 const errors=[],net=[];
 p.on('pageerror',err=>errors.push(String(err)));p.on('request',r=>net.push(r.url()));
 p.setDefaultTimeout(4200);await p.setContent(html,{waitUntil:'load'});const $=q=>p.locator(q);
 const verify=async()=>{
  assert.deepEqual(errors,[]);
  assert.deepEqual(net,[]);
  const overflow=await p.evaluate(()=>document.documentElement.scrollWidth-innerWidth);
  assert(overflow<=1,'page overflow '+w+' '+overflow);
  assert(!/NaN|undefined|Infinity|\\u003c/.test(await p.locator('body').innerText()),'bad number or escaping');
 };
 await verify();assert.equal(await $('#cases button').count(),7);
 for(const href of await $('a[download]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href')))){
   if(!process.argv[2])assert(fs.existsSync(path.join(__dirname,'reports',href)),href);
 }
 await p.screenshot({path:path.join(folder,'surprise-'+w+'.png')});
 if(w===1410)await p.screenshot({path:path.join(folder,'surprise-full.png'),fullPage:true});
 await $('#cases button').nth(1).click();
 assert((await $('#detail').innerText()).includes((await $('#cases button strong').nth(1).innerText()).trim()));
 await $('#pager button').last().click();assert((await $('#pager').innerText()).includes('2 /'));
 await $('#directions [data-key="above"]').click();await verify();
 const expected=data.events.filter(r=>r.mode==='analyst'&&r.direction==='above');
 assert.equal(await $('#cases button').count(),Math.min(7,expected.length));
 if(expected.length){
  assert.equal(await $('#detail table tr td:first-child').count(),data.papers[expected[0].id].length);
  assert((await $('#detail').innerText()).includes('容差上界'));
 }
 const excerpt=reviewed.find(ref=>ref.id==='1218978794');
 await $('#search').fill(excerpt.id);
 const quoted=await $('#detail .reasons').innerText();
 for(const x of excerpt.evidence)assert(quoted.includes(x.quote));
 const link=await $('#detail a.reason-link').first().getAttribute('href');
 assert(link.endsWith(excerpt.id+'.pdf#page='+excerpt.evidence[0].page));
 const compare=expected.find(e=>e.id===excerpt.id);
 const summary=data.annual[compare.code+'-'+compare.period];
 if(summary?.file){
   const ref=await $('#detail .annual-file').getAttribute('href');
   assert(ref.includes(summary.file));
   if(summary.page)assert(ref.endsWith('#page='+summary.page));
 }
 await verify();
 if(w===1410){
   await $('#detail .reasons').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(folder,'surprise-reading.png')});
   const download=p.waitForEvent('download',{timeout:12000});
   await $('#detail [data-packet]').click();
   const localText=fs.readFileSync(await (await download).path(),'utf8');
   assert(localText.includes('【第 2 页】'));
   assert(localText.includes(excerpt.sha));
   assert(localText.includes('id='+excerpt.id));
   assert.equal((localText.match(/【公告】/g)||[]).length,1);
   assert(!/API_KEY|\/Users\/|超预期组/.test(localText));
   if(!process.argv[2]){
     const batch=fs.readFileSync(path.join(__dirname,'reports/surprise_review.txt'),'utf8');
     assert(batch.includes(localText.slice(localText.indexOf('【公告】'))));
   }
 }
 await $('#clear').click();
 await $('#search').fill('1222271118');
 assert((await $('#detail .proEvidence').innerText()).includes('170 ～ 180 亿元'));
 assert((await $('#detail .proEvidence a').getAttribute('href')).includes('1222271118.pdf#page='));
 await verify();
 await $('#search').fill('');
 await $('#directions [data-key="unknown"]').click();assert.equal(await $('#detail .chart').count(),0);
 const blocked=data.events.find(r=>r.mode==='analyst'&&!r.eligible);
 if(blocked){
   await $('#search').fill(blocked.id);
   assert((await $('#detail').innerText()).includes('暂不判断'));
 }
 await $('#search').fill('不存在的证券');assert((await $('#cases').innerText()).includes('没有匹配'));
 await $('#clear').click();await $('#search').fill('002594');
 assert((await $('#detail').innerText()).includes('比亚迪'));await verify();
 await $('#sameTicker').click();assert.equal(await $('#q').inputValue(),'002594');
 await $('#asof').fill('2024-01-30');await $('#kind').selectOption('forecast');
 assert((await $('#catalog').innerText()).includes('2024-01-30'));await verify();
 const visible=await $('#catalog tr td:first-child').allTextContents();assert(visible.every(date=>date<='2024-01-30'));
 await $('#catalog [data-open]').first().click();assert((await $('#detail').innerText()).includes('1219028933'));
 const sample=data.events.find(r=>r.mode==='analyst'&&r.context&&r.eligible);
 if(sample){
   await $('#clear').click();
   await $('#market').selectOption(sample.context.state);await $('#search').fill(sample.id);
   assert((await $('#detail').innerText()).includes(sample.context.signal));
   assert(sample.context.signal<sample.date);
   await $('#clear').click();
 }
 for(const mode of ['statistical','flash','guidance']){
   if(!data.events.some(r=>r.mode===mode))continue;
   await $('#modes [data-key="'+mode+'"]').click();await verify();assert((await $('#detail').innerText()).includes(mode==='guidance'?'原始指引':'模型当时'));
   if(mode==='flash')assert((await $('#detail').innerText()).includes('快报归母净利润'));
 }
 await $('[data-tab="history"]').click();
 if(data.originals?.linked){
  await $('#scope').selectOption('analyst');
  assert((await $('#results').innerText()).includes('与当年年报摘要'));
  assert((await $('.outliers').innerText()).includes('跑赢 8 家'));
  assert((await $('.outliers').innerText()).includes('-12.74'));
  await $('#spreadDetails summary').click();await verify();
  assert.equal(await $('.eventPlot button').count(),14);
  assert((await $('.eventPlot button').first().innerText()).includes('+11.43'));
  assert((await $('.eventPlot button').last().innerText()).includes('-18.62'));
  if(w!==320){
   await $('.outliers').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(folder,'surprise-sample-'+w+'.png')});
  }
  await $('.eventPlot button').last().click();
  assert((await $('#detail').innerText()).includes('新易盛'));
  await $('[data-tab="history"]').click();
  await $('#lengths [data-key="5"]').click();await verify();
  assert((await $('.outliers').innerText()).includes('跑赢 5 家'));
  await $('#lengths [data-key="20"]').click();
 }
 if(data.study.paired?.length)assert((await $('#results').innerText()).includes('逐一剔除'));
 await $('#scope').selectOption('verified');await verify();
 assert((await $('#results').innerText()).includes('AI 读数通过'));
 await $('#lengths [data-key="60"]').click();await $('#scope').selectOption('statistical');await $('#stat').selectOption('date_mean');
 await verify();assert((await $('#results').innerText()).includes('交易日等权'));
 assert(await $('#vintages tbody tr').count()>=2);
 if(w===1410)await p.screenshot({path:path.join(folder,'surprise-history.png')});
 await $('[data-tab="library"]').click();await $('#resetCatalog').click();
 await $('#q').fill(excerpt.id);await $('#catalog [data-proof]').first().click();
 assert((await $('#proofCard .reasons').innerText()).includes(excerpt.evidence[0].quote));
 await $('#resetCatalog').click();
 assert.equal(await $('#catalog tr').count(),14);await $('#cpager button').last().click();await $('#proof').selectOption('pdf');
 assert.equal(await $('#catalog a[href^="../data/"]').count(),14);await verify();
 const problem=data.catalog.find(r=>r[7]==='金额冲突'&&data.proofs[r[0]].known>r[1])||data.catalog.find(r=>r[7]==='金额冲突');
 if(problem){
   const card=data.proofs[problem[0]];
   await $('#proof').selectOption('金额冲突');await $('#q').fill(problem[0]);
   await $('#catalog [data-proof]').first().click();
   const proof=await $('#proofCard').innerText();
   assert(proof.includes(card.pdf)&&proof.includes(card.feed));await verify();
   if(w===1410)await p.screenshot({path:path.join(folder,'surprise-proof.png')});
   if(card.known>problem[1]){
     await $('#asof').fill(problem[1]);assert(!await $('#proofCard').isVisible());
     await $('#catalog [data-proof]').first().click();
     assert((await $('#proofCard').innerText()).includes('尚不可用'));
     assert(!(await $('#proofCard').innerText()).includes(card.feed));
   }
   await $('#closeProof').click();assert(!await $('#proofCard').isVisible());
 }
 await $('#resetCatalog').click();await verify();
 await $('#q').fill('1222365748');
 await $('#catalog [data-proof]').first().click();
 assert((await $('#proofCard .proEvidence').innerText()).includes('-2.4 ～ -1.6 亿元'));
 await $('#asof').fill('2025-01-18');
 await $('#catalog [data-proof]').first().click();
 assert.equal(await $('#proofCard .proEvidence').count(),0);
 await $('#resetCatalog').click();
 await $('#includeBody').check();await $('#q').fill('资产减值');
 await $('#catalog .excerpt mark').first().waitFor();
 assert.equal(await $('#catalog .excerpt mark').first().innerText(),'资产减值');
 assert((await $('#catalogSummary').innerText()).includes('已包含'));
 await verify();
 if(w===1410)await p.screenshot({path:path.join(folder,'surprise-search.png')});
 await $('[data-lib="links"]').click();
 assert((await $('#linksSummary').innerText()).includes('唯一匹配'));
 assert((await $('#differences').innerText()).includes('舍入范围内'));
 for(const stats of Object.values(data.linkage))assert.equal(stats.n,Object.values(stats.states).reduce((a,b)=>a+b,0));
 await verify();
 await $('[data-lib="annual"]').click();await verify();
 assert.equal(await $('#annualRows tr').count(),10);
 await $('#annualState').selectOption('金额不同');
 await $('#annualYear').selectOption('2024');
 await $('#aq').fill('600150');
 const ship=await $('#annualRows').innerText();
 assert(ship.includes('中国船舶')&&ship.includes('3,614,135,616.30')&&ship.includes('4,219,566,113.99'));
 await verify();
 if(w===1410)await p.screenshot({path:path.join(folder,'surprise-annual.png')});
 await $('#annualRows [data-annual]').first().click();
 assert((await $('#detail').innerText()).includes('中国船舶'));await verify();
 await $('#sameTicker').click();
 assert(await $('#q').isVisible());assert.equal(await $('#q').inputValue(),'600150');
 await $('[data-lib="annual"]').click();
 await $('#annualClear').click();assert.equal(await $('#annualRows tr').count(),10);
 await $('[data-lib="notices"]').click();await $('#resetCatalog').click();
 await $('#q').fill('<em>非文本</em>');assert.equal(await $('#catalog em').count(),0);
 await $('#resetCatalog').click();assert.equal(await $('#includeBody').isChecked(),false);
 await $('[data-tab="watch"]').click();await verify();
 if(data.forward?.length){
   assert((await $('#future').innerText()).includes('封存'));
   assert.equal(data.tracking.length,data.forward.reduce((s,z)=>s+z.n,0));
   const ref=data.tracking.find(r=>r.code==='002594')||data.tracking[0];
   await $('#wq').fill(ref.code);
   assert((await $('#wlist').innerText()).includes(ref.code));
   assert((await $('#wlist').innerText()).includes(ref.name));
   await $('#wclear').click();
   if(w===1410||w===390)await p.screenshot({path:path.join(folder,'surprise-watch-'+w+'.png')});
   await $('#wstatus').selectOption('above');await verify();
   const n=data.tracking.filter(r=>r.first_direction==='above').length;
   assert.equal(await $('#wlist .insight').count(),Math.min(9,n));
   await $('#wclear').click();await $('#wq').fill(ref.code);
   await $('#wlist button').first().click();assert.equal(await $('#q').inputValue(),ref.code);
 }
 await $('[data-tab="audit"]').click();assert((await $('#checks').innerText()).includes('Qwen3-VL-4B'));await verify();
 assert((await $('#review').innerText()).includes('ChatGPT'));
 assert.equal(await $('#review a[download]').count(),2);
 assert.equal(await $('#review a[download]').first().getAttribute('href'),'surprise_review.txt');
 if(w===1410)await p.screenshot({path:path.join(folder,'surprise-audit.png'),fullPage:true});
 assert.equal(await $('#scoreTable .onlineRow').count(),1);
 assert((await $('#scoreTable .onlineRow').innerText()).includes('24/24'));
 assert((await $('#webResult').innerText()).includes('ChatGPT Pro'));
 await $('#trialDifferences summary').click();await verify();
 assert.equal(await $('#trialDifferences tbody tr').count(),9);
 assert.equal(await $('#trialDifferences tbody td.issue').count(),9);
 const errorRow=$('#trialDifferences tbody tr').filter({hasText:'中国国航'});
 assert.equal(await errorRow.count(),1);
 assert((await errorRow.innerText()).includes('-2.40 ～ -1.60'));
 assert((await errorRow.locator('td.issue').last().innerText()).includes('1.60 ～ 2.40'));
 await $('#trialDifferences summary').click();
 await $('#webProof summary').click();await verify();
 assert.equal(await $('#webRows article').count(),24);
 assert.equal(await $('#webRows small.additional').count(),3);
 for(const link of await $('#webRows a').evaluateAll(nodes=>nodes.map(a=>a.getAttribute('href')))){
    assert.match(link,/^\.\.\/data\/(?:disclosures|surprise\/pdf)\/\d{10}\.pdf#page=[1-4]$/);
    assert(fs.existsSync(path.join(__dirname,'reports',link.split('#')[0])));
 }
 if(w===1410||w===390){
   await $('#webResult').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(folder,'surprise-online-'+w+'.png')});
 }
 await $('#webProof summary').click();
 await $('#examBox summary').click();
 assert((await $('#apiHelp').innerText()).includes('可能动用付费余额'));
 assert.equal(await $('#apiHelp a[rel="noopener noreferrer"]').count(),3);
 assert.equal(await $('#apiHelp a').first().getAttribute('href'),'https://chatgpt.com/settings/billing');
 const mark=async values=>{
   await $('#examReply').fill(JSON.stringify(values));
   await $('#examGrade').click();await verify();return $('#examResult').innerText();
 };
 const result=await mark(demonstration);
 assert(result.includes(data.quiz.demo.classified+'/30'));
 assert(result.includes(data.quiz.demo.correct+'/24'));
 await $('#examReplay').click();
 assert.equal(await $('#examReply').inputValue(),JSON.stringify(demonstration));
 assert((await $('#examResult').innerText()).includes('已保存的网页答卷'));
 assert((await $('#examResult').innerText()).includes('24/24'));
 assert((await mark(webTrial)).includes('30/30'));
 if(w===1410||w===390){
   await $('#examBox').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(folder,'surprise-exam-'+w+'.png')});
 }
 const changed=structuredClone(demonstration);
 const rows=Object.values(changed.answers).filter(x=>x.kind==='forecast'&&x.low!==x.high);
 [rows[0].low,rows[0].high]=[rows[0].high,rows[0].low];
 rows[1].low='-0.001';rows[2].code='000000';
 const second=await mark(changed);
 assert(second.includes('29/30')&&second.includes('21/24')&&second.includes('22/24'));
 assert(second.includes('顺序已校正')&&second.includes('正负号'));
 delete changed.answers[Object.keys(changed.answers)[1]];
 assert((await mark(changed)).includes('公告编号'));
 await $('#examClear').click();assert.equal(await $('#examReply').inputValue(),'');
 await $('#examBox summary').click();
 await $('#reviewBox summary').click();
 const answer=JSON.stringify({items:[excerpt]});
 const trial=async input=>{
   await $('#reply').fill(input);
   assert(!await $('#saveReview').isVisible());
   await $('#checkReview').click();
   await $('#checkReview:enabled').waitFor();
   return $('#reviewOutput').innerText();
 };
 assert((await trial(answer)).includes('2 条同页摘录'));
 assert(await $('#saveReview').isVisible());await verify();
 if(w===1410){
   const download=p.waitForEvent('download');
   await $('#saveReview').click();
   assert.equal(fs.readFileSync(await (await download).path(),'utf8'),answer);
 }
 if(w!==320){
   await $('#review').scrollIntoViewIfNeeded();
   await p.screenshot({path:path.join(folder,'surprise-import-'+w+'.png')});
 }
 for(const invalid of [answer.replace(excerpt.sha,'0'.repeat(64)),answer.replace(excerpt.evidence[0].quote,'<svg onload=alert(1)>会员收入虚假</svg>'),answer.replace('"page":2','"page":1'),'{}','not json']){
   const msg=await trial(invalid);
   assert(!msg.includes('条同页摘录')&&msg.length>0);
   assert(!await $('#saveReview').isVisible());
 }
 await $('#clearReply').click();assert.equal(await $('#reply').inputValue(),'');await verify();
 await $('[data-tab="library"]').click();await $('#resetCatalog').click();
 await $('#q').fill(excerpt.id);await $('#catalog [data-proof]').first().click();
 await $('#proofCard [data-read]').click();assert(await $('#reply').isVisible());await verify();
 await p.close();console.log(w,'px verified');
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

