/* Headless test of the generated local view only, with a disposable browser profile. */
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const root = path.resolve(__dirname, 'reports');
const dest = path.resolve(__dirname, 'artifacts/browser');
const file = path.join(root, 'quality.html');
const html = fs.readFileSync(file, 'utf8');
const data = JSON.parse(html.match(/<script type="application\/json" id="data">(.+?)<\/script>/)[1]);
assert.deepEqual(data, JSON.parse(fs.readFileSync(path.join(root,'quality.json'),'utf8')));
assert.equal(data.trading_allowed,false);
assert.equal(data.unique,546);
assert.equal(data.overlap.length,8);
assert.equal(data.overlap.filter(x=>x.analyst!==x.statistical).length,1);
assert.equal(data.dates.length,1441);
const inactive = data.groups.analyst.accounts['1'].C.summary;
assert.equal(inactive.active,false);
for(const field of ['cagr','total','drawdown','hits','within'])assert.equal(inactive[field],null);
for(const z of Object.values(data.groups)){
  for(const x of z.events){
    assert.match(x.file,/^data\/(?:disclosures|surprise\/pdf)\/\d{10}\.pdf$/);
    assert(fs.existsSync(path.join(__dirname,x.file)));
    for(const c of x.cited){
      assert.deepEqual(x.quotes[c.index-1],{quote:c.quote,page:c.page});
    }
  }
  for(const group of Object.values(z.accounts))for(const book of Object.values(group)){
    assert.equal(book.equity.length,1441);
    assert.equal(book.equity.at(-1),book.summary.end_fen);
    assert.equal(book.trials.length,48);
    assert.equal(book.summary.hits,book.summary.active?0:null);
    assert.equal(Object.keys(book.trades).length,book.summary.eligible);
  }
}
const local = process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const options={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']};
if(fs.existsSync(local))options.executablePath=local;
fs.mkdirSync(dest,{recursive:true});
(async()=>{
 const browser=await chromium.launch(options);
 const errors=[],requests=[];
 try{
  for(const width of [1366,390,768,320]){
   const mobile=width<=790;
   const size={width,height:mobile?860:960};
   const ctx=await browser.newContext({viewport:size,locale:'zh-CN',offline:true});
   const p=await ctx.newPage();
   p.setDefaultTimeout(5000);
   p.on('pageerror',e=>errors.push(String(e)));
   p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
   p.on('request',r=>{if(!r.url().startsWith('file:'))requests.push(r.url())});
   const click=s=>p.locator(s).first().click();
   const has=async(s,t)=>assert((await p.locator(s).first().innerText()).includes(t),s+' missing '+t);
   async function check(label,shot=false){
    const metrics=await p.evaluate(()=>({
      tooWide:document.documentElement.scrollWidth-innerWidth,
      broken:/NaN|undefined|null%|\[object Object\]/.test(document.body.innerText),
      uncropped:[...document.querySelectorAll('.barRow,.intro,.tabs,.searchgrid,.periodgrid,.summary,.feature-grid,.field,.listrow,.switch,.row')].filter(e=>e.clientWidth&&e.scrollWidth>e.clientWidth+2).map(e=>e.className+' '+e.scrollWidth+'/'+e.clientWidth)
    }));
    assert.deepEqual(errors,[]);
    assert.deepEqual(requests,[]);
    if(shot && (width===1366||width===390))await p.screenshot({path:path.join(dest,'quality-'+label+'-'+width+'.png')});
    assert(!metrics.broken,label);
    assert(metrics.tooWide<=1,JSON.stringify({width,label,...metrics}));
    if(metrics.uncropped.length)console.log('fit',width,label,metrics.uncropped);
   }
   await p.goto(pathToFileURL(file).href);
   await check('overview',true);
   await has('#barset','+0.42%');await has('#barset','-1.05%');
   await click('#compareDetails summary');
   await click('[data-horizon="60"]');
   await has('#barset','516 份');await has('#compareDetails','60 日');
   assert(await p.locator('#compareDetails').evaluate(d=>d.open));
   await click('[data-horizon="5"]');await has('#barset','-0.45%');
   await click('[data-horizon="20"]');await check('tables');
   await click('[data-risk]');await has('#riskPanel','26.15%');await has('#riskPanel','790,206.62');
   await has('#riskPanel','10:52');await check('risk',true);
   await click('[data-page="overview"]');
   await click('[data-go="accounts"]');
   await has('#cashline','-4,225.53');await has('#riskPanel','10.16%');
   await click('[data-page="accounts"]');
   await check('net',true);await has('#acctKpi','995,774.47');
   await p.locator('#datePicker').press('Home');await has('#tip','2020-12-31');
   await p.locator('#plot svg').click({position:{x:122,y:78}});
   assert(Number(await p.locator('#datePicker').inputValue())>0);
   await p.locator('#ref').selectOption('full');await has('#legend','满仓指数');
   await click('[data-mode="weight"]');assert(await p.locator('#ref').isHidden());
   await click('[data-mode="dd"]');await has('#chartTitle','回撤');
   await click('[data-cost="2"]');await click('#armControls [data-arm="A"]');
   await has('#acctKpi','25.31%');await check('dd');
   await click('[data-index="47"]');await has('#trialDetail','2026-11-30');
   await click('[data-scope="analyst"]');await click('#armControls [data-arm="C"]');
   await has('#page','无法评估');assert.equal(await p.locator('#plot').count(),0);
   await click('[data-page="overview"]');await has('#barset','+10.22%');
   await click('[data-page="cases"]');
   await p.locator('#filter').selectOption('disagree');await has('#count','1 份');await has('#detail','三花智控');
   await click('[data-other]');await has('#detail','题号 356');await has('#detail','非经常性');
   await click('#reset');await has('#count','540 份');
   await click('#next');await has('#pager','2 / ');await click('#prev');
   await p.locator('#search').fill('不存在的证券名称');await has('#list','暂无匹配');
   await click('#reset');await p.locator('#group').selectOption('B');await has('#count','127 份');
   await p.locator('#filter').selectOption('flag');await has('#count','22 份');
   await click('#reset');await p.locator('#search').fill('三花智控');await has('#detail','三花智控');
   await check('cases',true);
   const href=await p.locator('#detail a[href*=".pdf"]').first().getAttribute('href');
   assert(fs.existsSync(path.resolve(root,href.split('#')[0])));
   await click('#reset');await p.locator('#filter').selectOption('suspended');await has('#detail','窗口内停牌');
   await click('[data-page="method"]');await check('method');
   const links=await p.locator('a[download]').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href')));
   assert(links.length>=13);
   for(const href of links)assert(fs.statSync(path.resolve(root,href)).size>0,href);
   await click('[data-disagree]');await has('#count','1 份');
   await ctx.close();
   console.log('PASS',width);
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});

