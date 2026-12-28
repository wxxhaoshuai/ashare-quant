/* Read-only smoke test of the already running, local application. Never presses a control. */
const path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const {chromium}=require('playwright');
const origin='http://127.0.0.1:8769';
const out=path.join(__dirname,'artifacts','browser','forward');
fs.mkdirSync(out,{recursive:true});
async function run(){
 const options={headless:true,args:['--disable-background-networking','--disable-default-apps','--no-first-run']};
 const chrome=process.env.CHROME_BIN||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
 if(fs.existsSync(chrome))options.executablePath=chrome;
 const browser=await chromium.launch(options);
 try {
  const page=await browser.newPage({viewport:{width:1440,height:1024}});
  page.setDefaultTimeout(10000);
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  await page.route('**/*',route=>{
   const r=route.request();
   const u=new URL(r.url());
   if(r.method()==='GET'&&u.origin===origin&&['/','/api/status','/favicon.ico'].includes(u.pathname))return route.continue();
   errors.push('unexpected request blocked');return route.abort();
  });
  await page.goto(origin+'/');
  await page.locator('#ready').waitFor();
  const label=await page.locator('#conn').innerText();
  const clock=await page.locator('#clock').innerText();
  const title=await page.locator('#headline').innerText();
  assert.equal(await page.locator('#accounts .account').count(),3);
  assert.equal(await page.locator('#switch').isVisible(),true);
  assert.equal(await page.locator('#go').isVisible(),false);
  assert.equal(await page.locator('#notice').isVisible(),false);
  assert.match(label,/服务运行中|行情接收中|等待有效行情/);
  await page.screenshot({path:path.join(out,'service.png')});
  await page.locator('[data-tab=market]').click();
  const n=await page.locator('#data tbody tr').count();
  await page.locator('[data-tab=health]').click();
  assert.match(await page.locator('#data').innerText(),/301 \/ 301/);
  await page.waitForFunction(c=>document.getElementById('clock').innerText!==c,clock);
  const last=await page.locator('#clock').innerText();
  assert.deepEqual(errors,[]);
  console.log(label,title,'watch',n,'refresh',clock,'→',last,'read-only');
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1;});

