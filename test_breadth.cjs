const {chromium}=require("playwright");
const path=require("node:path"),assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME_BIN||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",args:["--disable-background-networking","--no-first-run"]});
 try{
  const p=await b.newPage({offline:true});
  const errors=[];
  p.on("pageerror",e=>errors.push(e.message));
  await p.goto(pathToFileURL(path.resolve(__dirname,"reports/index.html")).href);
  await p.locator("#breadthLink").click({timeout:4000});
  await p.waitForURL("**/breadth.html",{timeout:4000});
  assert.equal(await p.locator("#day option").count(),1938);
  for(const width of [1280,390]){
   await p.setViewportSize({width,height:880});
   assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   await p.locator("#find").click();
   assert.match(await p.innerText("#historyText"),/跌家多于涨家/);
   await p.selectOption("#day","0");
   assert(await p.isDisabled("#prev"));
   await p.locator("#next").click();
   assert.equal(await p.inputValue("#slider"),"1");
   await p.selectOption("#day","1937");
   await p.selectOption("#fee","double");
   assert.match(await p.innerText("#result"),/-17.63%/);
   await p.selectOption("#fee","standard");
   assert.match(await p.innerText("#result"),/-13.69%/);
  }
  assert.deepEqual(errors,[]);
  console.log("Desktop + mobile passed");
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
