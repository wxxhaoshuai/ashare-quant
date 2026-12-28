/* Exercise the offline board against the independently sealed books and every cash difference. */
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const crypto=require("node:crypto");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
const at=(...p)=>path.join(__dirname,...p);
const root=at("artifacts","p0lab","r3");
const read=f=>JSON.parse(fs.readFileSync(path.join(root,f)));
const book=read("evaluation/books/summary.json"),proof=read("exports.json");
const grabs=at("artifacts","browser","p0");
fs.mkdirSync(grabs,{recursive:true});
const execPath=process.env.CHROME_BIN||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
(async()=>{
 const chrome=await chromium.launch({headless:true,...(fs.existsSync(execPath)?{executablePath:execPath}:{}),
       args:["--disable-background-networking","--disable-default-apps","--no-first-run"]});
 try{
  const p=await chrome.newPage({acceptDownloads:true,viewport:{width:1360,height:965}});
  const errors=[];
  const q=s=>p.locator(s);
  const tap=s=>q(s).click(), choose=(s,v)=>q(s).selectOption(v);
  p.on("pageerror",x=>errors.push(x.message));
  p.on("console",x=>{if(x.type()==="error")errors.push(x.text())});
  await p.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
  p.setDefaultTimeout(5000);
  const check=async()=>{
   assert.deepEqual(errors,[]);
   assert.doesNotMatch(await q("body").innerText(),/undefined|\bnull\b|NaN|Infinity/);
   assert.deepEqual(await p.evaluate(()=>[document.body,...document.querySelectorAll(".core,.side,.toolbar,.chartBox,.panel,.fields,.intro,.part,.gate,.legend,.due,.cap")].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>[e.className,e.scrollWidth,e.clientWidth])),[]);
   assert.equal(await q("#matrix tr").count(),14);
  };
  const capture=(key,width=1360)=>p.screenshot({path:path.join(grabs,"lab-"+key+"-"+width+".png")});
  await p.goto(pathToFileURL(at("reports","p0lab.html")).href);
  await check();await capture("main");
  const find=(id,e,m)=>book.accounts.find(v=>v.arm===id&&v.scenario===m&&v.sample===e);
  const keys=await q("#factor option").evaluateAll(els=>els.map(e=>e.value));
  assert.equal(keys.length,6);
  const press=(s,v)=>tap("#"+s+" button[data-key='"+v+"']");
  let n=0;
  for(const m of ["standard","double","prefunded"]){
   await choose("#mode",m);
   const rows=await q("#matrix tr").evaluateAll(rows=>rows.map(r=>[r.dataset.id,...[...r.querySelectorAll("[data-net]")].map(x=>Number(x.dataset.net))]));
   for(const [id,x,y] of rows)assert.deepEqual([x,y],["validation","recent"].map(e=>find(id,e,m).net_fen));
   for(const e of ["validation","recent"]){
    await press("epoch",e);
    for(const raw of keys){
     await choose("#factor",raw);
     for(const v of ["raw","slow"]){
      await press("variant",v);
      const id=(v==="raw"?"":"s_")+raw,a=find(id,e,m);
      assert.equal(await q("#matrix tr.active").getAttribute("data-id"),id);
      assert.equal(await q("#fallback").isVisible(),raw==="x_sector_hold");
      assert.equal(await q("#graph polyline").count(),v==="raw"?2:3);
      for(const ref of (v==="raw"?["price"]:["avg4","price",raw])){
       await choose("#reference",ref);
       const b=find(ref,e,m);
       const t=await q("[data-fen]").evaluateAll(els=>els.map(x=>Number(x.dataset.fen)));
       assert.deepEqual(t,[a.end_fen-b.end_fen,a.pnl.price_fen-b.pnl.price_fen,a.pnl.dividend_fen-b.pnl.dividend_fen,b.cost_fen-a.cost_fen]);
       n++;
      }
     }
    }
    await check();
   }
  }
  assert.equal(n,144);
  await q("#plot").focus();await p.keyboard.press("Home");
  assert.ok((await q("#values").innerText()).includes(book.nav.recent.dates[0]));
  await p.keyboard.press("ArrowRight");assert.ok((await q("#values").innerText()).includes(book.nav.recent.dates[1]));
  await p.keyboard.press("End");assert.ok((await q("#values").innerText()).includes(book.nav.recent.dates.at(-1)));
  await tap("#dataFiles summary");
  let count=0;
  for(const link of await q("#files a").all()){
    const [download]=await Promise.all([p.waitForEvent("download"),link.click()]);
    const name=download.suggestedFilename(),buf=fs.readFileSync(await download.path());
    assert.equal(crypto.createHash("sha256").update(buf).digest("hex"),proof.exports[name]);
    count++;
  }
  assert.equal(count,13);
  await choose("#mode","standard");
  await tap("button[data-arm='s_y_lead']");
  await tap("#gates details:first-of-type summary");
  for(const width of [1024,768,390,320]){
    await p.setViewportSize({width,height:915});
    await p.evaluate(()=>scrollTo(0,0));await p.waitForTimeout(130);
    await check();await capture("main",width);
    await q("#catalog").evaluate(e=>e.scrollIntoView());
    await capture("list",width);
    await tap("button[data-arm='x_sector_hold']");
    assert.ok(await q("#fallback").isVisible());
    await check();
    await tap("button[data-arm='s_y_lead']");
    assert.equal(await q("#reference").inputValue(),"avg4");
  }
  await check();
  console.log("R3 verified",n,"cash decompositions, 84 net results,",count,"downloads, interactive dates, 5 viewports");
 }finally{await chrome.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
