/* Offline, real generated data. Block all network activity. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const target=path.join(__dirname,"reports","p0.html"), shots=path.join(__dirname,"artifacts/browser/p0");
fs.mkdirSync(shots,{recursive:true});
(async()=>{
  const executablePath=process.env.CHROME_BIN||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const browser=await chromium.launch({headless:true,...(fs.existsSync(executablePath)?{executablePath}:{}),
    args:["--disable-background-networking","--disable-default-apps","--no-first-run"]});
  const errors=[];
  try{
    const p=await browser.newPage({acceptDownloads:true,viewport:{width:1360,height:960}});
    p.setDefaultTimeout(4500);
    p.on('pageerror',x=>errors.push(x.message));
    p.on('console',x=>{if(x.type()==="error")errors.push(x.text())});
    await p.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
    const at=s=>p.locator(s);
    const tap=s=>at(s).click();
    const words=s=>at(s).innerText();
    const fill=(s,x)=>at(s).fill(x);
    const pick=(s,x)=>at(s).selectOption(x);
    const snap=n=>p.screenshot({path:path.join(shots,n+".png")});
    const check=async()=>{
      assert.deepEqual(errors,[]);
      assert.equal(await p.evaluate(()=>document.body.scrollWidth<=innerWidth),true);
      assert.doesNotMatch(await words("body"),/undefined|NaN|Infinity|\bnull\b/);
      assert.equal(await at('#plot polyline').count(),3);
      for(const field of ["#watchList td:first-child","#factors td:first-child"]){
        const box=at(field).first();
        if(await box.count() && !await box.evaluate(el=>el.classList.contains("empty"))){
          assert(await box.evaluate(el=>el.clientWidth/el.closest(".tablebox").clientWidth<0.58), field+" should not conceal values");
        }
      }
    };
    for(const width of [1360,844,390,320]){
      await p.setViewportSize({width,height:width>500?960:868});
      await p.goto(pathToFileURL(target).href);
      assert.deepEqual(errors,[]);
      await p.waitForSelector('#factors tr');
      await check();
      assert.equal(await at('#factors tr').count(),27);
      assert.equal(await at('#watchList tr').count(),5);
      assert.equal(await at('#files a').count(),18);
      assert.match(await words('#metrics'),/\+4\.58%/);
      assert.match(await words('#stress'),/−2\.49%/);
      assert.match(await words('#goal'),/1,053/);
      if(width===1360||width===390)await snap("overview-"+width);
      await tap('#modes [data-value="double"]');
      assert.match(await words('#metrics'),/−6\.38/);
      await tap('#epochs [data-value="recent"]');
      assert.match(await words('#metrics'),/\+3\.57/);
      await tap('#curves [data-value="dd"]');
      await at('#chart').focus();
      await p.keyboard.press('End');
      assert.match(await words('#tip'),/2026-12-11/);
      await p.keyboard.press('ArrowLeft');
      assert.match(await words('#tip'),/2026-12-10/);
      await p.keyboard.press('Escape');
      assert.equal(await at("#tip").isVisible(),false);
      await tap('#method summary');
      await tap('#modes [data-value="prefunded"]');
      assert.match(await words('#explain'),/压力检验/);
      await pick('#screen','profitable');
      assert.equal(await at('#factors tr').count(),11);
      await pick('#screen','stable');
      assert.match(await words('#factors'),/没有符合/);
      await tap('#reset');
      await fill('#find','w_flow');
      await tap('#factors button');
      assert.equal(await at('#factor').inputValue(),'w_flow');
      assert.equal(await at('#watchFactor').inputValue(),'w_flow');
      await tap('#reset');
      await pick('#family','minutes');
      assert.equal(await at('#factors tr').count(),5);
      await tap('#factorHead [data-key="v"]');
      assert.equal(await at('#factorHead [data-key="v"]').innerText(),'标准 22–24 ↓');
      await pick('#bucket','strict');
      assert.match(await words('#watchList'),/没有符合/);
      await pick('#bucket','all');
      await fill('#stock','600000');
      assert.match(await words('#watchList'),/浦发银行/);
      await fill('#stock','');
      await pick('#watchFactor','b_pair');
      assert.match(await words('#page'),/20 只/);
      assert.match(await words('#watchLabel'),/重合 9 只/);
      await tap('#next');
      assert.match(await words('#page'),/2 \/ 2/);
      await pick('#bucket','new');
      assert.match(await words('#page'),/11 只/);
      await p.evaluate(()=>document.querySelector("#watch").scrollIntoView());
      await check();
      if(width===1360||width===390)await snap("watch-"+width);
      if(width===1360){
        const ids=await at('#factor option').evaluateAll(nodes=>nodes.map(t=>t.value));
        assert.equal(ids.length,27);
        for(const id of ids){
          await pick('#factor',id);
          for(const epoch of ['validation','recent']){
            await tap('#epochs [data-value="'+epoch+'"]');
            for(const mode of ['standard','double','prefunded']){
              await tap('#modes [data-value="'+mode+'"]');
              const result=await p.evaluate(([key,e,m])=>{
                const obj=JSON.parse(document.querySelector('#evidence').textContent);
                const a=obj.accounts.find(r=>r.factor===key && r.sample===e && r.scenario===m);
                const shown=Number(document.querySelector('#metrics b').innerText.replace('−','-').replace('%',''));
                return Math.abs(shown-100*a.total);
              },[id,epoch,mode]);
              assert(result<=0.005000001);
              await check();
            }
          }
        }
        const links=await at('#files a').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href')));
        for(const name of links){
          const ev=p.waitForEvent('download');
          await tap('#files a[href="'+name+'"]');
          const file=await ev;
          assert.equal(file.suggestedFilename(),name);
          assert.deepEqual(fs.readFileSync(await file.path()),fs.readFileSync(path.join(__dirname,'reports',name)));
        }
      }
      console.log('Verified',width,'px');
    }
    assert.deepEqual(errors,[]);
    console.log('Offline. All 162 variant results, 18 downloads, four display sizes and interactive controls verified.');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
