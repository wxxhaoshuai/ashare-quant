/* Local browser audit. No application or broker HTTP requests. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const sample = process.argv.includes("--preview");
const dir = sample ? path.join(__dirname,"tmp/alpha/interface_qa") : path.join(__dirname,"reports");
const shots = sample ? path.join(dir,"screens") : path.join(__dirname,"artifacts/browser/alpha");
fs.mkdirSync(shots,{recursive:true});
(async()=>{
  const executablePath=process.env.CHROME_BIN||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const browser=await chromium.launch({headless:true,...(fs.existsSync(executablePath)?{executablePath}:{}),
    args:["--disable-background-networking","--disable-default-apps","--no-first-run"]});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:1010},acceptDownloads:true});
    page.setDefaultTimeout(5000);
    const errors=[],urls=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("console",msg=>{if(msg.type()==="error")errors.push(msg.text());});
    await page.route(/^https?:\/\//,route=>{urls.push(route.request().url());return route.abort();});
    const $=s=>page.locator(s);
    const tap=s=>$(s).first().click();
    const tab=key=>tap('#tabs [data-value="'+key+'"]');
    const click=(act,key)=>tap('[data-act="'+act+'"][data-value="'+key+'"]');
    const check=async()=>{
      assert.deepEqual(errors,[]);
      assert.deepEqual(urls,[]);
      const ui=await page.evaluate(()=>({
        excess:document.documentElement.scrollWidth-window.innerWidth,
        invalid:document.body.innerText.match(/NaN|undefined|Infinity|null|\\uFFFD/g),
        blank:[...document.querySelectorAll("button")].filter(e=>!e.innerText&&!e.getAttribute("aria-label")).length
      }));
      assert.ok(ui.excess<2,JSON.stringify(ui));
      assert.equal(ui.invalid,null);
      assert.equal(ui.blank,0);
    };
    const capture=async name=>page.screenshot({path:path.join(shots,name+".png")});
    for(const w of [1440,1024,390,320]){
      await page.setViewportSize({width:w,height:w>600?1070:875});
      const url=pathToFileURL(path.join(dir,"alpha.html")).href;
      await page.goto(url+"?width="+w);
      assert.deepEqual(errors,[]);
      await $("#curve svg").waitFor();
      assert.equal(await $("#tabs button").count(),6);
      assert.equal(await $(".metric").count(),4);
      const indicators=await page.evaluate(()=>{const d=JSON.parse(document.querySelector("#source").textContent);return [d.r.id,d.search.trials.length,Object.keys(d.r.catalog).length,d.book.accounts.length,d.book.windows.length,d.paper?.stocks.length];});
      assert.deepEqual(indicators,[sample?"QA ONLY":"alpha-csi300-r1",672,49,36,234,300]);
      await check();
      if(w!==320)await capture("overview-"+w);
      if(!sample) {
        assert.equal(await $(".single-example").count(),1);
        assert.match(await $(".single-example").innerText(),/−3\.04/);
        await tap('.single-example [data-act="factor"][data-value="gp_02"]');
        await check();
        assert.match(await $("dialog").innerText(),/13 只与原价量相同/);
        assert.match(await $("dialog").innerText(),/分年比较/);
        assert.match(await $("dialog").innerText(),/23\.01%/);
        assert.equal(await $('dialog a[href="alpha_annual.csv"]').count(),1);
        if(w===1440) {
          for (const target of ["alpha_annual.csv","alpha_single_watch.csv"]) {
            const wait=page.waitForEvent("download");
            await tap('dialog a[href="'+target+'"]');
            const file=await wait;
            assert.equal(file.suggestedFilename(),target);
            assert.ok(fs.readFileSync(await file.path()).equals(fs.readFileSync(path.join(dir,target))));
          }
          await capture("candidate");
        }
        await page.keyboard.press("Escape");
      }
      await $("#curve").focus();
      await page.keyboard.press("ArrowLeft");
      assert.match(await $(".tip").innerText(),/2026-/);
      await page.keyboard.press("Escape");
      await click("chart","dd");await click("sample","validation");
      await $("#arm").selectOption("micro_mix");
      await $("#mode").selectOption("double");
      await check();
      assert.match(await $("#content").innerText(),/双倍成本/);
      await tab("factors");
      await $("#query").fill("gp_06");
      assert.equal(await $("#flist tbody tr").count(),1);
      await tap('#flist button[data-act="factor"]');
      assert.match(await $("dialog").innerText(),/原始指标/);
      if(!sample)assert.match(await $("dialog").innerText(),/延后卖出会改变排序吗/);
      await check();
      if(w===1440)await capture("factor-dialog");
      assert.match(await $("dialog").innerText(),/单独加入/);
      assert.match(await $("dialog").innerText(),/净盈亏差/);
      const balances=await page.evaluate(()=>{
        const d=JSON.parse(document.querySelector("#source").textContent);
        return d.r.increments.accounts.map(({difference:v})=>v.price_fen+v.dividend_fen-v.cost_fen-v.net_fen);
      });
      assert.equal(balances.length,252);
      assert.ok(balances.every(v=>v===0));
      assert.equal(await $("dialog details tbody tr").count(),4);
      await tap("dialog details summary");
      assert.match(await $("dialog details").innerText(),/26 周下界/);
      assert.match(await $("dialog details").innerText(),/41 个/);
      await check();
      if(w===1440||w===390)await capture("increment-"+w);
      await page.keyboard.press("Escape");
      await $("#query").fill("");
      await $("#family").selectOption("minute");
      assert.equal(await $("#flist tbody tr").count(),10);
      await tap('#flist button[data-act="factor"][data-value="m_flow"]');
      assert.match(await $("dialog").innerText(),/开高低收/);
      assert.match(await $("dialog").innerText(),/80% 的分母是当周价格精确吻合的子样本/);
      const strictRows = $('dialog table').filter({hasText:"原始可用周"});
      assert.match(await strictRows.innerText(),/控制后可用周/);
      if(!sample) {
        const weeks=await strictRows.locator("tbody tr").evaluateAll(
          rs=>rs.map(r=>[r.cells[3].innerText,r.cells[5].innerText]));
        assert.deepEqual(weeks,[["81","81"],["46","7"]]);
      }
      await check();
      await tap(".close");
      await click("h","5");
      await $("#family").selectOption("all");
      await $("#order").selectOption("increment");
      assert.equal(await $('#flist tbody tr:first-child td:nth-child(11)').innerText()==="—",false);
      if(w<650){
        await $("#flist .tablebox.wide.pin").waitFor();
        const first=await $("#flist td").first().boundingBox();
        await $("#flist .tablebox").evaluate(e=>e.scrollLeft=e.scrollWidth);
        const after=await $("#flist td").first().boundingBox();
        assert.ok(Math.abs(after.x-first.x)<=1);
      }
      await $("#order").selectOption("ic");
      await click("fpage","1");await check();
      if(w===1440)await capture("factors");
      await $("#query").fill("turn_20");
      await tap('#flist button[data-act="factor"]');
      assert.match(await $("dialog").innerText(),/未另开/);
      assert.equal(await $("dialog details").count(),0);
      await check();await tap(".close");
      await tab("mining");
      await check();
      await click("gp","gp_06");
      await $("#expression").fill("g06_112");
      assert.equal(await $("#glist tbody tr").count(),1);
      await tap('#glist button[data-act="trial"]');
      await check();await tap(".close");await $("#expression").fill("");
      await $("#ruling").selectOption("chosen");
      assert.equal(await $("#glist tbody tr").count(),6);
      if(w===1440)await capture("search");
      await tab("accounts");
      await $("#mode").selectOption("prefunded");
      await check();
      await click("pick","genetic_mix");
      assert.match(await $("#content").innerText(),/重叠/);
      assert.equal(await $('a[href="alpha_usage.csv"]').count(),1);
      if(w===1440)await capture("costs");
      await tab("observe");
      await check();
      if(!sample) {
        assert.equal(await $("#persistence tbody tr").count(),4);
        assert.match(await $("#persistence").innerText(),/11-30/);
        assert.match(await $("#persistence").innerText(),/17 \/ 21/);
        if(w===1440) {
          const wait=page.waitForEvent("download");
          await tap('a[href="alpha_persistence.csv"]');
          const file=await wait;
          assert.equal(file.suggestedFilename(),"alpha_persistence.csv");
          assert.ok(fs.readFileSync(await file.path()).equals(fs.readFileSync(path.join(dir,"alpha_persistence.csv"))));
        }
      }
      await $("#universe").selectOption("basket");
      assert.equal(await $("#watchlist tbody tr").count(),15);
      await $("#universe").selectOption("all");
      await $("#stock").fill(sample?"QA000001":"600000");
      assert.equal(await $("#watchlist tbody tr").count(),1);
      await tap('#watchlist [data-act="stockDetail"]');
      await tap("dialog .more summary");
      assert.equal(await $("dialog .more tbody tr").count(),49);
      await check();await page.keyboard.press("Escape");
      await $("#stock").fill("");
      await $("#universe").selectOption("joint");
      assert.equal(await $("#watchlist tbody tr").count(),sample?15:4);
      if(w===1440)await capture("watch");
      await tab("audit");await check();
      assert.match(await $("#content").innerText(),/复现只验证计算一致/);
      assert.match(await $("#content").innerText(),/分时记录较少/);
      assert.match(await $("#content").innerText(),/18 \/ 53/);
      if(!sample){
        assert.match(await $("#exits").innerText(),/18 条在原定卖出日开盘跌停/);
        assert.match(await $("#exits").innerText(),/11 条毛收益更低/);
        assert.match(await $("#exits").innerText(),/−11.30 个百分点/);
        await $("#exits").scrollIntoViewIfNeeded();
        if(w===1440||w===390)await capture("risk-"+w);
      }
      if(w===1440){
        const additions=sample?[]:["alpha_exits.csv","alpha_exit_effects.csv"];
        for (const target of ["alpha_factors.csv","alpha_increments.csv","alpha_minutes.csv","alpha_excluded.csv","alpha_credit.csv",...additions]) {
          const download=page.waitForEvent("download");
          await tap('a[href="'+target+'"]');
          const file=await download;
          assert.equal(file.suggestedFilename(),target);
          assert.ok(fs.readFileSync(await file.path()).equals(fs.readFileSync(path.join(dir,target))));
        }
      }
      await check();
      console.log("verified",w,"no network",urls.length);
    }
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
