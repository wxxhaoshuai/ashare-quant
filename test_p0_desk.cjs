/* Only self-contained file:// pages and synthetic round trips are allowed. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const {execFileSync}=require('node:child_process');
const shots=path.join(__dirname,"artifacts/browser/p0");
fs.mkdirSync(shots,{recursive:true});
const prep=`
from p0 import desk, reconcile
import io
from test_p0_fill_clock import timed, sm as smtime
from alpha import safeguard
from test_p0_desk import csv_data, FILL, SECOND, CANCEL, sm, sample_data, GROUPS
from unittest.mock import patch
import json
with patch.object(safeguard,"COUNTS",GROUPS):
    p=sample_data()
    fixtures=[("app",csv_data(FILL,SECOND,CANCEL)),("supermind",sm()),
              ("app",timed((FILL,"09:31:00"),(SECOND,"10:01:00"))),
              ("supermind",smtime(("09:40:00",100),("10:00:00",200)))]
    d=[desk.page(dict(desk.project(p,arm="price",source=k,stream=u),captured="2026-12-28T15:06:00+08:00")).decode() for k,u in fixtures]
    day_csv=io.StringIO(reconcile.TOTAL_HEADER+"\\n2026-12-28,price,true,sz.099999,buy,300\\n")
    d.append(desk.page(dict(desk.project(p,source="app",arm="price",stream=day_csv),captured=p["asof"])).decode())
    p.update(opening=dict(rounds=15,index_updates=12,liquidity_rounds=11,first="2026-12-28T09:30:03+08:00",longest_gap=310,paused=2,last="2026-12-28T09:45:00+08:00"))
    d.append(desk.page(dict(desk.project(p),captured=p["asof"])).decode())
    print(json.dumps(d))
`;
(async()=>{
  const mock=JSON.parse(execFileSync(".venv/bin/python",["-B","-s","-c",prep],{cwd:__dirname,encoding:"utf-8"}));
  const executablePath=process.env.CHROME_BIN||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  const browser=await chromium.launch({headless:true,...(fs.existsSync(executablePath)?{executablePath}:{}),
    args:["--disable-background-networking","--disable-default-apps","--no-first-run"]});
  const errors=[];
  try{
    const p=await browser.newPage({acceptDownloads:true});
    p.setDefaultTimeout(4000);
    p.on('pageerror',x=>errors.push(x.message));
    p.on('console',x=>{if(x.type()==="error")errors.push(x.text())});
    await p.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
    const at=s=>p.locator(s);
    const check=async()=>{
      assert.deepEqual(errors,[]);
      assert.equal(await p.evaluate(()=>document.body.scrollWidth<=innerWidth),true);
      assert.doesNotMatch(await at("body").innerText(),/undefined|NaN|Infinity|\bnull\b/);
    };
    for(const width of [1320,375,320]){
      await p.setViewportSize({width,height:924});
      await p.goto(pathToFileURL(path.join(__dirname,'reports','paper_compare.html')).href);
      await check();
      assert.equal(await at("#arms button").count(),3);
      assert.match(await at("#status").innerText(),/未接入/);
      if(width!==320)await p.screenshot({path:path.join(shots,"desk-"+width+".png")});
      for(const [k,n] of [["combined",20],["price",19],["defensive",20]]){
        await at('[data-arm="'+k+'"]').click();
        assert.equal(await at("#records tr").count(),n);
        const text=await at("#records td small").first().innerText();
        await at("#query").fill(text);
        assert.equal(await at("#records tr").count(),1);
        await check();
      }
      if(width===1320){
        for(const tag of ["app","app_timed","app_total","supermind"]){
          const f="paper_"+tag+"_template.csv";
          const event=p.waitForEvent('download');
          await at('[href="'+f+'"]').click();
          const download=await event;
          assert.equal(download.suggestedFilename(),f);
          assert.deepEqual(fs.readFileSync(await download.path()),fs.readFileSync(path.join(__dirname,'reports',f)));
        }
      }
      await at("#paperForm summary").click();
      assert.ok(await at("#add").isDisabled());
      await check();
      for(const [i,html] of mock.slice(0,4).entries()){
        await p.goto('about:blank');
        await p.setContent(html);
        await check();
        assert.equal(await at("#arms button").count(),1);
        assert.equal(await at("#paths").isVisible(),false);
        assert.match(await at("#records").innerText(),i>1?/同窗股数不同/:i===1?/10\.019969/:/汇总吻合/);
        if(i%2===1)assert.match(await at("#notice").innerText(),/费用不再加减/);
        if(i>1){
          assert.match(await at("#timing").innerText(),/10:00 起\s*200/);
          assert.match(await at("#timing").innerText(),/同窗\s*100/);
        }
        await at("#only").check();
        assert.equal(await at("#records").innerText().then(x=>x.includes("未找到")),i<2);
      }
      await p.goto("about:blank");await p.setContent(mock[4]);await check();
      assert.match(await at("#timing").innerText(),/股数简表/);
      assert.match(await at("#records").innerText(),/数量吻合/);
      assert.doesNotMatch(await at("#head").innerText(),/外部均价|外部金额|外部列示费用/);
      await p.goto("about:blank");await p.clock.setFixedTime(new Date("2026-12-28T09:45:30+08:00"));await p.setContent(mock.at(-1));
      await at("#paperForm summary").click();await check();
      assert.match(await at("#captureNote").innerText(), /15 轮/);
      assert.ok(await at("#add").isEnabled());
      assert.ok(await at("#download").isDisabled());
      const select=(k,v)=>at("#"+k).selectOption(v);
      const fill=(k,v)=>at("#"+k).fill(v);
      const add=()=>at("#add").click();
      async function record(id,kind="filled"){
        await fill("ticket",id);
        await select("symbol","sz.099999");
        await select("direction","buy");
        await select("kind",kind);
        if(kind==="filled"){
          await fill("unit",id==="B02"?"10.02":"10.01");
          await fill("fee",id==="B02"?"2":"1.05");
          await fill("size",id==="B02"?"200":"100");
        }
        await fill("clock","09:42:00");
      }
      await record("=4+3");await add();assert.match(await at("#feedback").innerText(),/脱敏/);
      await fill("ticket","A01");await fill("fee","");await add();
      assert.match(await at("#feedback").innerText(),/显性税费/);
      await fill("fee","1.05");await fill("clock","09:46:00");await add();
      assert.match(await at("#feedback").innerText(),/晚于/);
      await fill("clock","09:45:10");await add();assert.ok(await at("#timed").isDisabled());
      await record("A01");await add();assert.match(await at("#feedback").innerText(),/已有记录/);
      await at('[data-arm="combined"]').click();assert.ok(await at("#download").isDisabled());assert.equal(await at("#ticket").inputValue(),"");
      await at('[data-arm="price"]').click();assert.equal(await at("#ticket").inputValue(),"A01");
      await record("B02");await add();
      await record("C03","cancelled");assert.ok(await at("#unit").isDisabled());await add();
      assert.equal(await at("#drafts tr").count(),3);
      await check();
      await at("#paperForm").evaluate(e=>e.scrollIntoView());
      if(width!==320)await p.screenshot({path:path.join(shots,"paper-form-"+width+".png")});
      const [download]=await Promise.all([p.waitForEvent("download"),at("#download").click()]);
      assert.equal(download.suggestedFilename(),"普通模拟整理-2026-12-28-price.csv");
      const f=fs.readFileSync(await download.path());
      assert.deepEqual(Array.from(f.slice(0,3)),[239,187,191]);
      const body=f.toString("utf8");
      assert.equal(body.trim().split(/\r?\n/).length,4);
      assert.match(body,/B02,sz.099999,buy,filled,200,10.02,2,/);
      assert.match(body,/C03,sz.099999,buy,cancelled,0,0,0,/);
      const expected=execFileSync(".venv/bin/python",["-B","-s","-c",`
import sys,io
from p0.reconcile import compare
from test_p0_reconcile import sample_data
line=compare(sample_data(),"price",io.StringIO(sys.stdin.buffer.read().decode("utf-8-sig")))[0]
assert not line["issues"] and line["external"].timing.window==300 and line["external"].cancelled==1
print("ok")
`],{input:f,cwd:__dirname,encoding:'utf8'});
      assert.equal(expected.trim(),"ok");
      await at("#drafts button").first().click();assert.equal(await at("#drafts tr").count(),2);
      await check();
      await at('[data-arm="combined"]').click();
      await at("#simple").check();
      assert.equal(await at("#fee").isVisible(),false);
      assert.equal(await at("#clock").isVisible(),false);
      await select("symbol","sz.099999");await select("direction","buy");await fill("size","50");await add();
      await select("symbol","sz.099999");await select("direction","buy");await fill("size","100");await add();
      assert.match(await at("#feedback").innerText(),/已填写/);
      const [summary]=await Promise.all([p.waitForEvent("download"),at("#download").click()]);
      assert.equal(fs.readFileSync(await summary.path(),"utf8").trim(),"session,arm,simulation_only,code,side,total_qty\r\n2026-12-28,combined,true,sz.099999,buy,50");
      await check();
      console.log('Paper desk verified',width);
    }
    assert.deepEqual(errors,[]);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
