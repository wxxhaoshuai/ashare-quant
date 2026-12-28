// Local form for manually transcribed, de-identified simulation fills.
// The only output is a user-triggered UTF-8 CSV. Never save or transmit a draft.
(()=>{
  if(d.mode)return;
  const drafts=Object.fromEntries(d.groups.map(id=>[id,{rows:[],timed:true,simple:false,fields:{}}]));
  const permitted=d.before===false;
  const ids=["ticket","symbol","otherCode","direction","kind","size","unit","fee","clock"];
  const quantity=/^[0-9]{1,12}$/;
  const amount=/^[0-9]{1,12}(?:\.[0-9]{1,2})?$/;
  const record=/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
  function save(file,body){
    const url=URL.createObjectURL(new Blob(["\ufeff"+body],{type:"text/csv;charset=utf-8"}));
    const a=document.createElement("a");a.href=url;a.download=file;a.click();
    setTimeout(()=>URL.revokeObjectURL(url),8000);
  }
  for(const [key,header] of Object.entries(d.templates)){
    const f="paper_"+key+"_template.csv";
    const link=document.querySelector('a[download][href="'+f+'"]');
    if(link)link.addEventListener("click",evt=>{evt.preventDefault();save(f,header+"\n")});
  }
  const number=x=>x.toLocaleString("zh-CN");
  const today=d.captured.slice(0,10);
  const ready=permitted&&today>=d.session;
  const msg=t=>{$("feedback").textContent=t};
  const note=()=>drafts[arm];
  let shown=null;
  function clear(){
    for(const id of ids)$(id).value=id==="kind"?"filled":"";
    note().fields={};
    controls();
  }
  function controls(){
    const simple=note().simple;
    const cancel=!simple&&$("kind").value==="cancelled",timed=note().timed&&!simple;
    for(const k of ["ticket","kind","unit","fee"])$(k).closest("label").hidden=simple;
    $("sizeLabel").textContent=simple?"该方向合计股数":"本笔股数";
    $("timedRow").hidden=simple;
    $("otherLabel").hidden=$("symbol").value!=="other";
    $("timeLabel").hidden=!timed;
    for(const key of ["unit","size","fee"]){
      $(key).disabled=cancel;
      if(cancel)$(key).value="0";
    }
  }
  function display(){
    const data=note();
    $("simple").checked=data.simple;
    $("simple").disabled=Boolean(data.rows.length);
    $("timed").checked=data.timed;
    $("timed").disabled=Boolean(data.rows.length);
    $("download").disabled=!ready||!data.rows.length;
    $("draftName").textContent=d.books[arm].name+" · "+d.session;
    $("inputGroup").disabled=!ready;
    $("draftNote").textContent=ready?
      "只填写已发生的模拟成交或撤单。草稿按当前方案分开，刷新或关闭会丢失。请在离开前下载。":
      "目前为盘前快照。首日开盘后请双击「查看模拟盘对照.command」重新读取本地账本，再填已发生的模拟记录。";
    $("amounts").textContent="本组已记 "+data.rows.length+" 条，成交 "+number(data.rows.reduce((t,r)=>t+Number(r[6]),0))+" 股";
    $("draftScroll").hidden=!data.rows.length;
    $("drafts").replaceChildren();
    const frag=document.createDocumentFragment();
    data.rows.forEach((row,i)=>{
      const tr=document.createElement("tr");
      const remove=document.createElement("button");
      remove.textContent="移除";
      remove.type="button";
      remove.setAttribute("aria-label","移除记录 "+row[2]);
      remove.onclick=()=>{data.rows.splice(i,1);msg("已从草稿移除该记录。");display()};
      for(const value of [row[2],row[3],row[4]==="buy"?"买入":"卖出",data.simple?"合计":row[5]==="filled"?"成交":"撤单",row[6],row[7],row[8],data.timed&&!data.simple?row[9].slice(11):"—"]){
        const cell=document.createElement("td");cell.textContent=value;tr.append(cell);
      }
      const action=document.createElement("td");action.append(remove);tr.append(action);frag.append(tr);
    });
    $("drafts").append(frag);
    controls();
  }
  function switchGroup(){
    if(shown===arm)return;
    if(shown!==null)drafts[shown].fields=Object.fromEntries(ids.map(k=>[k,$(k).value]));
    shown=arm;
    const select=$("symbol");
    select.replaceChildren(new Option("选择成交证券",""));
    for(const row of d.books[arm].rows)select.add(new Option(row.name+"  "+row.code,row.code));
    select.add(new Option("手填计划外代码","other"));
    ids.forEach(k=>$(k).value=note().fields[k]??(k==="kind"?"filled":""));
    msg("");
    display();
  }
  $("arms").addEventListener("click",switchGroup);
  $("simple").onchange=()=>{
    if(note().rows.length)return display();
    note().simple=$("simple").checked;
    $("kind").value="filled";
    $("size").value="";
    msg(note().simple?"请填外部已确认的合计股数。缺失记录请留空，不要猜填零。":"详细表每行只填本笔新增成交。");
    display();
  };
  $("timed").onchange=()=>{if(!note().rows.length)note().timed=$("timed").checked;display()};
  $("kind").onchange=()=>{if($("kind").value==="filled")for(const k of ["unit","size","fee"])$(k).value="";controls()};
  $("symbol").onchange=controls;
  $("add").onclick=()=>{
    if(!ready)return;
    const value=k=>$(k).value.trim();
    const bad=(k,t)=>{msg(t);$(k).focus()};
    const data=note(),id=value("ticket"),custom=value("symbol")==="other";
    const code=custom?value("otherCode"):value("symbol"),dir=value("direction"),status=value("kind");
    if(!data.simple&&!record.test(id))return bad("ticket","请给本笔一个唯一脱敏序号，例如 A1。");
    if(!data.simple&&data.rows.some(r=>r[2]===id))return bad("ticket","这个序号已有记录，请核对是否重复。");
    if(!/^(sh\.6|sz\.[03])[0-9]{5}$/.test(code))return bad(custom?"otherCode":"symbol","请选择证券或按 sh. 加六位、sz. 加六位输入代码。");
    if(!["buy","sell"].includes(dir))return bad("direction","请根据实际记录选方向。");
    if(data.simple){
      if(data.rows.some(r=>r[3]===code&&r[4]===dir))return bad("symbol","该股票和方向已填写。如需更正，请先移除旧行。");
      const n=value("size");
      if(!quantity.test(n))return bad("size","请填已确认的非负合计股数，缺失记录请跳过。");
      data.rows.push([d.session,arm,"—",code,dir,"total",n,"—","—"]);
      clear();display();msg("已加入合计股数，未估算费用或价格。");$("symbol").focus();
      return;
    }
    if(!["filled","cancelled"].includes(status))return bad("kind","请选择成交或撤单。");
    const fill=status==="filled";
    const n=fill?value("size"):"0",price=fill?value("unit"):"0",fee=fill?value("fee"):"0";
    if(!quantity.test(n)||(fill&&Number(n)===0))return bad("size","成交股数为正整数，请勿填累计成交股数。");
    if(!amount.test(price)||(fill&&Number(price)===0))return bad("unit","请填不含费用的实际单价，最多两位小数。");
    if(!amount.test(fee))return bad("fee","请填本笔显性税费，最多两位小数。费用不明时请保留原件，不要猜填。");
    const row=[d.session,arm,id,code,dir,status,n,price,fee];
    if(data.timed){
      const raw=value("clock");
      if(!/^([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9]$/.test(raw))return bad("clock","请按时分秒填写北京时间，例 09:31:05。");
      const nowCN=new Date(Date.now()+8*3600000).toISOString().slice(0,19);
      if(d.session+"T"+raw>nowCN)return bad("clock","记录时间晚于当前北京时间。请核对后再填。");
      row.push(d.session+" "+raw);
    }
    data.rows.push(row);
    clear();display();msg("已加入本组草稿，尚未写入文件。");$("ticket").focus();
  };
  $("download").onclick=()=>{
    if(!ready||!note().rows.length)return;
    const rows=note().simple?
      [d.templates.app_total,...note().rows.map(r=>[d.session,arm,"true",r[3],r[4],r[6]].join(","))]:
      [note().timed?d.templates.app_timed:d.templates.app,...note().rows.map(r=>r.join(","))];
    save("普通模拟整理-"+d.session+"-"+arm+".csv",rows.join("\r\n")+"\r\n");
    msg("已请求下载当前组。请用「核对外部模拟成交.command」读取 CSV，本页没有提交委托。");
  };
  switchGroup();
})();
