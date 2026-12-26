"use strict";
const $ = id => document.getElementById(id);
const node = (name, cls, text) => {
  const el=document.createElement(name);
  if (cls) el.className=cls;
  if (text!==undefined) el.textContent=text;
  return el;
};
const set = (id, text) => { $(id).textContent=text; };
const sum = (items,field) => items.reduce((n,r)=>n+(r[field]||0),0);
const fmt = x => x==null?"—":x.toLocaleString("en-US");
const seconds = n => n==null?"—":n>=3600?Math.floor(n/3600)+" 时 "+Math.floor(n%3600/60)+" 分":n>=60?Math.floor(n/60)+" 分 "+Math.floor(n%60)+" 秒":Math.max(0,Math.round(n*10)/10)+" 秒";
const ms = t => t==null?"—":seconds(t/1000);
const tz = new Intl.DateTimeFormat("zh-CN",{timeZone:"Asia/Shanghai",hour:"2-digit",minute:"2-digit",second:"2-digit",hourCycle:"h23"});
const clock = t => t==null?"—":tz.format(new Date(t*1000));
const date = t => new Intl.DateTimeFormat("zh-CN",{timeZone:"Asia/Shanghai",month:"short",day:"numeric"}).format(new Date(t*1000));
const row = (id,label,value) => {const item=node("div","row");item.append(node("span","",label),node("strong","",value));$(id).append(item);};
const hex = data => Array.from(new Uint8Array(data),x=>x.toString(16).padStart(2,"0")).join("");
const request = req => new Promise((resolve,reject)=>{req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);});
let fingerprint="",keyPromise=null,current=null,timer,mode="all",shown=6,epoch=0,busy=false,locked=false,lastFetch=0;
const expanded=new Map();
async function profile() {
  if (!window.isSecureContext || !crypto.subtle) throw new Error("secure");
  const ticket=indexedDB.open("pisces-device-v1",1);
  ticket.onupgradeneeded=()=>ticket.result.createObjectStore("device");
  const db=await request(ticket);
  try {
    const store=kind=>db.transaction("device",kind).objectStore("device");
    let pair=await request(store("readonly").get("key"));
    if(!pair){
      pair=await crypto.subtle.generateKey({name:"ECDSA",namedCurve:"P-256"},false,["sign","verify"]);
      await request(store("readwrite").add(pair,"key"));
    }
    const point=await crypto.subtle.exportKey("raw",pair.publicKey);
    fingerprint=hex(await crypto.subtle.digest("SHA-256",point)).slice(0,32);
    return {key:hex(point),sign:pair.privateKey};
  } finally { db.close(); }
}
async function readPulse(signal,entry=null){
  const first=await fetch("/api/challenge",{signal,cache:"no-store",credentials:"omit"});
  if(!first.ok)throw Error(first.status===403?"route":"connection");
  const challenge=await first.json();
  if(entry&&challenge.route==="tailnet")throw Error("route");
  if(challenge.route==="tailnet")return fetch("/api/pulse",{signal,credentials:"omit",cache:"no-store"});
  if(challenge.route!=="device"||!/^[0-9a-f]{64}$/.test(challenge.nonce))throw Error("connection");
  let keys;
  try{keys=await (keyPromise??=profile());}catch(e){keyPromise=null;throw Error("key");}
  const msg=new TextEncoder().encode("pisces-pulse/v1\n"+location.hostname+"\n"+challenge.nonce+(entry?"\nprovider-entry/"+entry:""));
  const sig=await crypto.subtle.sign({name:"ECDSA",hash:"SHA-256"},keys.sign,msg);
  const response=await fetch(entry?"/api/entry":"/api/pulse",{signal,method:"POST",cache:"no-store",credentials:"omit",
    headers:{"Content-Type":"application/json"},body:JSON.stringify({key:keys.key,nonce:challenge.nonce,proof:hex(sig),...(entry?{entry}:{})})});
  if(response.status===401)throw Error("pair");
  return response;
}
let watching=null,selected=null,follow=true,pulseAbort=null;
function clearEntry(clear=true){
  const prev=watching;watching=null;prev?.abort();
  if(clear){
    selected=null;
    $("vendor").hidden=true;$("vendorBody").replaceChildren();
    set("vendorTitle","");set("vendorState","");
  }
}
function vendorStop(){
  follow=false;
  clearEntry();
}
async function vendorOpen(x,auto=false){
  if(!current||locked||document.hidden||!x.entry||!/^[0-9a-f]{64}$/.test(x.entry))return;
  if(!auto)follow=false;
  clearEntry();
  const abort=new AbortController();watching=abort;
  selected=x.entry;
  const valid=()=>watching===abort&&current&&!locked&&!document.hidden;
  $("vendor").hidden=false;
  set("vendorTitle","DeepSeek · "+clock(x.at)+" · 第 "+x.n+" 次调用");
  set("vendorState","设备核验中");
  if(!auto)$("vendor").scrollIntoView({block:"nearest"});
  const allowed={waiting:"等候可显示的片段",partial:"生成中",complete:"已完成",
    interrupted:"已中断",empty:"无返回文本",withheld:"未保留原文"};
  const masks={size:"超过展示长度",identifier:"旧版隐藏了标识",credential:"旧版关键词过滤",
    control:"旧版字符过滤",link:"旧版隐藏了链接",legacy:"旧记录未注明原因"};
  const notBefore=Date.now();
  try{
    while(valid()){
      const response=await readPulse(abort.signal,x.entry);
      if(!response.ok||!response.body||!response.headers.get("Content-Type")?.startsWith("application/x-ndjson"))throw Error("connection");
      const stream=response.body.getReader(),decoder=new TextDecoder();
      let buffer="",received=false;
      while(valid()){
        const part=await stream.read();
        if(part.done||!valid())break;
        buffer+=decoder.decode(part.value,{stream:true});
        const lines=buffer.split("\n");buffer=lines.pop();
        if(buffer.length>1048576)throw Error("limit");
        for(const raw of lines){
          if(!raw)continue;
          const data=JSON.parse(raw);
          if(!Object.hasOwn(allowed,data.state)||typeof data.text!=="string"||data.text.length>262144||
            (data.n!=null&&data.n!==x.n))throw Error("format");
          if(!valid())return;
          received=true;
          const why=Object.hasOwn(masks,data.mask)?masks[data.mask]:"";
          const status=data.state==="withheld"&&!data.final?"等待完整返回后核验":allowed[data.state];
          set("vendorState",why&&data.final?status+" · "+why:status);
          const box=$("vendorBody"),bottom=box.scrollHeight-box.scrollTop-box.clientHeight<35;
          box.textContent=data.text;
          if(bottom)box.scrollTop=box.scrollHeight;
          if(data.final)return;
          if(data.state==="waiting"&&Date.now()-notBefore>20000&&
             current.calls?.find(it=>it.entry===x.entry)?.state!=="pending"){
            set("vendorState","未找到可核对的文本");abort.abort();return;
          }
        }
      }
      if(!received||buffer)throw Error("connection");
    }
  }catch(e){
    if(valid()){
      $("vendorBody").replaceChildren();
      if(e.message==="pair"||e.message==="route")handleError(e);
      else set("vendorState","显示中断，点该次调用重新读取");
    }
  }
}
$("vendorClose").onclick=vendorStop;
$("vendorFollow").onclick=()=>{
  follow=true;
  const item=current?.calls?.slice().reverse().find(c=>c.entry);
  if(item)vendorOpen(item,true);
};
function mask(title,text,button,pair=false){
  paintAutonomy(null);
  clearEntry();follow=true;
  $("board").hidden=$("hide").hidden=true;
  current=null;
  $("calls").replaceChildren();$("calls").hidden=true;
  $("previous").hidden=true;$("previous").open=false;$("lastNotes").replaceChildren();
  clearLive();
  expanded.clear();
  for(const id of ["feed","budget","dm","totals","stats","chart","phase","sub","run","flag","clock","banner","dmhint","dmstate","grant","timebase"])$(id).replaceChildren();
  $("lock").hidden=false;
  $("pair").hidden=!pair;
  set("gateTitle",title);set("gateText",text);set("access",button);
  if(pair)set("finger",fingerprint.match(/.{4}/g).join(" "));
  set("gateHint",pair?"私钥仅留在当前浏览器。请勿用无痕窗口或清除网站数据。":"仅本人访问 · 只读");
}
function shield(manual=false){
  epoch++;locked=locked||manual;clearTimeout(timer);pulseAbort?.abort();set("sync","已隐藏");
  mask("记录已隐藏",locked?"使用当前设备重新验证即可查看。":"返回前台时会自动核验本机。","验证设备");
}
function lock(){
  try{sessionStorage.setItem("pisces-manual-lock","1");}catch{}
  shield(true);
}
function resume(){
  if(!document.hidden&&!locked)refresh();
}
function handleError(err){
  if(err.message==="pair"){
    set("sync","待绑定");
    mask("绑定这台设备","请把下面的公钥指纹发回本次对话核对。只需首次绑定，确认后点下方按钮。","已绑定，进入观测站",true);
  }else if(err.message==="route"||err.message==="key"){
    set("sync","需要验证");
    mask("设备验证不可用",err.message==="route"?"请从已获准的设备直接打开观测地址。":"请在系统浏览器打开 HTTPS 地址，允许此网站使用本地存储。","重新验证");
  }else if(current && Date.now()-lastFetch<30000){
    set("sync","连接中断");$("banner").hidden=false;
    set("banner","暂时无法更新。下面是上次成功读取的快照，时间 "+clock(current.now)+"。");$("hero").classList.remove("active");
  }else{
    set("sync","连接中断");mask("暂时无法同步","没有读到新数据。连接恢复后可重新验证，不会触发鱼的运行。","重试");
  }
}
const stopLabel={requests:"共享请求已用完",time_margin:"余下时间不足以安全启动下一轮",deadline:"已到截止时间",capacity:"检查点容量已满",rounds:"已达轮数上限",operator_stop:"操作者已停止",operator_pause:"操作者已暂停",incomplete:"最后一轮未完成",interrupted:"执行中断",failed:"控制端报告失败",offline:"离线试验结束"};
const resultLabel={voluntary_final:"自主暂停",final_at_limit:"达到调用上限时暂停",provider_worker_timeout:"请求超时",provider_output_limit:"输出超限",provider_network:"传输中断",call_limit_without_final:"额度用尽",no_final:"未留交接",final_with_error:"有错误",native_error:"原生错误",delivered:"已投递","no-reply":"未回复",failed:"投递失败",skipped:"跳过",unconfirmed:"未确认",simulated:"离线"};
const noteLabel={thought:"思考笔记",observation:"她记录的观察",action:"行动意向",final:"暂停时留下的话",book:"分页回显",web:"网页回显"};
Object.assign(resultLabel,{provider_idle_timeout:"持续无进展",provider_window_deadline:"到达时段安全截止线",window_margin:"预留保存时间",operator_pause:"操作者暂停",operator_stop:"操作者停止","reply-failed":"回复未生成"});
const pollLabel={...resultLabel,"no-new-message":"暂无新消息",slack_busy:"通道占用",slack_disabled:"通道停用",slack_unconfirmed:"请求未确认",slack_ratelimited:"服务限流",cooldown:"投递冷却",history_gap:"历史有缺口"};
const phases={ready:"等待下一轮",rest:"正在休息",saving:"正在保存",wake:"正在自主思考",dialog:"正在处理私信",review:"需要检查",stopped:"时段已结束",listening:"正在等候私信",ending:"正在结束时段"};
Object.assign(resultLabel,{proposal_rejected:"提案未通过检查",local_final:"暂时告一段落",budget:"已到调用限额",flash_limit:"DeepSeek 次数用完",money_limit:"人民币余额不足以预留下次调用",output_limit:"输出因长度限制中止，本轮暂停",drain:"停止接收新工作",yield:"暂时让出",stale:"旧提案已失效",revoked:"权限已收回",rejected:"本段中断",not_submitted:"发送前已撤销",unknown:"待核对",completed:"收到模型回执",pending:"等待回执"});
Object.assign(stopLabel,{feedback_interrupted:"工具返回时短期会话中断，记录已核对",recovered:"上次中断的记录已核对并封存",segment_failed:"上次活动中断",drain:"已停止接收新工作",budget:"本时段调用已用完",expired:"已到时限",stop:"操作者已停止",pause:"操作者已暂停",quiet:"本时段没有更多活动"});
const postLabel={reply:"直接回复",answer:"后续补答",share:"主动分享"};
function hero(s,now){
  if(s.v2)return ownerHero(s,now);
  const busy=s.work,latest=s.rows.at(-1);
  $("hero").classList.toggle("active",s.active);
  set("flag",(s.real?"H01":"离线")+" · "+(s.active?"运行中":"已停止"));
  set("clock",date(s.now)+" "+clock(now));
  set("phase",s.stop==="operator_pause"?"已暂停":phases[s.status]||"状态待核对");
  let line;
  if(s.status==="review"){
    line=s.interrupted==="missing_receipt"?"缺少保存回执。此前已封存的经历仍在，未封存的请求仍计入额度。":"运行回执不完整，等待操作者核对。";
  }else if(!s.active){
    line=(s.ended?clock(s.ended)+" · ":"")+(stopLabel[s.stop]||"未检测到活跃进程");
    if(s.stop==="incomplete"&&latest)line+="，"+(resultLabel[latest.result]||"原因待核对")+"。已保存此前的记录。";
    else line+="。";
  }else if(busy){
    line=(busy.kind==="dialog"?"本次私聊":"第 "+(s.completed+1)+" 轮")+"从 "+clock(busy.start)+" 开始"+(busy.times.length?"，本次已预留 "+busy.times.length+" 次调用。":"，正在准备上下文。");
  }else if(s.status==="rest"){
    line=s.due?"上轮已保存。最早 "+clock(s.due)+" 可开始下一轮。":"上轮已保存，剩余时间或额度不足以继续自主思考。";
  }else if(s.status==="listening")line="剩余时间不足以开启新的自主轮，仍可处理私信。";
  else line="等待下一条运行回执。";
  set("sub",line);
  const run=$("run");run.replaceChildren();
  function item(label,v){const a=node("span","",label);a.append(node("b","",v));run.append(a);}
  if(busy){
    item("已进行",seconds(now-busy.start));
    if(busy.times.length)item("上次预留",clock(busy.times.at(-1)));
  }else if(!s.active){
    item("本次时段",seconds((s.ended||s.now)-s.start)); item("已保存",s.rows.length+" 段");
  }else if(s.due)item("距下轮至少",seconds(Math.max(0,s.due-now)));
  if(s.active)item("剩余",seconds(s.until-now));
}
function clearLive(){
  $("live").hidden=true;
  $("live").open=false;
  for(const id of ["liveTitle","liveLead","livePoll","liveLines"])$(id).replaceChildren();
}
function liveClock(s,now){
  if(!s.active||!s.work)return;
  if(s.v2&&s.progress){
    set("liveLead","上次收到模型进展信号在 "+clock(s.progress)+"，距今 "+seconds(Math.max(0,now-s.progress))+"。");
    return;
  }
  const t=s.work.times;
  set("liveLead",t.length?"最近一次预留在 "+clock(t.at(-1))+"，距今 "+seconds(Math.max(0,now-t.at(-1)))+"。":"还没有新的请求预留。");
}
function timeline(s,old){
  if(!s.active||!s.work){clearLive();return;}
  const w=s.work,first=!old?.work||old.start!==s.start||old.work.start!==w.start||old.work.kind!==w.kind;
  const times=w.times;
  $("live").hidden=false;
  if(first)$("live").open=!s.rows.length;
  set("liveTitle",w.kind==="dialog"?"本次私聊":"第 "+(s.completed+1)+" 轮");
  liveClock(s,s.now);
  const last=s.last_poll,now=last!=null&&last>=w.start;
  $("livePoll").hidden=!s.linked;
  set("livePoll",!last?"Slack 暂无查收回执。":(now?"本段最近一次查收":"本段开始前最后查收")+" · "+clock(last)+" · "+(pollLabel[s.poll_result]||"结果待核对"));
  if(s.v2&&s.linked)set("livePoll",s.messages.fault?"查收中断，等待恢复。":last?"最近成功检查 Slack · "+clock(last):"等待 Slack 首次查收。");
  if(first||JSON.stringify(old.work.times)!==JSON.stringify(times)){
    const lines=$("liveLines");
    lines.replaceChildren();
    function add(label,t,detail){
      const tick=node("div","tick");
      tick.append(node("span","",label),node("time","",clock(t)),node("span","",detail));
      lines.append(tick);
    }
    for(let i=times.length-1;i>=0;i--){
      const diff=times[i]-(i>0?times[i-1]:w.start);
      add("预留 "+(i+1),times[i],diff>=0?(i?"间隔 ":"准备 ")+seconds(diff):"—");
    }
    add("开始",w.start,w.kind==="dialog"?"私聊":"自主思考");
  }
}
function splitTokens(samples){
  let think=0,other=0,unsplit=0,known=0,missing=0,total=0;
  for(const x of samples){
    if(x.state==="not_submitted")continue;
    if(!Number.isSafeInteger(x.out_tok)||x.out_tok<0){missing++;continue;}
    total+=x.out_tok;
    const t=x.think_tok;
    if(Number.isSafeInteger(t)&&t>=0&&t<=x.out_tok){
      known++;think+=t;other+=x.out_tok-t;
    }else unsplit+=x.out_tok;
  }
  return {think:known?think:null,other:known?other:null,unsplit,missing,total};
}
function partsOf(r){
  return splitTokens(r.samples?.length?r.samples:[r.native,r.auxiliary].filter(g=>g?.calls));
}
function tokenLine(x){
  const t=splitTokens([x]);
  if(x.state==="not_submitted")return "仅占用一次本地预留，未发给模型，未计模型费用";
  if(x.out_tok==null)return x.state==="pending"?"等待用量回执":"未取得用量";
  const ratio=x.cached!=null&&x.in_tok>0?" ("+(100*x.cached/x.in_tok).toFixed(1)+"%)":"";
  const cache=" · 缓存命中 "+(x.cached==null?"未知":fmt(x.cached)+ratio)+
    (x.uncached==null?"":" · 未命中 "+fmt(x.uncached))+
    (x.cache_write==null?"":" · 写入 "+fmt(x.cache_write));
  const rebuilt={segment_age:"段落到期",scope_changed:"授权或协议变化",expired:"保留期满",
    context_boundary:"窗口已满",feedback_incomplete:"反馈不完整",compaction:"上下文压缩",
    retention_expired:"保留期满",source_withdrawn:"来源撤回",transport_uncertain:"传输中断",
    world_source_revised:"世界模型的证据已更新",recall_source_revised:"记忆来源已更新"}[x.rebuilt];
  return "输入 "+fmt(x.in_tok)+" · 输出 "+fmt(x.out_tok)+" · "+(t.think==null?"未拆分":
    "推理 "+fmt(t.think)+" · 其他 "+fmt(t.other))+cache+
    (x.context?" · 总窗口 "+fmt(x.context)+" · 预留输出 "+fmt(x.reserved_output):"")+
    (rebuilt?" · 重建原因 "+rebuilt:"");
}
const roleNames={monolith:"自主思考",responder:"生成私聊回复",notes:"整理对话笔记",recap:"整理上下文"};
const callStates={completed:"已返回",pending:"等待回执",cancelled:"已取消",failed:"调用失败",unknown:"待核对",unconfirmed:"未确认",not_submitted:"发送前撤销",rejected:"请求未通过检查"};
function actionLine(x){
  if(x.reason==="empty_response")return "模型正常结束，没有返回正文或工具调用。本次已计量，未执行动作。";
  if(x.reason==="unusable_response")return "模型返回格式不符合约定，本次已计量，未执行动作";
  if(x.reason==="provider_filter")return "服务商中止了这次输出（内容过滤），本次已计量，未执行动作";
  if(x.reason==="provider_resource")return "服务商报告资源不足，本次已计量，未执行动作";
  if(x.reason==="unknown_tool")return "工具未注册，这次提案未执行，调用已计量";
  if(x.reason==="output_limit"){
    const level=Number.isSafeInteger(x.cap)&&Number.isSafeInteger(x.out_tok)?
      (x.out_tok===x.cap?"本次输出已用满上限":x.out_tok>x.cap?"本次输出超过接收上限":"服务商提前截断输出"):"本次输出受长度限制";
    let tail=x.proposed>0?"，收到 "+fmt(x.proposed)+" 个工具调用片段，未执行":"，未执行本次提案";
    if(x.no_text===true)tail+="，无普通正文";
    return level+(x.cap?"（"+fmt(x.cap)+" token，含推理）":"")+tail;
  }
  if(x.incident==="feedback_interrupted")return "模型已返回，工具执行成功。旧宿主在接收工具结果时中断。已核对账本并保留结果，没有重试。";
  if(x.incident==="superseded_tool")return "新消息到达，沙箱动作在执行前取消。旧版把取消当成工具结果，校验失败后停止。";
  if(x.incident==="staged_timeout")return "模型已返回。沙箱工具超时且未提交更改，旧版未能交付超时回执，本段停止。";
  if(x.incident==="late_delivery")return "Slack 已确认送达。旧版在返回结果时再次检查工具时限，导致本段停止。该消息没有重发。";
  if(x.incident==="pending_revision")return "工具已完成。新私信到达时，旧版把对话更新当成运行故障，答复还未开始。";
  if(x.incident==="protected_refusal")return "模型已返回。受保护的路径阻止了文件写入，旧适配器无法核对拒绝回执，本段停止。";
  if(x.state==="not_submitted")return "发送前上下文已更新，旧请求已撤销，本次未调用模型";
  const text=[];
  if(x.state==="pending")text.push("已预留，等待模型回执");
  else if(x.state!=="completed")text.push(callStates[x.state]||"待核对");
  if(x.owl_workspace===true)text.push("Owl 已选入关联资料");
  if(x.owl_workspace===false)text.push("Owl 本次未选入资料");
  if(x.reset)text.push("已切换模型上下文");
  if(x.carried_tools)text.push("模型对话中有 "+x.carried_tools+" 项工具结果");
  if(x.proposed)text.push("提出 "+x.proposed+" 项工具调用");
  const kinds={sandbox_job:"沙箱命令",staged_local:"沙箱命令",memory_read:"读取记忆",world_query:"查询世界模型",local:"本地工具"};
  const refused=new Map(x.refusals||[]);
  const why={protected:"路径受保护",delete:"禁止删除",screened:"内容未通过检查",changed:"文件已变化",capacity:"文件或数量超限",shape:"名称或文件类型不受支持"};
  for(const [i,[kind,rc]] of (x.actions||[]).entries()){
    const reason=why[refused.get(i)];
    if(kind==="sandbox_job"&&rc===125&&reason)text.push("沙箱拒绝写入 · "+reason+"，本次文件变更未提交");
    else text.push((kinds[kind]||"工具")+(rc==null?" · 退出码未知":rc===0?"执行成功":"退出码 "+rc));
  }
  if(!x.actions?.length&&x.proposed)text.push("没有逐项执行回执");
  for(const [op,status] of x.posts||[])text.push("Slack "+postLabel[op]+" · "+(resultLabel[status]||"待核对"));
  if(!text.length&&x.state==="completed"){
    text.push(({monolith:"模型已返回，行动见对应活动记录",notes:"已返回整理结果",recap:"已返回上下文摘要",responder:"已生成结果，暂无投递回执"})[x.role]||"已返回");
  }
  return text.join(" · ");
}
function callRow(x){
  const line=node("li","call-row");
  const head=node("div","call-head");
  const model=x.provider==="deepseek"?"DeepSeek":x.provider==="codex"?"Terra":"未知";
  head.append(node("strong","","#"+x.n+"  "+(roleNames[x.role]||"调用")),node("span","",model+" · "+x.effort),node("time","",clock(x.at)));
  const meta=node("div","call-usage");
  const elapsed=x.request_ms==null?"":(x.request_ms/1000).toFixed(1)+" 秒 · ";
  meta.append(node("span","",elapsed+tokenLine(x)));
  const normal=x.state==="completed"&&!x.incident&&!x.actions?.some(([,rc])=>rc!=null&&rc!==0);
  line.append(head,node("p",normal?"call-result":"call-result waiting",actionLine(x)));
  if(x.reply_texts)line.append(node("p","muted","本次请求已带入 "+x.reply_texts+" 条经核对的 Slack 发信原文。"));
  if(x.state!=="pending")line.append(meta);
  if(x.entry){
    const link=node("button","view-entry",x.state==="pending"?"查看实时推理文本":"查看推理文本");
    link.type="button";link.onclick=()=>vendorOpen(x);
    line.append(link);
  }
  return line;
}
function callList(items){
  const list=node("ol","call-list");
  for(const x of items.slice().reverse())list.append(callRow(x));
  return list;
}
function callSection(items,id,title,local=0){
  const detail=node("details","call-section");
  detail.id=id;
  detail.open=expanded.get(id)===true;
  detail.ontoggle=()=>{if(detail.isConnected)expanded.set(id,detail.open);};
  const split=splitTokens(items),held=items.filter(x=>x.state==="not_submitted").length+local;
  const summary=node("summary");
  summary.append(node("b","",title),node("span","",(items.length+local)+" 次预留"+(held?" · "+held+" 次未提交":"")));
  detail.append(summary);
  let use="已计量输出 "+fmt(items.some(x=>x.out_tok!=null)?split.total:null)+" · 推理 "+fmt(split.think)+" · 其他输出 "+fmt(split.other);
  if(split.unsplit)use+=" · 未拆分 "+fmt(split.unsplit);
  if(split.missing)use+=" · "+split.missing+" 次暂无用量";
  detail.append(node("p","muted",use),callList(items));
  if(local)detail.append(node("p","muted","另有 "+local+" 次在控制端预留前取消，未交给模型。"));
  return detail;
}
function callPanel(s,old){
  const box=$("calls");
  if(!s.v2||(!s.calls?.length&&!s.history?.length&&!s.call_incomplete)){
    box.replaceChildren();box.hidden=true;return;
  }
  if(!box.hidden&&old&&s.start===old.start&&s.active===old.active&&s.status===old.status&&JSON.stringify([old.calls,old.history,old.call_incomplete])===JSON.stringify([s.calls,s.history,s.call_incomplete]))return;
  const focus=box.contains(document.activeElement)?document.activeElement.closest("details")?.id:null;
  const offsets=new Map([...box.querySelectorAll("details")].map(e=>[e.id,e.querySelector("ol")?.scrollTop||0]));
  const items=s.calls||[],top=node("div","call-top");
  top.append(node("h3","","逐次调用"),node("span","",items.length+" 次预留 · 最新在前"));
  box.replaceChildren(top);
  const stamp=items.length?" · 最后一次预留 "+clock(items.at(-1).at):"";
  const hint=s.status==="stale"?"状态待核对，以下为上次记录":
    s.status==="review"?"以下为历史记录，停止回执待核对":
    !s.active?"已停止，以下为历史记录":
    s.status==="rest"?"轮间休息，以下为已发生的调用":
    s.status==="saving"?"正在保存，以下为已发生的调用":"";
  if(hint)box.append(node("p","muted call-snapshot",hint+stamp));
  if(items.length)box.append(callList(items.slice(-3)));
  if(items.length>3)box.append(callSection(items.slice(0,-3),"earlier","本段更早的调用"));
  for(const [i,h] of (s.history||[]).entries()){
    const section=callSection(h.calls,"history"+i,"接续前 · "+date(h.at)+" "+clock(h.at)+" 起",h.missing_local);
    for(const segment of h.recent||[]){
      const previous=node("details","past-notes");
      previous.id="notes"+h.at+"-"+segment.index;
      previous.open=expanded.get(previous.id)===true;
      previous.ontoggle=()=>{if(previous.isConnected)expanded.set(previous.id,previous.open);};
      previous.append(node("summary","","第 "+segment.index+" 轮 · "+clock(segment.at)+" · 已保存的笔记"),noteList(segment.notes,true));
      section.append(previous);
    }
    box.append(section);
  }
  if(s.history_limited)box.append(node("p","muted","已优先显示最近的记录，较早的封存仍然保留。"));
  if(s.call_incomplete)box.append(node("p","caution","有些调用未通过记录核对，暂不显示。"));
  box.append(node("p","muted call-help","输出包含推理和其他输出。这里只显示用量与可核对的操作，未记录的命令正文无法还原。"));
  box.hidden=false;
  for(const section of box.querySelectorAll("details.call-section"))section.querySelector("ol").scrollTop=offsets.get(section.id)||0;
  if(focus)$(focus)?.querySelector("summary")?.focus({preventScroll:true});
}
function chart(rows){
  const top=Math.max(1,...rows.map(x=>x.out_tok));
  const holder=$("chart");holder.replaceChildren();
  for(const r of rows){
    const title=clock(r.start)+" · "+nameOf(r)+" · "+fmt(r.out_tok)+" token";
    const btn=node("button");btn.title=title;btn.setAttribute("aria-label",title);
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 10 100");svg.setAttribute("preserveAspectRatio","none");
    function rect(y,h,color){
      const part=document.createElementNS(svg.namespaceURI,"rect");
      for(const [k,v] of Object.entries({x:0,y:y,width:10,height:h,fill:color}))part.setAttribute(k,v);
      svg.append(part);
    }
    const parts=partsOf(r);
    let bottom=100;
    for(const [amount,color] of [[parts.think,"#237f72"],[parts.other,"#ef7956"],[parts.unsplit,"#b9c9c0"]]){
      if(!amount)continue;
      const h=Math.min(bottom,amount/top*100);
      bottom-=h;rect(bottom,h,color);
    }
    if(!parts.total)rect(98,2,"#b9c9c0");
    btn.append(svg);holder.append(btn);
    btn.onclick=()=>{mode="all";shown=Math.max(48,current.rows.length);expanded.set(r.checkpoint,true);feed(current);$("c"+r.checkpoint).scrollIntoView({block:"start"});};
  }
}
function numbers(s){
  const dm=s.messages,all=s.rows,rounds=all.filter(r=>r.kind==="wake");
  $("stats").replaceChildren();
  function stat(label,v,u){
    const m=node("div","stat");m.append(node("span","",label),node("strong","",fmt(v)),node("small","",u));$("stats").append(m);
  }
  if(s.v2)return ownerNumbers(s,stat);
  stat("已封存的自主轮",s.completed,"轮");
  stat("网页读取成功",sum(rounds,"web_ok"),"/ "+sum(rounds,"web")+" 次");
  stat("思考笔记",rounds.reduce((n,r)=>n+r.activities.thought,0),"条");
  stat("Slack 投递确认",dm.delivered,"/ "+dm.received+" 条");
  $("budget").replaceChildren();$("totals").replaceChildren();$("dm").replaceChildren();
  set("grant",clock(s.start).slice(0,5)+" – "+clock(s.until).slice(0,5));
  row("budget","已预留调用",s.reserved+" / "+s.requests);
  const bar=node("progress");bar.max=s.requests;bar.value=s.reserved;bar.setAttribute("aria-label","时段调用额度");$("budget").append(bar);
  row("budget","完整自主轮",rounds.filter(r=>r.complete).length+" / "+s.completed);
  if(s.lost){
    row("budget","其中中断且未封存",s.lost+" 次");
    $("budget").append(node("p","muted","这部分已扣账，无法核实的 token 用量未计入下方统计。"));
  }
  chart(all);
  row("totals","已计量输入",all.length?fmt(sum(all,"in_tok")):"—");
  row("totals","已计量输出",all.length?fmt(sum(all,"out_tok")):"—");
  const values=all.map(r=>partsOf(r).think);
  if(values.some(n=>n!==null))row("totals",values.includes(null)?"其中已知推理":"其中推理",fmt(values.reduce((v,n)=>v+(n||0),0)));
  const pending=all.filter(r=>r.unmetered).length;
  if(pending)row("totals","缺少用量回执的活动",pending);
  const during=s.work?.kind==="wake",inside=s.work?.kind==="dialog";
  set("dmstate",!s.linked?"未接入":!s.active?"未在查收":inside?"处理中":during?s.between?"轮中查收":"等候间隙":s.eligible?"可查收":"接近截止");
  $("dmstate").className="pill"+(s.eligible&&(!during||s.between)?" good":"");
  if(s.linked){
    row("dm","最近检查",clock(s.last_poll));
    row("dm","最近结果",pollLabel[s.poll_result]||"尚无回执");
    row("dm","累计检查",fmt(dm.polls)+" 次");
  }
  row("dm","已封存私聊",fmt(dm.received));row("dm","其中轮中接入",fmt(dm.inline));
  row("dm","进入后续自主请求",fmt(dm.presented));
  row("dm","已确认投递",fmt(dm.delivered));row("dm","决定不回复",fmt(dm["no-reply"]));
  row("dm","失败或未确认",fmt(dm.failed+dm.unconfirmed+dm["reply-failed"]));
  if(dm.skipped)row("dm","跳过",fmt(dm.skipped));
  set("dmhint",!s.linked?"该时段未接入私聊。":!s.active?"时段结束后停止收信。投递确认不代表已读。":inside?"当前私信的用量和投递结果将在保存后计入。":during?s.between?"在模型请求之间检查私信。正在生成的请求无法中途插入，轮中消息在封存后计入统计。":"此轮余量可能不足以接入新私信，保存后再检查。":s.eligible?"空闲时约每 "+dm.interval_s+" 秒尝试查收。投递确认不代表已读。":"当前剩余额度或时间不足以接收新的私信。");
}
function nameOf(r){
  if(r.kind==="wake")return "第 "+r.num+" 轮 · 自主思考";
  if(r.kind==="segment")return "活动 · 等待归类";
  return r.posts?.some(([op])=>op==="answer")?"Slack · 后续补答":"Slack 私聊";
}
function readings(r){return r.web>0||r.notes?.some(n=>n.kind==="book"||n.kind==="web");}
function noteList(items,previous=false){
  const notes=node("div","notes");
  for(const e of items||[]){
    const section=node("div","note "+e.kind);
    const title=node("h3","",(noteLabel[e.kind]||"记录")+(e.page?" · 第 "+e.page+" 页":"")+(e.cut?" · 节选":"")+(e.masked?" · 已遮盖":""));
    if(e.at)title.append(node("small","",(previous?date(e.at)+" ":"")+clock(e.at)));
    section.append(title,node("p","",e.text));notes.append(section);
  }
  return notes;
}
function meter(items){
  const box=node("details","meter");
  const durations=items.map(c=>c.request_ms).filter(n=>n!=null);
  const label=durations.length?" · 最长已知用时 "+ms(Math.max(...durations)):"";
  box.append(node("summary","","逐次用量"+label));
  const table=node("table");
  const header=table.createTHead().insertRow();
  for(const title of ["调用","用时","输入","输出","其中推理","其他输出"])header.append(node("th","",title));
  const body=table.createTBody();
  items.forEach((c,i)=>{
    const tr=body.insertRow();
    const th=node("th","",String(c.n||i+1)+" "+(roleNames[c.role]||(c.group==="native"?"原生":"辅助")));
    th.append(node("small","",(c.provider==="deepseek"?"DeepSeek · ":c.provider==="codex"?"Terra · ":"")+(c.effort||"未知")));tr.append(th);
    const seconds=c.request_ms==null?"—":(c.request_ms/1000).toFixed(1)+"s";
    for(const text of [seconds,fmt(c.in_tok),fmt(c.out_tok),fmt(splitTokens([c]).think),fmt(splitTokens([c]).other)])tr.append(node("td","",text));
  });
  const pane=node("div","scroll");pane.append(table);
  box.append(pane,node("p","muted","按回执顺序列出。输出含推理，缺少计量以横线标记。"));
  return box;
}
function card(r,first){
  const d=node("details","card");d.id="c"+r.checkpoint;
  const open=expanded.has(r.checkpoint)?expanded.get(r.checkpoint):first;
  d.open=open;
  d.ontoggle=()=>{if(d.isConnected)expanded.set(r.checkpoint,d.open);};
  const h=node("summary"),tag=node("div","tagline");
  const bad=r.complete===false||["failed","unconfirmed","reply-failed"].includes(r.result);
  const badge=r.result==="failed"&&r.kind!=="dialog"?"活动中断":resultLabel[r.result]||(r.complete?"已完成":"未完成");
  tag.append(node("strong","",nameOf(r)),node("span","pill "+(bad?"warn":r.result==="no-reply"?"":"good"),badge));
  const meta=node("div","meta");
  for(const v of [clock(r.start),seconds(r.finished-r.start),r.calls+" 次调用",fmt(r.out_tok)+" 输出"])meta.append(node("span","",v));
  h.append(tag,meta);d.append(h);
  const body=node("div","card-body");
  const info=t=>body.append(node("p","muted",t));
  if(r.posts?.length)for(const [op,status] of r.posts){
    info("Slack · "+postLabel[op]+" · "+(resultLabel[status]||"待核对"));
  }
  if(r.kind==="wake"){
    for(const e of r.embedded||[]){
      const panel=node("div","inline-dm");
      panel.append(node("strong","","第 "+e.index+" 次调用后收到私信 · "+(resultLabel[e.result]||"待核对")));
      panel.append(node("p","",e.presented?"已核对这条私信进入了本轮下一次自主请求。":"本轮没有后续自主请求的呈现回执。"));
      const timing=[["排队",e.queue_ms],["生成回复",e.compose_ms],["提交到确认",e.delivery_ms]].filter(([,v])=>v!=null);
      if(timing.length)panel.append(node("p","",timing.map(([k,v])=>k+" "+ms(v)).join(" · ")));
      body.append(panel);
    }
    if(r.tool_requests){
      info("模型提出 "+r.tool_requests+" 项原生工具调用。"+(r.carried_tools?"后续请求中可核实的工具结果最多有 "+r.carried_tools+" 项。":""));
      if(r.result==="flash_limit")info("本轮在工具调用后到达 DeepSeek 上限。Slack 回复与后续自主轮可继续使用 Terra。");
    }
    const notes=noteList(r.notes);
    if(notes.childElementCount)body.append(notes);
    else info(r.notes?"本轮没有可显示的文字记录。":"本轮的文字和推理计量尚未核实。");
    if(r.withheld)info("部分记录因隐私过滤或篇幅限制而省略。");
    if(r.web)body.append(node("p","reading",r.posts?"网页请求 "+r.web+" 次，可显示的网页回显 "+r.web_ok+" 条。":"网页读取 "+r.web+" 次，成功 "+r.web_ok+" 次。"));
    const states={supported:"有支持",refuted:"有反证",contested:"有争议",unknown:"未知",new:"新命题",verified:"验证通过",contradicted:"与观测不符",expired_unobserved:"到期未观测",inapplicable:"不适用",cancelled:"已撤销",invalid:"无效"};
    if(r.changes?.length)for(const [a,b] of r.changes)info(a==="forecast"?"预测判定 · "+states[b]:"命题修正 · "+states[a]+" → "+states[b]);
    const a=r.activities;
    info("收到 "+a["shell-output"]+" 个 Bash 输出块"+(r.bad==null?"。":"，"+r.bad+" 个退出异常。")+"留下 "+a.thought+" 条思考、"+a.observation+" 条观察、"+a["h01.request"]+" 个提案。");
    if(r.cap)info("末次调用接收上限 "+fmt(r.cap)+" token"+(r.wait?"，"+(r.idle_clock?"连续无进展上限 ":"等待上限 ")+r.wait+" 秒":"")+"。");
    if(r.elapsed_ms!=null)info("末次调用耗时 "+ms(r.elapsed_ms)+(r.signals_seen!=null?"，有 "+fmt(r.signals_seen)+" 次进展信号，结束前静默 "+ms(r.quiet_ms):"")+"。");
    if(!r.complete)info("这段活动未完整结束。只统计已确认的结果，缺失用量不按零计算。");
  }else{
    info(r.kind==="segment"?"没有可核对的活动卡。仅显示调用回执。":r.posts?"仅显示渠道回执和用量，隐藏私聊正文。":"私聊正文不展示。投递与后续整理分开计时。");
    const parts=[["排队",r.queue_ms],["生成回复",r.reply_ms],["提交到确认",r.delivery_ms],["确认后整理",r.remaining_ms]];
    for(const [k,n] of parts)if(n!=null)body.append(node("p","reading",k+" · "+ms(n)));
  }
  const t=partsOf(r);
  const split=node("div","split");
  for(const [k,v] of [["输入",r.in_tok],["输出（含推理）",r.out_tok],["其中推理",t.think],["其他输出",t.other]]){
    const item=node("div");item.append(node("small","",k),node("strong","",fmt(v)));split.append(item);
  }
  body.append(split);
  if(t.unsplit)info("另有 "+fmt(t.unsplit)+" 个输出 token 缺少推理分项。");
  if(r.samples?.some(x=>x.state==="not_submitted"))info("对话在模型请求发出前更新。该次预留已撤销，无需人工批准。");
  for(const [title,g] of [["原生调用",r.native],["辅助调用",r.auxiliary]]){
    if(!g?.calls)continue;
    const efforts=[...new Set(g.efforts.filter(Boolean))].join(" / ");
    info(title+" "+g.calls+" 次"+(efforts?" · "+efforts:"")+" · 输出 "+fmt(g.out_tok)+" · 推理 "+fmt(g.think_tok));
  }
  if(r.samples?.length)body.append(meter(r.samples));
  d.append(body);
  return d;
}
function feed(s){
  const selected=s.rows.filter(r=>mode==="all"||(mode==="read"?readings(r):r.kind===mode||mode==="dialog"&&(r.embedded?.length||r.posts?.length))).reverse();
  for(const btn of document.querySelectorAll("#filters button"))btn.setAttribute("aria-pressed",String(btn.dataset.mode===mode));
  const out=$("feed");out.replaceChildren();
  if(!selected.length){
    const fresh=s.v2&&s.active&&mode==="all"&&!s.rows.length;
    out.append(node("div","panel muted",fresh?"每段活动结束后，记录会显示在这里。用量随模型回执更新。":"这个时段还没有此类可显示的记录。"));
  }
  for(const [i,r] of selected.slice(0,shown).entries())out.append(card(r,i===0));
  $("more").hidden=shown>=selected.length;
}
function paint(s){
  const standalone=paintAutonomy(s.autonomy)&&s.status==="empty";
  if(standalone){
    current=s;lastFetch=Date.now();$("lock").hidden=$("board").hidden=true;
    $("hide").hidden=false;set("sync","刚刚同步");return;
  }
  if(s.status==="empty"){mask("还没有运行记录","等待第一个授权时段。","检查状态");return;}
  const old=current;current=s;lastFetch=Date.now();
  $("board").hidden=$("hide").hidden=false;$("banner").hidden=true;$("lock").hidden=true;
  if(s.v2&&!s.active&&!s.archived){
    $("banner").hidden=false;
    set("banner","时段已停止，缺少封存回执。未确认的调用和消息须人工核对。");
  }
  if(s.v2&&s.status==="review"&&!s.active&&s.archived){
    $("banner").hidden=false;
    set("banner","第 "+(s.before+1)+" 份已封存。"+(s.messages?.unknown?"未确认的消息不会自动重发。":s.linked?"停止期间不查收 Slack。":"结束状态需核对。"));
  }
  if(s.checked===false){$("banner").hidden=false;set("banner","正在核对原生轨迹。未核对的文字与分项用量暂不展示。");}
  hero(s,s.now);set("sync","刚刚同步");set("timebase",date(s.start)+" · 北京时间");
  if(!old||old.start!==s.start){expanded.clear();shown=6;mode="all";}
  timeline(s,old);
  callPanel(s,old);
  if(selected&&!s.calls?.some(x=>x.entry===selected)&&!s.history?.some(h=>h.calls.some(x=>x.entry===selected)))clearEntry();
  const latest=s.calls?.slice().reverse().find(x=>x.entry);
  if(follow&&latest&&selected!==latest.entry)vendorOpen(latest,true);
  if(!old||JSON.stringify(old.previous_notes)!==JSON.stringify(s.previous_notes)){
    $("previous").hidden=!s.previous_notes?.length;
    $("lastNotes").replaceChildren(noteList(s.previous_notes,true));
    $("previous").open=!s.rows.length;
  }
  if(old&&!old.rows.length&&s.rows.length)$("previous").open=false;
  if(!old||old.start!==s.start||JSON.stringify(old.rows)!==JSON.stringify(s.rows))feed(s);
  numbers(s);
}
async function refresh(manual=false){
  if(busy||document.hidden||locked&&!manual)return;
  if(manual){
    locked=false;
    try{sessionStorage.removeItem("pisces-manual-lock");}catch{}
  }
  clearTimeout(timer);busy=true;
  const before=epoch,abort=new AbortController();pulseAbort=abort;
  const timeout=setTimeout(()=>abort.abort(),22000);
  set("sync","同步中");
  let delay=5000;
  try{
    const res=await readPulse(abort.signal);
    if(!res.ok)throw Error("connection");
    const data=await res.json();
    if(before===epoch){paint(data);delay=data.active||data.autonomy?3000:15000;}
  }catch(e){
    if(before===epoch)handleError(e);
    if(["pair","key","route"].includes(e.message))delay=0;
    else delay=10000;
  }finally{
    clearTimeout(timeout);busy=false;pulseAbort=null;
    if(before===epoch&&delay&&!locked&&!document.hidden)timer=setTimeout(refresh,delay);
    else if(before!==epoch&&!locked&&!document.hidden)timer=setTimeout(refresh,200);
  }
}
$("access").onclick=$("reload").onclick=()=>refresh(true);
$("lockScreen").onclick=$("hide").onclick=lock;
$("copy").onclick=async()=>{try{await navigator.clipboard.writeText(fingerprint);set("copy","指纹已复制");}catch(e){set("copy","请长按上方指纹复制");}};
$("filters").onclick=ev=>{if(ev.target.dataset.mode&&current){mode=ev.target.dataset.mode;shown=6;feed(current);}};
$("more").onclick=()=>{shown+=8;feed(current);};
document.addEventListener("visibilitychange",()=>{if(document.hidden)shield();else resume();});
window.addEventListener("pagehide",()=>shield());
window.addEventListener("pageshow",e=>{if(e.persisted)resume();});
setInterval(()=>{
  if(!current||document.hidden)return;
  const elapsed=Date.now()-lastFetch;
  if(elapsed>=30000){
    set("sync","等待更新");
    mask("快照已过期","重新验证后读取最新数据。","重试");
    return;
  }
  if(elapsed<6000&&current.active){
    const instant=current.now+Math.max(0,Math.floor(elapsed/1000));
    if(instant>=current.until){
      set("phase","授权时间已到");
      set("flag","等待控制端确认");set("sub","正在核对时段停止回执。");
      $("hero").classList.remove("active");clearLive();$("run").replaceChildren();
      return;
    }
    hero(current,instant);liveClock(current,instant);
  }
},1000);
try{locked=sessionStorage.getItem("pisces-manual-lock")==="1";}catch{}
if(locked)shield(true);else resume();

function ownerHero(s,now){
  $("hero").classList.toggle("active",s.active&&s.status!=="stale");
  const flag=!s.active?"已停止":s.status==="stale"?"等待更新":s.status==="saving"?"正在封存":s.status==="ending"?"正在结束":"运行中";
  set("flag",(s.real?"H01":"离线")+" · "+flag);
  set("clock",date(s.now)+" "+clock(now));
  const roles={responder:"正在写回复",monolith:"正在思考",notes:"正在整理对话",recap:"正在回顾经历"};
  const live=s.active&&["wake","dialog"].includes(s.status),c=s.counters;
  let title=phases[s.status]||"等待状态更新",info;
  if(s.status==="review"){
    const last=s.calls?.at(-1);
    if(s.archived&&s.stop==="segment_failed"){
      title="活动已中断";
      info=last?.state==="completed"&&last.proposed>0&&!last.actions?.length?
        "第 "+last.n+" 次调用已返回，提出 "+last.proposed+" 项工具调用。观察站缺少逐项工具回执，须查封存记录。":
        "活动未正常结束。可在下方查看模型调用和投递回执。";
    }else info="停止回执需要核对。未确认的消息不会自动重发。";
  }
  else if(!s.active)info=(s.ended?clock(s.ended)+" · ":"")+(stopLabel[s.stop]||"时段已关闭")+"。";
  else if(s.status==="stale")info=s.updated?"最后一次控制端更新在 "+clock(s.updated)+"，正在核对运行状态。":"正在恢复已封存的经历，等待控制端首次更新。";
  else if(s.status==="saving")info="正在核对本时段的用量、投递回执和历史。";
  else if(s.status==="ending")info=s.stop_requested?"停止请求已登记。正在核对最后的回执。":"停止接收新工作，等已提交的调用结束。";
  else if(live){
    title=s.computing?roles[s.role]||title:c.tools?"正在执行工具":s.role?"等待模型确认":"正在整理本轮记录";
    info=(c.started>c.ended?"第 "+c.started+" 轮 · ":"")+(c.mailbox?c.mailbox+" 条私信待处理。":"")+
      (s.computing&&s.progress?"上次进展距今 "+seconds(Math.max(0,now-s.progress))+"。":"正在等待下一条回执。");
  }else if(s.status==="rest")info=s.due?"最早 "+clock(s.due)+" 可开始下一轮。"+(s.eligible?"休息时仍会查收私信。":""):"等待调度。";
  else info="当前没有占用模型。"+(s.eligible?"可以查收私信。":"");
  set("phase",title);set("sub",info);
  const box=$("run");box.replaceChildren();
  function item(label,v){const span=node("span","",label);span.append(node("b","",v));box.append(span);}
  if(s.work)item("本段已进行",seconds(now-s.work.start));
  else if(s.due&&s.active)item("距下轮至少",seconds(Math.max(0,s.due-now)));
  else item("本时段",seconds((s.ended||s.now)-s.start));
  if(s.active)item("剩余",seconds(Math.max(0,s.until-now)));
  item(s.block?"本段调用":"请求",s.block?s.reserved+" 次":s.reserved+" / "+s.requests);
}
function ownerNumbers(s,stat){
  const m=s.messages,c=s.counters;
  stat(s.block?"本段已结束的自主轮":"已结束的自主轮",s.completed,"轮");
  stat("网页请求",c.web,"次");
  stat("已计量调用",s.metered,"/ "+s.reserved+" 次");
  stat(s.real?"Slack 投递确认":"Slack 模拟投递",s.real?m.delivered:m.simulated,"条");
  for(const id of ["budget","totals","dm"])$(id).replaceChildren();
  set("grant",s.block?"截止 "+date(s.until)+" "+clock(s.until).slice(0,5):clock(s.start).slice(0,5)+" – "+clock(s.until).slice(0,5));
  if(s.block){
    row("budget","当前记录段","第 "+s.block+" 段 · "+clock(s.start)+" 起");
    row("budget","本段最晚封存",clock(s.block_end));
    row("budget","本段已预留调用",s.reserved+" / "+s.requests);
    row("budget","本段自主轮已开始",c.started+" / "+s.rounds);
    $("budget").append(node("p","muted","每段结束时核对并封存。正常接续时，累计用量和最终截止时间保持不变。"));
  }else{
    row("budget","已预留调用",s.reserved+" / "+s.requests);
    const bar=node("progress");bar.max=s.requests;bar.value=s.reserved;bar.setAttribute("aria-label","时段调用额度");$("budget").append(bar);
    row("budget","自主轮已开始",c.started+" / "+s.rounds);
  }
  row("budget","等待终态的调用",s.unresolved);
  if(s.carried){
    const prior=s.carried.prior_requests+s.carried.prior_unsubmitted;
    row("budget","切换前已占用",prior+" 次");
    if(s.carried.prior_unsubmitted)row("budget","其中未提交给模型",s.carried.prior_unsubmitted+" 次");
    if(s.block)row("budget","累计已预留",(prior+s.reserved)+" 次");
    else row("budget","合计占用",prior+s.reserved+" / "+(prior+s.requests));
  }
  if(s.providers?.deepseek){
    const ds=s.providers.deepseek;
    const terra=s.providers.codex;
    row("budget",s.block?"Terra 本段调用":"Terra 调用",terra.calls+" 次");
    if(terra.monolith_receive)row("budget","Terra 自主单次接收上限",fmt(terra.monolith_receive)+" token");
    if(Number.isSafeInteger(terra.total_tokens)){
      row("budget","Terra 累计输入与输出",fmt(terra.total_tokens)+" token");
      if(terra.isolated_tokens)row("budget","Terra 用量未知，永久预留",fmt(terra.isolated_tokens)+" token");
      if(terra.pending_tokens)row("budget","Terra 在途预留",fmt(terra.pending_tokens)+" token");
      row("budget","Terra 总上限",fmt(terra.token_limit)+" token");
      const bar=node("progress");bar.max=terra.token_limit;
      bar.value=terra.total_tokens+(terra.pending_tokens||0)+(terra.isolated_tokens||0);
      bar.setAttribute("aria-label","Terra 已计量用量与预留");$("budget").append(bar);
    }
    row("budget",s.block?"DeepSeek 本段调用":"DeepSeek 调用",ds.only_amount?ds.calls+" 次 · 无独立次数限制":ds.calls+" / "+ds.limit+" 次");
    if(ds.monolith_receive)row("budget","DeepSeek 单次接收上限",fmt(ds.monolith_receive)+" token");
    row("budget",s.block?"本段峰价估算":"DeepSeek 峰价估算",Number.isSafeInteger(ds.estimated_micro)?"¥"+(ds.estimated_micro/1e6).toFixed(4):"等待完整回执");
    if(s.carried?.prior_flash){
      row("budget","DeepSeek 累计占用",(s.carried.prior_flash+ds.calls)+(ds.only_amount?"":" / "+(s.carried.prior_flash+ds.limit))+" 次");
      if(Number.isSafeInteger(s.carried.prior_peak)&&Number.isSafeInteger(ds.estimated_micro))
        row("budget","DeepSeek 累计峰价估算","¥"+((s.carried.prior_peak+ds.estimated_micro)/1e6).toFixed(4));
    }
    if(ds.only_amount){
      row("budget","含在途预留的占用","¥"+(ds.committed_micro/1e6).toFixed(4));
      row("budget","本地可用余额","¥"+(Math.max(0,ds.cap_micro-ds.committed_micro)/1e6).toFixed(4));
    }
    row("budget","DeepSeek 本地上限","¥"+(ds.cap_micro/1e6).toFixed(2));
  }
  if(Number.isSafeInteger(s.before))row("budget","最近一次封存","第 "+(s.before+Number(s.archived))+" 份");
  const seal=s.archived?"已封存":!s.active?"缺少回执":s.status==="stale"?"等待状态更新":s.status==="saving"?"正在封存":s.status==="ending"?"结束后封存":"运行中，结束时封存";
  row("budget",s.block?"本段封存状态":"本时段",seal);
  chart(s.rows);
  for(const [k,t] of [["in_tok","已计量输入"],["out_tok","已计量输出"],["think_tok","其中已知推理"]])row("totals",t,fmt(s.usage[k]));
  const detail=splitTokens(s.calls||s.rows.flatMap(r=>r.samples||[]));
  row("totals","其他输出（已知）",fmt(detail.other));
  if(detail.unsplit)row("totals","缺少拆分的输出",fmt(detail.unsplit));
  if(s.withdrawn)row("totals","已撤销，未提交",s.withdrawn);
  if(s.metered<s.reserved-(s.withdrawn||0))row("totals","暂未取得用量",s.reserved-s.metered-(s.withdrawn||0));
  set("dmstate",!s.linked?"未接入":!s.active?"未在查收":m.unknown?"待核对":m.fault?"查收中断":!s.eligible?"等待确认":s.role==="responder"?"处理中":"可查收");
  $("dmstate").className="pill"+(s.eligible&&!m.unknown?" good":"");
  if(s.linked){
    row("dm","最近成功检查",clock(s.last_poll));
    if(s.initiative_limit==="unlimited")row("dm","主动分享","总次数不限 · 每组间隔至少 5 分钟");
    row("dm","收到的消息和更正",fmt(m.received));
    row("dm","待处理",fmt(c.mailbox));
    if(c.unanswered)row("dm","时段结束前未能回复",fmt(c.unanswered));
    for(const k of ["reply","answer","share"])row("dm",postLabel[k]+(s.real?"已投递":"已模拟"),fmt(m[k]));
    if(Number.isSafeInteger(m.visible_posts)){
      row("dm","原文已带入后续自主请求",fmt(m.visible_posts)+" / "+fmt(s.real?m.delivered:m.simulated)+" 条");
    }
    if(m.previous_visible_posts)row("dm","承接上段已投递的原文",fmt(m.previous_visible_posts)+" 条");
    row("dm","失败或未确认",fmt(m.failed+m.unconfirmed));
    if(m.skipped)row("dm","跳过",fmt(m.skipped));
  }
  set("dmhint",!s.linked?"该时段未接入私聊。":!s.active?"时段结束后停止查收。":m.unknown?"存在未确认的投递，等待核对。":"模型工作时也能接收消息，当前请求结束后按新内容处理。一次来信可以有多条回复，投递确认不代表已读。");
}
