"use strict";
const el=id=>document.getElementById(id);
const data=JSON.parse(el("examples").textContent);
const words={real:"五组对照",window:"当前自主轮",inline:"Slack 轮中插入"};
const stops={voluntary_final:"自主暂停",provider_output_limit:"超出接收上限",provider_output:"协议解码失败",provider_network:"传输中断"};
const why={output_limit:"超过接收上限，回复没有执行。",protocol:"输出未通过解码，没有可执行的回复。",network:"传输中断，没有可用的回复。"};
const labels={monolith:"自主思考",responder:"即时回复",notes:"私聊笔记"};
const info={
 real:"两版使用相同的 Terra、max 强度、2,048 token 接收上限和同一合成前史。选择两侧调用序号，可以比较不同步骤。每段用时是整个情境的时长，卡片中的 token 只计当前选中请求。",
 window:"离线验证。前两次请求来自普通自主轮，后两次来自同一合成实例的共享时段。时段样本开始时有 90 次剩余请求。普通轮的 Bash 上限为 3，并未缩成 2。",
 inline:"离线验证。第 1 次请求返回后接入一条合成私信。第 2 次请求由 responder 处理，先模拟提交再整理笔记。第 4 次沿用原来的 Monolith 上下文，接收工具反馈和私信。这里只演示同一轮中的顺序。"
};
const number=x=>x==null?"—":x.toLocaleString("en-US");
let mode="real",scene="association";
const picks={old:0,new:0,window:2,inline:3};
function item(tag,cls,text){
 const n=document.createElement(tag);
 if(cls)n.className=cls;
 if(text!=null)n.textContent=text;
 return n;
}
function tabs(id,options,chosen,act){
 const p=el(id);p.replaceChildren();
 for(const [k,v] of options){
  const b=item("button","",v);b.dataset.key=k;
  b.setAttribute("aria-pressed",String(k===chosen));
  b.onclick=()=>act(k);p.append(b);
 }
}
function view(q){
 if(el("part").value==="full")return q.full;
 if(el("part").value==="raw")return q.raw;
 const w=JSON.parse(q.raw).wire;
 const messages=JSON.parse(w.input[0].text);
 if(el("part").value==="base")return w.baseInstructions;
 if(el("part").value==="context")return messages.map((m,i)=>"["+i+" · "+m.role+"]\n"+m.content).join("\n\n");
 if(el("part").value==="last")return messages.at(-1).content;
 return q.accepted||why[q.reason]||"此处是请求渲染样本。工具反馈可在下一次自主请求中查看。";
}
function update(key,root,rows){
 const q=rows[picks[key]];
 root.querySelector(".selection").value=String(picks[key]);
 root.querySelector(".spec").textContent=(mode==="real"?data.model:"gpt-offline-terra")+" · "+q.role+" · "+q.effort+" · "+number(q.limit)+" token"+(q.left?" · 剩余 "+q.left+" 个块":"");
 const t=root.querySelector(".meters");
 t.replaceChildren();
 if(mode==="real"){
  for(const [k,title] of [["in_tok","输入"],["out_tok","输出"],["think_tok","其中推理"]]){
   const cell=item("p","",title);
   cell.append(item("b","",number(q.usage?.[k])));t.append(cell);
  }
 }else{
  const idle=q.role==="monolith"&&q.limit===10000;
  for(const [name,n] of [["强度",q.effort],["接收上限",number(q.limit)],[idle?"空闲上限":"等待上限",q.timeout+" s"]]){
   const cell=item("p","",name);cell.append(item("b","",n));t.append(cell);
  }
 }
 const state=root.querySelector(".requestState");
 state.textContent=mode==="real"?(q.accepted?"回复获接收。":why[q.reason]||"无用量回执。"):"仅展示合成请求，不计算订阅用量。";
 if(q.reason&&!q.usage)state.textContent+=" 用量未知。";
 if(q.reason&&q.usage)state.textContent+=" 计量仍保留。";
 root.querySelector(".digest").textContent="SHA-256  "+q.hash;
 const target=root.querySelector("pre");
 target.textContent=view(q);target.scrollTop=0;
}
function panel(key,notes,rows,title,label){
 const box=item("section","panel");
 const head=item("div","head"),top=item("div","top");
 const h=item("h2","",title);
 if(label)h.append(item("span","",label));
 const select=item("select","selection");
 select.setAttribute("aria-label",title+"调用序号");
 rows.forEach((q,i)=>{
  const opt=item("option","","第 "+q.number+" 次 · "+labels[q.role]);
  opt.value=String(i);select.append(opt);
 });
 select.onchange=()=>{picks[key]=Number(select.value);update(key,box,rows);};
 top.append(h,select);head.append(top);
 if(notes){
  const r=notes.row;
  const facts=item("div","data");
  facts.append(item("span","",r.calls+" 次 · 接收 "+r.accepted+" 次 · 共 "+r.seconds.toFixed(3)+" 秒"),
    item("span","outcome"+(r.complete?"":" problem"),stops[r.ending]||r.ending));
  head.append(facts,item("p","description",notes.rating.review));
 }
 head.append(item("div","meters"),item("p","meta spec"),item("p","meta digest"));
 const bar=item("div","top bar");
 const copy=item("button","","复制本栏");
 const pre=item("pre");pre.tabIndex=0;
 pre.setAttribute("aria-label",title+"模型请求");
 copy.onclick=async()=>{
   try{await navigator.clipboard.writeText(pre.textContent);el("notice").textContent="已复制所选内容。";}
   catch{
    const sel=window.getSelection(),range=document.createRange();range.selectNodeContents(pre);
    sel.removeAllRanges();sel.addRange(range);el("notice").textContent="文本已选中，可在系统菜单中复制。";
   }
 };
 bar.append(item("span","requestState"),copy);
 box.append(head,bar,pre);
 update(key,box,rows);
 return box;
}
function render(){
 const real=mode==="real",board=el("board");
 el("notice").textContent="";
 tabs("modes",Object.entries(words),mode,k=>{mode=k;render();});
 const options=real?Object.entries(data.cases).map(([k,v])=>[k,v.title]):
  (mode==="window"?[["0","普通轮 · 开始"],["1","普通轮 · 反馈"],["2","共享 · 开始"],["3","共享 · 反馈"]]:
   [["0","1 自主思考"],["1","2 即时回复"],["2","3 私聊笔记"],["3","4 返回自主轮"]]);
 tabs("scenes",options,real?scene:String(picks[mode]),k=>{
  if(real){scene=k;picks.old=picks.new=0;}else picks[mode]=Number(k);
  render();
 });
 el("syncControl").hidden=!real;
 el("intro").textContent=info[mode];
 const scripts=el("part").querySelector('option[value="script"]');
 if(!real&&el("part").value==="script")el("part").value="full";
 scripts.disabled=!real;
 board.classList.toggle("solo",!real);
 board.replaceChildren();
 if(real){
  for(const k of ["old","new"]){
   const col=data.cases[scene].columns[k];
   board.append(panel(k,col,col.requests,k==="old"?"旧版":"新版",data[k].slice(0,7)));
  }
  const pair=Array.from(document.querySelectorAll("pre"));
  let busy=false;
  pair.forEach((p,i)=>p.addEventListener("scroll",()=>{
    if(busy||!el("sync").checked||el("open").checked)return;
    const other=pair[1-i],range=p.scrollHeight-p.clientHeight;
    if(range<=0)return;
    busy=true;
    other.scrollTop=(other.scrollHeight-other.clientHeight)*p.scrollTop/range;
    requestAnimationFrame(()=>{busy=false;});
  }));
 }else{
  const p=panel(mode,null,data.extra[mode],words[mode],data.current.slice(0,7));
  p.querySelector(".selection").hidden=true;
  board.append(p);
 }
}
el("part").onchange=render;
el("font").onchange=()=>el("board").classList.toggle("wide",el("font").checked);
el("open").onchange=()=>el("board").classList.toggle("expanded",el("open").checked);
el("commits").textContent="旧版 "+data.old+"　对照新版 "+data.new+"　当前运行核心 "+data.current+"。";
render();
