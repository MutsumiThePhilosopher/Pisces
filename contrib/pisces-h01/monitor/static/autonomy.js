"use strict";

const autonomyLabels = {
  waiting:"等待记录", idle:"暂未见新活动", expired:"授权到期", closed:"本段已结束",
  activity:"自主活动进行中", request:"流转至模型", tool:"本地工具运行中", unavailable:"观测暂不可用"
};
const autonomyActions = {finished:"完成", failed:"失败", cancelled:"取消", rejected:"拒绝", unknown:"待核对"};
const autonomyTools = {staged_local:"本地 Bash", desktop_io:"桌面工具", web_read:"网页工具", memory_read:"记忆工具"};
const autonomyClock = new Intl.DateTimeFormat("zh-CN", {
  timeZone:"Asia/Shanghai", hour:"2-digit", minute:"2-digit", second:"2-digit", hourCycle:"h23"
});

function paintAutonomy(view) {
  const section = document.getElementById("autonomy-view");
  const jump = document.getElementById("autonomy-jump");
  const find = suffix => document.getElementById("autonomy-"+suffix);
  const labels = ["phase", "input-time", "input-message", "sources", "counts", "action", "events"];
  const visible = !!view && Object.hasOwn(autonomyLabels, view.phase);
  section.hidden = jump.hidden = !visible;
  if (!visible) {
    delete section.dataset.anchored;
    for (const label of labels) find(label).replaceChildren();
    return false;
  }
  const time = value => Number.isSafeInteger(value) && value > 0 ? autonomyClock.format(new Date(value)) : "—";
  const count = value => Number.isSafeInteger(value) && value >= 0 ? value : 0;
  const actionLabel = action => (autonomyTools[action.capability] || "工具") + " · " +
    (autonomyActions[action.state] || "待核对");
  const el = (name,text) => {
    const child=document.createElement(name);child.textContent=text;return child;
  };

  find("phase").textContent=autonomyLabels[view.phase];
  const input=view.input;
  find("input-time").textContent=input ? time(input.at)+" · 北京时间" : "等待签名记录";
  const sources=input?.sources || {};
  if (view.phase==="unavailable") {
    find("input-message").textContent="暂时无法核对这次实验的观测。";
  } else if (!input) {
    find("input-message").textContent="尚未记录到模型输入的实际呈现。";
  } else if (count(sources.desktop)) {
    find("input-message").textContent="这次请求呈现了桌面事件元数据。画面内容没有留存。";
  } else {
    find("input-message").textContent="这次请求没有桌面输入。完整请求正文没有留存。";
  }
  find("sources").textContent=input ? [
    "桌面 "+count(sources.desktop), "私聊 "+count(sources.paired),
    "其他外部收件 "+count(sources.other), ...(count(sources.unknown)?["来源待核对 "+count(sources.unknown)]:[])
  ].join(" · ") : "";

  const stats=find("counts");stats.replaceChildren();
  const events=find("events");events.replaceChildren();
  find("action").textContent="";
  if (view.phase==="unavailable") return true;
  for (const [label,value] of [["已呈现请求",view.delivered],["本地工具完成",view.finished],
                              ["本地工具失败",view.failed],["关切入选记录",view.care_concern_selections]]) {
    const pair=document.createElement("div");pair.append(el("dt",label),el("dd",String(count(value))));stats.append(pair);
  }
  find("action").textContent=view.action ? "最近结果 · "+actionLabel(view.action) : "尚无已记录的工具结果。";
  for (const item of (Array.isArray(view.recent)?view.recent:[]).slice(-8).reverse()) {
    const row=document.createElement("li");
    const label=item.kind==="input"?"模型输入已呈现 · 外部收件 "+count(item.count)+" 条":actionLabel(item);
    row.append(el("time",time(item.at)),el("span",label));events.append(row);
  }
  if (!events.children.length) events.append(el("li","还没有可核验的递送或结果。"));
  if (location.hash==="#autonomy-view" && section.dataset.anchored!=="yes") {
    section.dataset.anchored="yes";
    section.scrollIntoView({block:"start"});
  }
  return true;
}
