"use strict";

const element = id => document.getElementById(id);
const phases = { loading:"模型加载中", running:"生成中", paused:"已暂停", error:"模型启动失败",
                 disconnected:"连接中断" };
const tracks = new Map([...document.querySelectorAll(".track")].map(panel => [
  panel.dataset.track, { text:panel.querySelector(".track-text"), trace:panel.querySelector(".trace") }
]));
let state = null;
let revision = 0;
let activeCommand = false;

function text(id, value) {
  const target = element(id);
  if (target.textContent !== value) target.textContent = value;
}

function phase(value) {
  element("run-state").dataset.phase = value;
  text("phase", phases[value]);
}

function showNotice(message) {
  text("notice", message);
  element("notice").hidden = !message;
}

function refreshControls() {
  const ready = state && (state.phase === "running" || state.phase === "paused");
  for (const id of ["send","toggle","reset"]) element(id).disabled = !ready || activeCommand;
  text("toggle", state?.phase === "paused" ? "继续" : "暂停");
}

function paint(next) {
  state = next;
  phase(state.phase);
  showNotice(state.error || "");
  text("row", state.row.toLocaleString("zh-CN"));
  text("rate", state.rate == null ? "—" : state.rate.toFixed(2));
  text("cache", state.cached_rows + " / " + state.window);
  text("memory", state.memory_gib == null ? "—" : state.memory_gib.toFixed(2));
  text("session", "会话 " + state.session);
  for (const item of state.tracks) {
    const track = tracks.get(item.name);
    if (!track) continue;
    const activity = item.activity.slice(-32).padStart(32,"0");
    if (track.trace.dataset.activity !== activity) {
      track.trace.dataset.activity = activity;
      track.trace.replaceChildren(...Array.from(activity, value => {
        const cell = document.createElement("span");
        if (value === "1") cell.classList.add("active");
        return cell;
      }));
      track.trace.setAttribute("aria-label", "最近 32 行中有 " +
        (activity.match(/1/g)?.length ?? 0) + " 行有活动");
    }
    const content = item.text || (item.name === "User" ? "等待输入" : state.row ? "暂时静默" : "等待模型生成");
    if (track.text.textContent !== content) {
      const follow = track.text.scrollHeight - track.text.scrollTop - track.text.clientHeight < 7;
      track.text.textContent = content;
      if (follow) track.text.scrollTop = track.text.scrollHeight;
    }
    track.text.classList.toggle("empty", !item.text);
  }
  refreshControls();
}

async function request(path, options) {
  const response = await fetch(path, {cache:"no-store", ...options});
  const payload = await response.json();
  if (!response.ok) throw Error(payload.error || "暂时无法连接模型。");
  return payload;
}

async function poll() {
  const started = revision;
  try {
    const next = await request("/api/state");
    if (started === revision && !activeCommand) paint(next);
  } catch {
    if (started === revision && !activeCommand) {
      phase("disconnected");
      showNotice("暂时连不上本地观测服务，正在重试。");
      state = null;
      refreshControls();
    }
  } finally {
    setTimeout(poll, document.hidden ? 2400 : 800);
  }
}

async function command(path, payload, completed) {
  if (activeCommand) return;
  revision++;
  activeCommand = true;
  refreshControls();
  try {
    paint(await request(path,{
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)
    }));
    completed();
  } catch (error) {
    text("input-status", error.message);
  } finally {
    activeCommand = false;
    refreshControls();
  }
}

element("input-form").addEventListener("submit", event => {
  event.preventDefault();
  const input = element("text");
  command("/api/input",{text:input.value},()=>{
    input.value="";
    text("input-status","已送入，等待模型逐行读入。");
    input.focus();
  });
});
element("toggle").onclick = () => command("/api/control",{
  action:state?.phase === "paused" ? "resume" : "pause"
},()=>{ text("input-status",""); });
element("reset").onclick = () => command("/api/control",{action:"reset"},()=>{
  text("input-status","新会话已开始。");
});
poll();
