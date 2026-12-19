"""Generate a static pairing page from only the operator's ephemeral public key."""
import base64
from datetime import datetime, timezone
import hashlib

from pisces_h01.codec import canonical, fields, require


def digest(value):
    return base64.b64encode(hashlib.sha256(value.encode()).digest()).decode()


def render(challenge):
    fields(challenge,("key","fingerprint","expiry"))
    der=base64.b64decode(challenge["key"],validate=True)
    require(385<=len(der)<=512 and hashlib.sha256(der).hexdigest()[:20]==challenge["fingerprint"]
            and type(challenge["expiry"]) is int, "public_key")
    stamp=datetime.fromtimestamp(challenge["expiry"],tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    javascript='const challenge='+canonical(challenge)+';\n'+SCRIPT
    csp=("default-src 'none'; base-uri 'none'; form-action 'none'; connect-src 'none'; "
         "style-src 'sha256-"+digest(STYLE)+"'; script-src 'sha256-"+digest(javascript)+"'")
    return (HTML.replace("$POLICY",csp).replace("$FINGERPRINT",challenge["fingerprint"])
            .replace("$EXPIRY",stamp).replace("$STYLE",STYLE).replace("$SCRIPT",javascript))


STYLE="""*{box-sizing:border-box}
body{margin:0;background:#f2f6f6;color:#123437;font:16px/1.6 system-ui,sans-serif}
main{width:min(100%,37rem);padding:1.25rem;margin:4vh auto}
header{color:#086358;font-size:.86rem;font-weight:650;letter-spacing:.08em}
h1{font-weight:700;line-height:1.25;font-size:1.65rem;margin:.7rem 0 1rem}
section{background:#fff;padding:1.1rem;border:1px solid #dce8e5;border-radius:1rem;margin:1rem 0}
label{font-weight:600;display:block;margin-bottom:.45rem}
button{font:inherit;border:0;border-radius:.6rem;background:#006456;color:white;padding:.75rem 1rem;
margin-top:.55rem;width:100%;font-weight:600;cursor:pointer}
button:disabled{background:#647875;cursor:default}
input,textarea,pre{padding:.75rem;width:100%;display:block;border-radius:.6rem;background:#f3f7f6;
color:#102f2f;overflow-wrap:anywhere;white-space:pre-wrap;font:16px/1.5 ui-monospace,monospace;
border:1px solid #c1d3d0;word-break:break-all}
small{display:block;font-size:.86rem;line-height:1.45;color:#405c5b} p{margin:.75rem 0}
code{overflow-wrap:anywhere}#status{color:#005145;min-height:1.5rem;font-weight:600}
:focus-visible{outline:3px solid #02877a;outline-offset:3px}"""


SCRIPT=r"""'use strict';
const byId = id => document.getElementById(id);
const secret = byId('secret'), packet = byId('packet'), statusLine = byId('status');
const act = byId('act'), copy = byId('copy');
const encode = s => new TextEncoder().encode(s);
const available = () => globalThis.isSecureContext && globalThis.crypto?.subtle;
function ready() {
  if (!available()) {
    statusLine.textContent = '浏览器未提供本地加密。请下载后在支持 Web Crypto 的可信浏览器中打开。不要继续输入。';
    return false;
  }
  if (Date.now() >= challenge.expiry*1000) {
    statusLine.textContent = '配对页已过期，请在服务器重新生成。';
    return false;
  }
  return true;
}
async function seal(value) {
  if (!/^xoxb-[a-zA-Z0-9_-]{20,238}$/.test(value)) throw new Error('format');
  const pub = Uint8Array.from(atob(challenge.key), c => c.charCodeAt(0));
  const key = await crypto.subtle.importKey('spki', pub,
    {name:'RSA-OAEP',hash:'SHA-256'},false,['encrypt']);
  const bytes = encode(value);
  try {
    const out = await crypto.subtle.encrypt(
      {name:'RSA-OAEP',label:encode('Pisces-H01 Slack bot pairing v1')},key,bytes);
    return 'PH1.'+challenge.fingerprint+'.'+btoa(String.fromCharCode(...new Uint8Array(out)));
  } finally { bytes.fill(0); }
}
function clear() { secret.value=''; packet.value=''; copy.disabled=true; }
clear();
act.disabled=secret.disabled=!ready();
act.onclick=async()=>{
  const value=secret.value.trim();
  clear();
  if (!ready()) return;
  act.disabled=true;
  try {
    packet.value=await seal(value);
    copy.disabled=false;
    statusLine.textContent='已生成密文。回到服务器，确认出现 PH1 提示后再粘贴。';
  } catch(_) {
    statusLine.textContent='未生成密文。请确认复制的是已安装应用的 Bot User OAuth Token。';
  } finally { act.disabled=false; }
};
copy.onclick=async()=>{
  if (copy.disabled || !packet.value.startsWith('PH1.')) return;
  try {
    await navigator.clipboard.writeText(packet.value);
    statusLine.textContent='已复制密文。粘贴前请确认服务器正在等待 PH1。';
  } catch(_) {
    packet.focus(); packet.select();
    statusLine.textContent='请长按下方密文，选中全部并复制。';
  }
};
window.addEventListener('pagehide',clear);
window.addEventListener('pageshow',clear);
"""


HTML="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="$POLICY">
<meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pisces · 私聊配对</title><style>$STYLE</style></head>
<body><main>
<header>PISCES H01　/　SLACK</header>
<h1>将机器人绑定到个人私聊</h1>
<p>本页在设备上加密，不请求网络。请只在自己的可信设备上打开。明文令牌只粘贴到本页的密码框，不要发给任何人，也不要粘贴到终端。</p>
<section><label>1　先在服务器运行</label>
<pre>/opt/pisces-h01/bin/pisces-slack --pair</pre>
<p>核对终端显示的指纹，必须与下方完全一致。</p>
<code>$FINGERPRINT</code><small>本页失效时间为 $EXPIRY</small></section>
<section><label for="secret">2　粘贴 Slack 机器人令牌</label>
<small>在所安装的 Pisces 应用里打开 OAuth &amp; Permissions，复制 Bot User OAuth Token。可以断网后再粘贴。</small>
<input type="password" id="secret" autocomplete="off" autocorrect="off" autocapitalize="off"
 spellcheck="false" maxlength="244" placeholder="xoxb-…" disabled>
<button id="act" type="button" disabled>在本机加密并清空输入框</button>
<p id="status" role="status" aria-live="polite"></p></section>
<section><label for="packet">3　只把 PH1 密文交给服务器</label>
<textarea rows="4" id="packet" readonly autocomplete="off" spellcheck="false"></textarea>
<button id="copy" type="button" disabled>复制密文</button>
<p>在等待 PH1 的终端粘贴并回车。成功后关闭本页并清空剪贴板历史。配对只校验工作区和唯一私聊，不会发送消息，也不会调用模型。</p></section>
<small>加密采用浏览器内置的 Web Crypto 与 RSA-OAEP 3072 / SHA-256。密钥仅在目标服务器保留至配对完成。复制的密文也不要转发或放进聊天。</small>
</main><script>$SCRIPT</script></body></html>
"""
