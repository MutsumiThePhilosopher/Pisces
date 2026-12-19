"""Operator and browser interoperability. Synthetic identifiers, no external requests."""
import json
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Fault, Rejected, canonical
from sandbox import slack_api as api, slack_pair as pair, slack_page

OWNER={"workspace":"https://synthetic-pool.slack.com/","user":"U01TESTABC"}
IDENTITY=dict(ok=True,team_id="T0100DEMO",bot_id="B0100DEMO",user_id="U0100DEMO",url=OWNER["workspace"])
ROOM=dict(user=OWNER["user"],id="D01TESTABC",is_im=True)
BINDING=dict(team=IDENTITY["team_id"],bot=IDENTITY["bot_id"],actor=IDENTITY["user_id"],
             peer=ROOM["user"],channel=ROOM["id"])


def synthetic():
    return "xox"+"b-"+secrets.token_hex(19)


class FakeWeb:
    """Only the third-party HTTP endpoint is replaced."""
    def __init__(self):
        self.scopes=set(api.SCOPES)
        self.bot=IDENTITY.copy()
        self.room=ROOM.copy()
        self.calls=[]
        self.items=[]
        self.gap=False
        self.failure=None

    def __call__(self,token,method,data):
        api.token_syntax(token)
        self.calls.append((method,data))
        if method=="auth.test":
            return self.bot,self.scopes
        if method=="conversations.open":
            assert data=={"users":OWNER["user"],"return_im":True}
            return dict(ok=True,channel=self.room),self.scopes
        if method=="conversations.history":
            assert data["channel"]==ROOM["id"] and data["limit"]==15
            return dict(ok=True,messages=self.items,has_more=self.gap),self.scopes
        assert method=="chat.postMessage" and data["channel"]==ROOM["id"]
        assert data["parse"]=="none" and not any(data[k] for k in
              ("link_names","unfurl_links","unfurl_media","mrkdwn"))
        if self.failure:
            raise self.failure
        return dict(ok=True,channel=ROOM["id"],ts="1764020010.567891"),self.scopes


def webcrypto(challenge, token):
    html=slack_page.render(challenge)
    script,=re.findall(r"<script>(.*?)</script>",html,re.S)
    style,=re.findall(r"<style>(.*?)</style>",html,re.S)
    assert ("'sha256-"+slack_page.digest(script)+"'") in html
    assert ("'sha256-"+slack_page.digest(style)+"'") in html
    assert "connect-src 'none'" in html and "form-action 'none'" in html and "<form" not in html
    assert all(k not in html for k in ("https:","fetch(","localStorage","document.cookie","innerHTML"))
    # Exercise the exact page code with WebCrypto, including validation, field
    # clearing and ciphertext copying. No input is passed in process arguments.
    js="""
const crypto = require('node:crypto').webcrypto;
Object.assign(globalThis,{isSecureContext:true});
const items={};
const document={getElementById:(k)=>items[k]??=( {value:'',disabled:true} )};
const window={addEventListener:()=>{}};
""" +script+"""
(async()=>{
  secret.value = require('node:fs').readFileSync(0,'utf8');
  await act.onclick();
  if (secret.value || copy.disabled || !packet.value.startsWith('PH1.')) process.exit(6);
  process.stdout.write(packet.value);
})().catch(()=>process.exit(7));
"""
    p=subprocess.run(["node","-e",js],input=token,text=True,capture_output=True,timeout=12)
    if p.returncode:
        raise AssertionError("WebCrypto page operation failed")
    return p.stdout


class Pairing(unittest.TestCase):
    def test_T09_T10_T11_T12_priority_internal_inbox_rate_limit_and_revalidation(self):
        from pisces_h01.config import write_private
        from sandbox import slack_gate as gate
        clock=[1764020200.]
        fake=FakeWeb()
        deny=[False]
        def rpc(token,method,body):
            if deny[0] and method=="conversations.history":
                raise api.RateLimited("95")
            return fake(token,method,body)
        active=[]
        box=gate.Inbox()
        with tempfile.TemporaryDirectory() as temp:
            store=pair.Store(Path(temp)/"private",clock=lambda:clock[0],rpc=rpc)
            with store.locked(creating=True):
                write_private(store.owner,canonical(OWNER).encode())
                payload=dict(token=synthetic(),binding=BINDING,after="1764020005.000000")
                write_private(store.creds,canonical(payload).encode())
                def get():
                    x=gate.Exchange(store,"example",lambda:None,real=False,elapsed=lambda:clock[0])
                    return x.begin("reply",period_start=1764020000,inbox=box,
                                   before_claim=lambda:active.append(True))
                self.assertIsNone(get())
                clock[0]+=1
                with self.assertRaisesRegex(Rejected,"cooldown"):
                    get()
                clock[0]+=1
                self.assertIsNone(get())
                self.assertEqual(sum(k=="auth.test" for k,b in fake.calls),1)
                self.assertEqual(active,[])
                self.assertFalse((store.root/"cursor").exists())
                clock[0]+=2
                deny[0]=True
                with self.assertRaises(api.RateLimited):
                    get()
                deny[0]=False
                clock[0]+=94
                with self.assertRaisesRegex(Rejected,"cooldown"):
                    get()
                clock[0]+=1
                fake.items=[dict(user=OWNER["user"],type="message",ts="1764020206.000000",text="First")]
                self.assertEqual(get()[1],"First")
                self.assertEqual(active,[True])
                clock[0]+=2
                self.assertIsNone(get())
                clock[0]+=2
                fake.items.append(dict(user=OWNER["user"],type="message",ts="1764020300.000000",text="Next"))
                fake.bot["user_id"]="U01OTHER22"
                with self.assertRaisesRegex(Rejected,"binding_changed"):
                    get()
                self.assertEqual(active,[True])
                self.assertEqual(store.read(store.root/"cursor")["after"],"1764020206.000000")
                store.disable()
                with self.assertRaisesRegex(Rejected,"slack_disabled"):
                    get()
                self.assertFalse(any(k=="chat.postMessage" for k,b in fake.calls))
                self.assertEqual(api.RateLimited("?").delay,60)

    def test_T02_T10_T12_operator_test_spent_even_if_no_ack(self):
        from pisces_h01.config import write_private
        from sandbox import slack_gate
        for outcome,err in (("delivered",None),("unconfirmed",TimeoutError()),
                            ("failed",Rejected("slack_invalid_auth"))):
            with self.subTest(outcome=outcome),tempfile.TemporaryDirectory() as temp:
                fake=FakeWeb()
                fake.failure=err
                store=pair.Store(Path(temp)/"private",rpc=fake)
                with store.locked(creating=True):
                    token=synthetic()
                    write_private(store.owner,canonical(OWNER).encode())
                    payload=dict(token=token,binding=BINDING,after="1764020005.000000")
                    write_private(store.creds,canonical(payload).encode())
                    result=slack_gate.link_test(store)
                    self.assertEqual(result["decision"],outcome)
                    self.assertIs(result["confirmed"],outcome=="delivered")
                    self.assertFalse(result["submitted"] or result["read_history"] or result["listener"])
                    with self.assertRaisesRegex(Rejected,"link_test_already_spent"):
                        slack_gate.link_test(store)
                    self.assertEqual(store.status()["attempts"][outcome],1)
                    self.assertNotIn(token,canonical([result,store.status(),fake.calls]))
                    sent=[b for m,b in fake.calls if m=="chat.postMessage"]
                    self.assertEqual(len(sent),1)
                    self.assertEqual(sent[0]["channel"],ROOM["id"])
                    self.assertIn("未调用模型",sent[0]["text"])
                    self.assertFalse(any(m=="conversations.history" for m,b in fake.calls))
                    self.assertFalse((store.root/"cursor").exists())

    def test_T12_manifest_scopes_and_interoperability_no_credentials_in_output(self):
        app=json.loads((BASE/"deploy/slack-manifest.json").read_text())
        self.assertEqual(app["oauth_config"],{"scopes":{"bot":["chat:write","im:write","im:history"]}})
        self.assertEqual(set(app["oauth_config"]["scopes"]["bot"]),api.SCOPES)
        self.assertFalse(app["settings"]["socket_mode_enabled"])
        fake=FakeWeb()
        with tempfile.TemporaryDirectory() as tmp:
            state=pair.Store(Path(tmp)/"private",rpc=fake)
            self.assertFalse(state.status()["paired"])
            token=synthetic()
            with state.locked(creating=True):
                c=state.prepare(OWNER)
                with self.assertRaisesRegex(Rejected,"recipient_already_fixed"):
                    state.prepare(dict(OWNER,user="U01OTHER9"))
                self.assertEqual(c,state.prepare(OWNER))
                cli=subprocess.run([BASE/"deploy/pisces-slack","--render-page"],
                                   input=canonical(c),text=True,capture_output=True,check=True)
                self.assertEqual(cli.stdout,slack_page.render(c))
                self.assertEqual(cli.stderr,"")
                self.assertNotIn(OWNER["user"],cli.stdout)
                packet=webcrypto(c,token)
                self.assertTrue(pair.ENVELOPE.fullmatch(packet))
                self.assertNotIn(token,packet)
                with self.assertRaisesRegex(Rejected,"encrypted_packet_required"):
                    state.pair(token)
                with self.assertRaisesRegex(Rejected,"encrypted_packet_required"):
                    state.pair(packet[:-2]+"AA" if not packet.endswith("AA") else packet[:-2]+"BB")
                self.assertEqual(fake.calls,[])
                result=state.pair(packet)
                self.assertTrue(result["paired"])
                self.assertFalse(result["automatic_delivery"])
                self.assertFalse(state.key.exists())
                self.assertEqual(state.creds.stat().st_mode&0o777,0o600)
                self.assertEqual(state.verify()["binding"],BINDING)
                with self.assertRaisesRegex(Rejected,"already_paired"):
                    state.pair(packet)
                with self.assertRaisesRegex(Fault,"slack_busy"):
                    with pair.Store(state.root).locked():
                        self.fail("duplicate lock")
                fake.bot["bot_id"]="B02OTHER22"
                with self.assertRaisesRegex(Rejected,"binding_changed"):
                    state.verify()
                state.disable()
                with self.assertRaises(Rejected):
                    state.verify()
                self.assertNotIn(token,canonical([result,state.status(),fake.calls]))
                state.forget()
                self.assertFalse(state.creds.exists())
                self.assertEqual(set(k for k,b in fake.calls),{"auth.test","conversations.open"})
                state.enable()
                c2=state.prepare(OWNER)
                self.assertNotEqual(c2["fingerprint"],c["fingerprint"])
                with self.assertRaises(Rejected):
                    state.pair(packet)
                state.clock=lambda:c2["expiry"]+1
                with self.assertRaisesRegex(Rejected,"pairing_expired"):
                    state.challenge()

    def test_T12_fail_closed_permissions_and_owner_pin(self):
        now=time.time()
        with tempfile.TemporaryDirectory() as tmp:
            state=pair.Store(Path(tmp)/"new",clock=lambda:now+1)
            with state.locked(creating=True):
                (state.root/"recipient").symlink_to("outside")
                with self.assertRaises(Fault):
                    state.prepare(OWNER)
            state.root.chmod(0o755)
            with self.assertRaises(Fault):
                state.status()
        for token in ("", "invalid", "xoxp-"+secrets.token_hex(22), synthetic()+"\n", synthetic()+"\r"):
            with self.assertRaises(Rejected):
                api.bind(token,OWNER,rpc=FakeWeb())
        for field,data in (("bot",dict(url="https://other.slack.com/")),("bot",dict(bot_id=None)),
               ("bot",dict(is_enterprise_install=True)),("bot",dict(user_id=OWNER["user"])),
               ("room",dict(id="C01TESTABC")),("room",dict(user="U02SOMEONE")),
               ("room",dict(is_ext_shared=True)),("room",dict(is_im=False)),
               ("room",dict(is_mpim=True)),("room",dict(team="T02SOMEONE"))):
            rpc=FakeWeb()
            getattr(rpc,field).update(**data)
            with self.subTest(changed=field,keys=list(data)),self.assertRaises(Rejected):
                api.bind(synthetic(),OWNER,rpc=rpc)
        for scopes in (set(),api.SCOPES|{"channels:read"},api.SCOPES-{"chat:write"}):
            rpc=FakeWeb()
            rpc.scopes=scopes
            with self.assertRaisesRegex(Rejected,"scope_mismatch"):
                api.bind(synthetic(),OWNER,rpc=rpc)

    def test_T12_no_redirection_or_external_diagnostics(self):
        token=synthetic()
        with patch.object(api.http.client,"HTTPSConnection") as connect:
            conn=connect.return_value
            response=conn.getresponse.return_value
            response.status=302
            with self.assertRaisesRegex(Rejected,"slack_unconfirmed"):
                api.https(token,"auth.test",{})
            self.assertEqual(connect.call_args.args,("slack.com",))
            self.assertEqual(conn.request.call_count,1)
            _,path=conn.request.call_args.args
            self.assertNotIn(token,path)
            self.assertNotIn(token.encode(),conn.request.call_args.kwargs["body"])
            self.assertEqual(conn.request.call_args.kwargs["headers"]["Authorization"],"Bearer "+token)
            conn.request.side_effect=TimeoutError(token)
            with self.assertRaisesRegex(Fault,"slack_unconfirmed") as e:
                api.https(token,"auth.test",{})
            self.assertNotIn(token,str(e.exception))
            with self.assertRaises(Rejected):
                api.https(token,"files.upload",{})
            self.assertEqual(conn.request.call_count,2)

    def test_T02_T12_filtered_history_and_unknown_response(self):
        f=FakeWeb()
        now=1764020012
        first=f"{now-2}.123400"
        after=f"{now-20}.000001"
        row=dict(type="message",ts=first,text="Hi!",user=BINDING["peer"])
        for changed in (dict(user="U02SOMEONE"),dict(type="file"),dict(channel="C01TESTABC"),
            dict(subtype="message_changed"),dict(thread_ts=first),dict(edited={}),dict(attachments=[]),
            dict(bot_id="B0199OTHER"),dict(team="T0200OTHER"),dict(ts=after),
            dict(ts=f"{now+7}.123400"),dict(text=synthetic()),dict(text="https://invalid.example")):
            f.items.append(dict(row,**changed))
        self.assertIsNone(api.next_message(synthetic(),BINDING,after,now,rpc=f))
        f.items.insert(0,dict(row,ts=f"{now-1}.089054"))
        f.items.append(row)
        self.assertEqual(api.next_message(synthetic(),BINDING,after,now,rpc=f),(first,"Hi!"))
        f.gap=True
        with self.assertRaisesRegex(Rejected,"history_gap"):
            api.next_message(synthetic(),BINDING,after,now,rpc=f)
        receipt=api.exchange_id(BINDING,first)
        self.assertNotIn(first,receipt)
        for error,state in ((None,"delivered"),(TimeoutError("example"),"unconfirmed"),
                            (Rejected("slack_token_revoked"),"failed")):
            f.failure=error
            self.assertEqual(api.post(synthetic(),BINDING,"你好。",receipt,rpc=f),state)
        for value in ("<@U0100SOME>","@here","<https://invalid.example|other>","<!channel>",synthetic(),
                      "a"*1601,"hello\u0001","https://example.org"):
            with self.assertRaises(Rejected):
                api.post(synthetic(),BINDING,value,receipt,rpc=f)
        self.assertEqual(sum(op=="chat.postMessage" for op,_ in f.calls),3)
