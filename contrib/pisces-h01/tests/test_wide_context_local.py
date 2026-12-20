import json
from pathlib import Path
import subprocess
import tempfile
from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.policy import Backend, window
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class WideLocalTest(AsyncCase):
    def test_real_renderer_and_signed_compiler_keep_a_large_native_observation(self):
        paragraph = '源起'+('潮汐图谱'*40000)+'核心证据'+('海岸'*20000)+'页末'
        exe = Path(__file__).resolve().parents[3]/'bin/context'
        with tempfile.TemporaryDirectory() as folder:
            track = Path(folder)/'local'
            track.write_text(canonical(dict(type='prompt',run_id='r',step_id='step',text=paragraph))+'\n')
            data = subprocess.check_output([str(exe),'--traj_dir',folder,track.name,'--run','r',
                     '--full-types','prompt','--pin','step','--prefer-results','--max-bytes',
                     str(704*1024)],timeout=20)
        self.assertGreater(len(data),512*1024)
        native = json.loads(data)
        self.assertEqual(len(native),1)
        self.assertIn(paragraph,native[0]['content'])

        async def run(j,t,g,p):
            threads=Threads(j)
            tid=threads.open("tide catalogue",delta={"note":"tide catalogue: earlier west reading"})
            ref=threads.get(tid)[1].ref
            current=threads.open("tide catalogue")
            result = await g.submit(invoke(current,body=native[0]['content']))
            self.assertTrue(p.calls)
            packet,req=p.calls[0]
            self.assertIn(paragraph,req['messages'][0]['content'])
            mounted=json.loads(req['messages'][-1]['content'].split("\n",1)[1])
            self.assertIn(ref,mounted['image_recall_citations']['refs'])
            self.assertTrue(packet.manifest['capacity']['fits'])
            self.assertEqual(result.receipt.state,'completed')

        p = Backend('codex','gpt-offline-terra','codex_ephemeral',4,('synthetic',),max_input=768*1024)
        self.drive(run,calls=4,profile=window(p),scheduling=Scheduling(image_cognition=True).window())

    def test_external_provider_replacement_rejected_before_calls(self):
        from pisces_h01.codec import Rejected
        profile = Backend('codex','gpt-offline-terra','codex_ephemeral',4,('synthetic',),
                          max_input=768*1024)
        async def run(j,t,g,p):
            p.external = True
            with self.assertRaisesRegex(Rejected, "image_cognition_offline"):
                await g.submit(invoke(t))
            self.assertFalse(p.calls)
            self.assertFalse(j.items("unit"))
        self.drive(run,calls=4,profile=window(profile),scheduling=Scheduling(image_cognition=True).window())
