"""Offline calibration against independent reference encoders. Use only pinned public data."""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import unicodedata

from pack import checked, FLASH, OPENAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pisces_h01 import meter

SEED = 512073


def corpus():
    rng = random.Random(SEED)
    glyphs = ("国語平仮名カナ中文，上海Ψχάξτεعربيّةગુજરાતીไทย한국어"
              "יהודהदेवपानीଏକ🌒💡❤️🥝☔️💬🙋🏽‍♂️é🇺🇳🫖"
              "xyzuvpqr ABC--23  ＿:1729[]?!/$ \r\n\t\u0301")
    basics = {
        "zh": "追加记录时，与早先版本相反的两个证据仍可追溯。两份记录的日期不同。\n",
        "en": "Read the proof before filing it. She's described the page, but where's the erratum?\r\n",
        "code": 'def bytes_at(a, start=0):\n    return [hex(n) for n in a[start:start+32]]  # UTF-8\n',
        "json": json.dumps(dict(heading="河谷", actor="index_038", refs=["\n\"\\"]*6,
                         steps=[{"rev":3,"observed":False}]), ensure_ascii=False),
        "nested": json.dumps({"user":json.dumps({"results":["🌔\t 𝟟","../",'"\\\n']*9})}),
        "language": glyphs+" абзац 𠮷テスト, नमस्ते ßδ: ०११६。\n",
        "space": "\t \r\n\u200c\u2028\r░|      ...⾯  门，——\n",
        "escapes": "\"\\"*22+"'/"*7+" "+"\r\t\n\\//",
    }
    for kind, unit in basics.items():
        yield kind+"-short", unit
        yield kind+"-long", unit*384
    for i in range(12):
        yield f"mixed-{i}", "".join(rng.choices(glyphs,k=2448))
        yield f"entries-{i}", "".join(rng.choices(list(basics.values()),k=50))
    for i,term in enumerate([" "*32, "qqqq", "aA", "好好", "🙂", "\\"*4]):
        yield f"long-piece-{i}", term*(20000//len(term))
    yield "large-mixed", "".join(rng.choices(list(basics.values()),k=2400))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources",type=Path)
    root=parser.parse_args().sources
    ranks={base64.b64decode(t):int(i) for t,i in
           (row.split() for row in checked(root/"o200k_base.tiktoken",OPENAI).splitlines())}
    flash=checked(root/"deepseek-v4.json",FLASH)
    import tiktoken, tokenizers
    from tiktoken_ext import openai_public as api
    from unittest.mock import patch
    # Resolve the reference library's table from disk with no network/cache.
    with patch.object(api,"load_tiktoken_bpe",return_value=ranks):
        enc=tiktoken.Encoding(**api.o200k_base())
    hf=tokenizers.Tokenizer.from_str(flash.decode())
    if hasattr(hf,"compile"):
        hf=hf.compile()
    report=dict(seed=SEED,reference=dict(tokenizers=tokenizers.__version__,
          tiktoken=tiktoken.__version__,unicode=unicodedata.unidata_version),
          sources=dict(flash=FLASH,o200k=OPENAI),comparisons={},provider_accepted=None)
    for name,ref in (("codex",lambda s:len(enc.encode_ordinary(s))),
                     ("deepseek",lambda s:len(hf.encode(s).ids))):
        rows=[]
        for tag,body in corpus():
            expected=ref(body)
            n=meter.count(body,name)
            bound=meter.allowance(meter.TARGET,name,15000,n,1)
            safety=bound["uncertainty_tokens"]+bound["framing_tokens"]
            rows.append(dict(sample=tag,digest=sha256(body.encode()).hexdigest(),bytes=len(body.encode()),
                       reference=expected,local=n,difference=n-expected,
                       within_reserve=n+safety>=expected))
        report["comparisons"][name]=dict(rows=rows,exact=sum(x["difference"]==0 for x in rows),
             largest_abs=max(abs(x["difference"]) for x in rows),
             largest_under=max(0,max(-x["difference"] for x in rows)))
    print(json.dumps(report,sort_keys=True,indent=2))
    return int(any(not row["within_reserve"] for s in report["comparisons"].values() for row in s["rows"]))


if __name__=="__main__":
    sys.exit(main())
