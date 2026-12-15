"""Pinned AV01 inference assets. Importing this module never contacts a network.

The operator can separately run python -m n01.av_assets DIRECTORY. Only fixed
public model files are fetched. No remote Python modules or custom ops.
"""
from hashlib import file_digest
from pathlib import Path
import os
from tempfile import NamedTemporaryFile


DINO = "facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/"
BEATS = ("WeiChihChen/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2/resolve/"
         "172e4071a2912392d9151c70750b9a12f55fc54e/")
ASR = ("csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en/resolve/"
       "8e40c43232a1c5c66c82111efc5820d3accca11b/")
SECOND = ("csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14/resolve/"
          "def027084691107096b5ebba69785756d63de6c5/")
RELEASE = {
    "dino/config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "dino/model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    "as2/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt":
        "e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c",
    "labels.csv": "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
    "silero/silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "sform/decoder.int8.onnx": "f3cca9f77bb9d93c8fcbfb63ae617b6b1ee96818df3aa3b151c40658fe38594f",
    "sform/encoder.int8.onnx": "81a70226a8934e6ed92aa1d4fc486b428b5398e2f2619ed4897b7294cab90e9a",
    "sform/tokens.txt": "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6",
    "review/model.int8.onnx": "f36a0433bcf096bd6d6f11b80a3ac8bed110bdca632fe0d731df8d1a84475945",
    "review/tokens.txt": "59aba8873a2ed1e122c25fee421e25f283b63290efbde85c1f01a853d83cb6e6",
}
VISION = "dinov2-s14/ae1e99fc/rgb-1"
SOUND = "beats-as2/e5815275/fbank-1"
VOICE = "silero/f6f4407b/paraformer-stream-zh-en/81a70226-f3cca9f7"
REVIEW = "paraformer-zh-offline/f36a0433"
RATE = 16000


def origin(key):
    if key=="labels.csv":
        return ("https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/"
                "master/metadata/class_labels_indices.csv")
    if key.startswith("silero/"):
        return ("https://raw.githubusercontent.com/snakers4/silero-vad/"
                "446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4/src/silero_vad/data/silero_vad.onnx")
    family,name = key.split("/")
    return "https://huggingface.co/"+{"dino":DINO,"as2":BEATS,"sform":ASR,"review":SECOND}[family]+name


def verified(path,key):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>400_000_000:
        raise ValueError("missing or invalid AV01 asset "+key)
    with path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=RELEASE[key]:
            raise ValueError("unexpected AV01 asset "+key)
    return path


def files(directory,family):
    return {Path(key).name:verified(Path(directory)/key,key)
            for key in RELEASE if key.split("/")[0] in family}


def install(directory):
    from urllib.request import urlopen
    for key in RELEASE:
        target = Path(directory)/key
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            with urlopen(origin(key),timeout=90) as src, NamedTemporaryFile(dir=target.parent) as temp:
                while block:=src.read(1024*1024):
                    temp.write(block)
                    if temp.tell()>400_000_000:
                        raise ValueError("oversized response")
                temp.flush()
                verified(Path(temp.name),key)
                os.link(temp.name,target)
        verified(target,key)
        print(key,"verified",flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    install(parser.parse_args().directory)
