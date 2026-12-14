"""A foreground reader can change without retraining the semantic worker."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from . import duplex_run, rival_fit, rivals, texture
from .backbone import file_id


class Reader:
    """Route retrieval to the comparison model, retain the original value space."""

    def __init__(self, decoder, selector):
        if (decoder.c != selector.c or selector.training or decoder.training or
                any(p.requires_grad for net in (selector,decoder) for p in net.parameters())):
            raise ValueError("two frozen components with identical state dimensions required")
        self.decoder = decoder
        self.selector = selector
        self.c = decoder.c
        self.memory = decoder.memory
        self.word = decoder.word
        self.predict = decoder.predict
        self.policy = decoder.policy
        self.questions = decoder.questions
        self.values = decoder.values
        self.unpack = decoder.unpack

    def __call__(self, state, query):
        return self.selector(self.decoder,state,query)


def attach(models, selector, mode, stamp):
    if mode not in ("short","mixed","surface") or len(stamp)!=64:
        raise ValueError("unrecognized feature map or revision")
    stream = texture.WithTexture(models.stream,mode)
    stream.decoder = Reader(stream.decoder,selector)
    contract = sha256(json.dumps([models.contract,mode,stamp,file_id(__file__),
                                  file_id(texture.__file__),file_id(rivals.__file__)]).encode()).hexdigest()
    return replace(models,stream=stream,contract=contract)


def run(args):
    stamp = file_id(args.selector)

    def prepare(models):
        selector, settings = rival_fit.weights(models.stream,args.selector)
        if settings.get("scan") or stamp!=file_id(args.selector):
            raise ValueError("expected one fixed comparison network")
        return attach(models,selector,settings.get("surface"),stamp)

    report = duplex_run.run(args,prepare=prepare)
    report["selection"] = dict(program=file_id(__file__),weights=stamp,network=file_id(rivals.__file__),
                               surface=file_id(texture.__file__),loader=file_id(rival_fit.__file__))
    return report


if __name__=="__main__":
    cli = duplex_run.parser()
    cli.add_argument("--selector",type=Path,required=True)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
