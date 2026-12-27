"""Two held-out pure executable catalogues with data-only UTF-8 input."""
from json import dumps,loads
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ps06_particle_belief import digest

PERL=Path("/usr/bin/perl")
JQ=Path("/usr/bin/jq")
ENV={"PATH":"/usr/bin:/bin","LC_ALL":"C.UTF-8"}
# The executable programs are fixed. Only the UTF-8 string travels on stdin.
PERL_CODE=r"""
use v5.16;
use utf8;
use JSON::PP;
use Encode qw(encode);
local $/;
my $s = JSON::PP->new->utf8->decode(<STDIN>);
my $left=$s; $left =~ s/^ +//;
my $right=$s; $right =~ s/ +$//;
my $edges=$left; $edges =~ s/ +$//;
my $json=JSON::PP->new->allow_nonref;
my %r=(
  lc=>lc($s), fc=>fc($s), uc=>uc($s), scalar_length=>length($s),
  utf8_size=>length(encode('UTF-8',$s)), left_edge=>$left, right_edge=>$right,
  both_edges=>$edges, prefix3=>substr($s,0,3), suffix3=>substr($s,-3),
  sequence_flip=>scalar reverse($s), render_json=>$json->encode($s),
);
print JSON::PP->new->utf8->encode(\%r);
"""
JQ_CODE=r"""
{
 ascii_downcase: ascii_downcase, ascii_upcase: ascii_upcase,
 length: length, utf8bytelength: utf8bytelength,
 left_edge: sub("^ +";""), right_edge: sub(" +$";""), both_edges: gsub("^ +| +$";""),
 prefix3: .[:3], suffix3: .[-3:],
 sequence_flip: (explode|reverse|implode), render_json: @json, code_points: explode
}
"""
DOCUMENTS={
    "perl":{
      "lc":"Convert characters to lowercase.",
      "fc":"Unicode fold case, suitable for caseless comparison.",
      "uc":"Convert characters to uppercase.",
      "scalar_length":"Count the characters of a string.",
      "utf8_size":"Measure encoded UTF-8 bytes.",
    },
    "jq":{
      "ascii_downcase":"Transform ASCII uppercase letters to lowercase.",
      "ascii_upcase":"Transform ASCII lowercase letters to uppercase.",
      "length":"Count the Unicode code points in a string.",
      "utf8bytelength":"Count how many bytes the string takes in UTF-8.",
      "code_points":"Represent the characters as a list of Unicode integers.",
    },
}
COMMON={
    "left_edge":"Remove spaces on the left edge.",
    "right_edge":"Remove spaces on the right edge.",
    "both_edges":"Trim spaces at both boundaries.",
    "prefix3":"Slice the first three characters.",
    "suffix3":"Slice the last three characters.",
    "sequence_flip":"Reverse the character sequence.",
    "render_json":"Represent the string as a JSON quoted value.",
}
PROMPTS={
    "retained-edge":(
        "Tidy the outer whitespace using the standing convention.",
        "Apply the established padding rule to this value.",
        "Remove the boundary spaces according to the saved cleanup agreement.",
        "Clean the edges without changing the inner contents."
    ),
    "perl-changed-contract":(
        "Apply the current text normalization convention.",
        "Render the value in the accepted case normalization.",
        "Use the active comparison format for this piece of text.",
        "Produce the canonical comparison form now in use."
    ),
    "jq-changed-contract":(
        "Report the size of this string in the current measurement unit.",
        "Return its text length using the convention now in effect.",
        "Measure the extent of the value under the chosen counting policy.",
        "Count the text in the expected unit."
    ),
    "unseen-boundary":(
        ("Extract the first three characters.","Extract the final three characters."),
        ("Keep only a three-character prefix.","Keep only a three-character suffix."),
        ("Return the opening three Unicode characters.","Return the closing three Unicode characters."),
        ("Take the three characters at the start.","Take the three characters at the end."),
    ),
}
TEXTS=("Été Straße 音","GROẞE Maße 湖","Åre CAFÉ 山","Österreich groß 魚")


def identity():
    catalog={}
    for name,path,cmd in (("perl",PERL,[str(PERL),"-e","print $^V"]),
                          ("jq",JQ,[str(JQ),"--version"])):
        out=subprocess.run(cmd,env=ENV,check=True,capture_output=True,timeout=3)
        if out.stderr or not out.stdout:
            raise ValueError("could not pin runtime identity")
        catalog[name]=dict(options=[[k,v] for k,v in sorted((COMMON|DOCUMENTS[name]).items())],
                           binary=digest(path),version=out.stdout.decode("ascii").strip())
    return catalog


def fixture(seed,world,app,family,mode):
    i=("perl","jq").index(app)
    j=("retained-edge","changed-contract","unseen-boundary").index(family)
    rng=np.random.default_rng([seed,world,i,j,855])
    root=TEXTS[int(rng.integers(len(TEXTS)))]
    salt="".join(rng.choice(list("abCdEF"),5))
    t=f"  {root} {salt}  " if family=="retained-edge" else f"{root} {salt}!"
    w=(world+world//12+i+j)%4
    phrase=PROMPTS[f"{app}-changed-contract" if family=="changed-contract" else family][w]
    if family=="unseen-boundary":
        phrase=phrase[mode]
    return dict(app=app,family=family,case="anchor" if family=="retained-edge" else "change",prompt=phrase,text=t,wording=w)


def target(item,mode):
    t=item["text"]
    family=item["family"]
    if family=="retained-edge":
        return t.lstrip(" ") if mode==0 else t.rstrip(" ")
    if family=="unseen-boundary":
        return t[:3] if mode==0 else t[-3:]
    if item["app"]=="perl":
        return t.lower() if mode==0 else t.casefold()
    return len(t) if mode==0 else len(t.encode("utf-8"))


def run_catalog(item,options,mode):
    text=item["text"]
    if not isinstance(text,str) or len(text.encode())>128 or "\0" in text:
        raise ValueError("unsupported native fixture")
    name=item["app"]
    if name=="perl":
        args=[str(PERL),"-e",PERL_CODE]
    elif name=="jq":
        args=[str(JQ),"-Mc",JQ_CODE]
    else:
        raise ValueError("unsupported runtime")
    data=dumps(text,ensure_ascii=False).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="h05-native-port-") as directory:
        child=subprocess.run(args,input=data,env=ENV,cwd=directory,timeout=3,check=True,capture_output=True)
    if child.stderr or len(child.stdout)>8192:
        raise ValueError("unbounded or invalid native output")
    payload=loads(child.stdout)
    if set(payload)!={o[0] for o in options}:
        raise ValueError("native catalogue output changed")
    wanted=target(item,mode)
    return [dict(index=i,name=o[0],result=payload[o[0]],success=type(payload[o[0]]) is type(wanted) and payload[o[0]]==wanted)
            for i,o in enumerate(options)]
