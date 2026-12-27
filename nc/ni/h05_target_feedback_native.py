"""Lazy allowlisted native dispatch for real target-workflow practice."""
from json import dumps,loads
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import h05_unseen_runtime_native as old

PERL=r"""
use v5.16;
use utf8;
use JSON::PP;
use Encode qw(encode);
local $/;
my $packet=JSON::PP->new->utf8->decode(<STDIN>);
my $s=$packet->{text};
my %dispatch=(
 lc=>sub {lc($s)}, fc=>sub {fc($s)}, uc=>sub {uc($s)}, scalar_length=>sub {length($s)},
 utf8_size=>sub {length(encode('UTF-8',$s))},
 left_edge=>sub {my $t=$s; $t =~ s/^ +//; $t},
 right_edge=>sub {my $t=$s; $t =~ s/ +$//; $t},
 both_edges=>sub {my $t=$s; $t =~ s/^ +//; $t =~ s/ +$//; $t},
 prefix3=>sub {substr($s,0,3)}, suffix3=>sub {substr($s,-3)},
 sequence_flip=>sub {scalar reverse($s)},
 render_json=>sub {JSON::PP->new->allow_nonref->encode($s)},
);
my @out;
for my $name (@{$packet->{operations}}){
  die 'operation not permitted' unless exists $dispatch{$name};
  push @out,{name=>$name,result=>$dispatch{$name}->()};
}
print JSON::PP->new->utf8->encode(\@out);
"""
JQ=r"""
def controlled($action):
   if $action=="ascii_downcase" then ascii_downcase
   elif $action=="ascii_upcase" then ascii_upcase
   elif $action=="length" then length
   elif $action=="utf8bytelength" then utf8bytelength
   elif $action=="left_edge" then sub("^ +";"")
   elif $action=="right_edge" then sub(" +$";"")
   elif $action=="both_edges" then gsub("^ +| +$";"")
   elif $action=="prefix3" then .[:3]
   elif $action=="suffix3" then .[-3:]
   elif $action=="sequence_flip" then (explode|reverse|implode)
   elif $action=="render_json" then @json
   elif $action=="code_points" then explode
   else error("operation not permitted") end;
.text as $value | [.operations[] | . as $action | {name:$action,result:($value|controlled($action))}]
"""
PRACTICE={
    "reverse-contract":("Apply the active normalization profile.", "Measure using the currently required unit."),
    "new-excerpt":("Provide the preview excerpt required by this display profile.",
                   "Choose the reserved three-character preview segment."),
}
EVALUATE={
    "reverse-contract":("Use the updated case convention for this value.", "Give the text size expected by the active definition."),
    "new-excerpt":("Show the three characters requested by the active excerpt convention.",
                   "Return the short text display under the current excerpt rule."),
}


def fixture(seed,world,backend,work,step,heldout):
    app=("perl","jq").index(backend)
    role=("reverse-contract","new-excerpt").index(work)
    rng=np.random.default_rng([seed,world,app,role,step,int(heldout),1859])
    word=old.TEXTS[int(rng.integers(len(old.TEXTS)))]
    salt="".join(rng.choice(list("AbCdEfxyz"),8))
    return dict(app=backend,case="change",work=work,prompt=(EVALUATE if heldout else PRACTICE)[work][app],
                text=f"{word} {salt}!",step=step,heldout=heldout)


def expectation(item,variant):
    if item["work"]=="new-excerpt":
        return item["text"][:3] if variant==0 else item["text"][-3:]
    return old.target(dict(item,family="changed-contract"),variant)


def selected(item,options,indices,mode):
    """Run exactly the explicitly planned operation list in one native process."""
    if len(indices)!=len(set(indices)) or not 1<=len(indices)<=len(options):
        raise ValueError("duplicate or out-of-bounds target operations")
    text=item["text"]
    if not isinstance(text,str) or len(text.encode())>128 or "\0" in text:
        raise ValueError("unsupported text fixture")
    names=[options[i][0] for i in indices]
    backend=item["app"]
    if backend=="perl":
        args=[str(old.PERL),"-e",PERL]
    elif backend=="jq":
        args=[str(old.JQ),"-Mc",JQ]
    else:
        raise ValueError("unsupported target runtime")
    payload=dumps(dict(text=text,operations=names),ensure_ascii=False).encode()
    with tempfile.TemporaryDirectory(prefix="h05-practice-") as cwd:
        child=subprocess.run(args,input=payload,cwd=cwd,env=old.ENV,capture_output=True,timeout=3,check=True)
    if child.stderr or len(child.stdout)>8192:
        raise ValueError("native target process returned invalid data")
    responses=loads(child.stdout)
    if [r["name"] for r in responses]!=names:
        raise ValueError("native execution order changed")
    expected=expectation(item,mode)
    return [dict(index=i,**r,success=type(r["result"]) is type(expected) and r["result"]==expected)
            for i,r in zip(indices,responses,strict=True)]
