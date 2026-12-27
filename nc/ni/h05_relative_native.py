"""Bounded native action catalogs for two held-out text-processing surfaces."""
from contextlib import contextmanager
import inspect
from functools import lru_cache
from pathlib import Path
import sqlite3
import sys
import _sqlite3

import numpy as np

from ps06_particle_belief import digest

SQL_TEXT = {
    "hex":"Return uppercase hexadecimal digits for the UTF-8 bytes.",
    "length":"Count Unicode characters in the text value.",
    "lower":"Change ASCII letters to lowercase.",
    "ltrim":"Remove ASCII spaces from the start of the text.",
    "octet_length":"Count bytes in the text value's UTF-8 encoding.",
    "quote":"Format the value as a SQL literal.",
    "rtrim":"Remove ASCII spaces from the end of the text.",
    "trim":"Remove ASCII spaces from both ends.",
    "typeof":"Report the SQL storage class.",
    "unicode":"Return the code point of the first character.",
    "upper":"Change ASCII letters to uppercase.",
}
PROMPTS = {
    "python-case":"Convert the phrase to lowercase letters.",
    "python-strip":"Remove outside whitespace from this phrase.",
    "python-split":"Return the whitespace-delimited words as a list.",
    "sqlite-case":"Render the text using ASCII lowercase.",
    "sqlite-strip":"Remove spaces from both edges of the value.",
    "sqlite-hex":"Return the uppercase hexadecimal representation of UTF-8.",
    "python-fold":"Apply the current normalization convention to this phrase.",
    "sqlite-length":"Count the size of the string in the current convention.",
}
REVISION_WORDING = {
    "python-fold":("Normalize the input for the active text format.","Provide the normalized form required for the current text workflow."),
    "sqlite-length":("Measure this text value using the active length format.","Return the text size expected by this measurement workflow."),
}
TEXTS=("Straße GRÜN","GROẞE Maße","Été ßß","MÜNCHEN groß","CAFÉ Straße","WoRLD groß")


def sqlite_policy(action,first,second,_,detail):
    if action==sqlite3.SQLITE_SELECT or (action==sqlite3.SQLITE_FUNCTION and second in SQL_TEXT):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


@contextmanager
def runtime():
    db=sqlite3.connect(":memory:")
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        inventory={row[0] for row in db.execute("PRAGMA function_list")
                   if row[0] in SQL_TEXT and row[1:3]==(1,"s") and row[4]==1}
        if inventory!=SQL_TEXT.keys():
            raise ValueError("unsupported SQLite scalar authority inventory")
        catalog={"sqlite":dict(options=[[k,v] for k,v in sorted(SQL_TEXT.items())],
                               sqlite=sqlite3.sqlite_version,
                               binding=digest(Path(getattr(_sqlite3,"__file__",sys.executable)))),
                 "python":dict(options=string_options(),runtime=digest(Path(sys.executable)))}
        db.set_authorizer(sqlite_policy)
        yield db,catalog
    finally:
        db.close()


@lru_cache(maxsize=1)
def string_options():
    sample=""
    choices=[]
    for name in dir(sample):
        if name.startswith("_"):
            continue
        method=getattr(sample,name)
        if not callable(method):
            continue
        try:
            inspect.signature(method).bind()
        except (TypeError,ValueError):
            continue
        words=" ".join((inspect.getdoc(method) or "").split("\n\n")[0].split())
        choices.append([name,words])
    return choices


def fixture(seed,world,task,epoch,heldout):
    rng=np.random.default_rng([seed,world,list(PROMPTS).index(task),epoch,int(heldout)])
    text=TEXTS[int(rng.integers(len(TEXTS)))] + " " + "".join(rng.choice(list("AbCdEf"),3))
    if task.endswith("strip") or task.endswith("split"):
        text="  "+text+" "+str(int(rng.integers(100,999)))+"   "
    prompt=PROMPTS[task]
    if task in REVISION_WORDING:
        prompt=REVISION_WORDING[task][int(heldout)]
    return dict(app=task.split("-")[0],task=task,prompt=prompt,text=text)


def expected(item,variant):
    task,t=item["task"],item["text"]
    ascii_lower=str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ","abcdefghijklmnopqrstuvwxyz")
    return {
        "python-case":lambda:t.lower(),"python-strip":lambda:t.strip(),"python-split":lambda:t.split(),
        "sqlite-case":lambda:t.translate(ascii_lower),"sqlite-strip":lambda:t.strip(" "),
        "sqlite-hex":lambda:t.encode().hex().upper(),
        "python-fold":lambda:t.casefold() if variant else t.lower(),
        "sqlite-length":lambda:len(t.encode()) if variant else len(t),
    }[task]()


def normalize(value):
    return dict(type=type(value).__name__,value=value.hex() if isinstance(value,bytes) else value)


def execute(db,item,choice,index,variant):
    name=choice[0]
    t=item["text"]
    if not isinstance(t,str) or len(t.encode())>128 or "\0" in t:
        raise ValueError("fixture outside local safe input scope")
    try:
        if item["app"]=="sqlite":
            if name not in SQL_TEXT:
                raise ValueError("function outside SQLite text authority")
            result=db.execute(f'SELECT "{name}"(?)',(t,)).fetchone()[0]
        else:
            if name.startswith("_") or name not in {n for n,_ in string_options()}:
                raise ValueError("method outside bounded str catalogue")
            result=getattr(t,name)()
        receipt=normalize(result)
    except (UnicodeError,TypeError,sqlite3.DatabaseError) as error:
        receipt=dict(error=type(error).__name__)
    return dict(index=int(index),name=name,result=receipt,success=receipt==normalize(expected(item,variant)))
