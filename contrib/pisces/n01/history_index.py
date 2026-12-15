"""Copy-on-write pages for the in-memory projection of one chronology.

Storage and the order of evidence stay in the journal. Only immutable views
are shared with concurrent readers, older queries and hypothetical branches.
"""
from collections.abc import Mapping,Sequence
from itertools import chain
from operator import index


PAGE = 128
WIDTH = 64
EMPTY = (None,)*WIDTH


class Pages(Sequence):
    __slots__ = ("_pages","_tail")

    def __init__(self,pages=(),tail=()):
        self._pages,self._tail = pages,tail

    def extended(self,item):
        end = self._tail+(item,)
        if len(end)==PAGE:
            return Pages(self._pages+(end,))
        return Pages(self._pages,end)

    def __len__(self):
        return len(self._pages)*PAGE+len(self._tail)

    def __iter__(self):
        return chain(chain.from_iterable(self._pages),self._tail)

    def __reversed__(self):
        yield from reversed(self._tail)
        for page in reversed(self._pages):
            yield from reversed(page)

    def __getitem__(self,i):
        if isinstance(i,slice):
            return tuple(self[j] for j in range(*i.indices(len(self))))
        n = index(i)
        if n<0:
            n += len(self)
        if n<0 or n>=len(self):
            raise IndexError(i)
        k,j = divmod(n,PAGE)
        return (self._tail if k==len(self._pages) else self._pages[k])[j]

    def __eq__(self,other):
        if not isinstance(other,(Pages,tuple)):
            return NotImplemented
        return self is other or len(self)==len(other) and all(x==y for x,y in zip(self,other))

    def __hash__(self):
        return hash(tuple(self))


class Index(Mapping):
    """Two small branches and a bucket per write; keys iterate in event order."""
    __slots__ = ("_root","_keys")

    def __init__(self,root=EMPTY,keys=None):
        self._root = root
        self._keys = Pages() if keys is None else keys

    def __getitem__(self,key):
        bits = hash(key)
        node = self._root[bits&63]
        if node is None:
            raise KeyError(key)
        leaf = node[(bits>>6)&63]
        if leaf is None:
            raise KeyError(key)
        return leaf[key]

    def __len__(self):
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)

    def __reversed__(self):
        return reversed(self._keys)

    def assigned(self,key,value):
        bits = hash(key)
        i,j = bits&63,(bits>>6)&63
        node = self._root[i] or EMPTY
        leaf = node[j]
        keys = self._keys
        if leaf is None or key not in leaf:
            keys = keys.extended(key)
        fresh = {key:value} if leaf is None else {**leaf,key:value}
        branch = node[:j]+(fresh,)+node[j+1:]
        return Index(self._root[:i]+(branch,)+self._root[i+1:],keys)

    def copy(self):
        return dict(self.items())

    def __reduce__(self):
        # Python salts string hashes per interpreter. Rebuild buckets on load.
        return from_entries,(tuple(self.items()),)


def from_entries(entries):
    result = Index()
    for key,value in entries:
        result = result.assigned(key,value)
    return result
