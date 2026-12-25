import packaging.ranges, packaging.licenses,doctest
from packaging.specifiers import SpecifierSet,Specifier
from packaging.version import Version
for m in [packaging.ranges,packaging.licenses]:
    print(doctest.testmod(m,extraglobs=dict(SpecifierSet=SpecifierSet,Specifier=Specifier,Version=Version)))
