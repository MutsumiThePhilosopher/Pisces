from evaluate import *
m=load('pre',101)
i,v,q=cases(8104,4,1)
s=m.encode(features(i[:1],v[:1]))
h=features(q[:1,:1])
print('before',cost())
m.answer(s,h)
print('after',cost())
