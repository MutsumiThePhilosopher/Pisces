import sys
sys.path.insert(0,'../behavior')
from source import *
def literals():
    funcs,meta=groups('numpy')
    for path,n,examples in funcs:
        for src,want in examples:
            try:
                a=ast.parse(src,mode='eval').body
                if not isinstance(a,ast.Call) or not a.args or ast.unparse(a.func)!='np.'+n.name:continue
                arg=ast.literal_eval(a.args[0])
                if type(arg) not in [list,tuple] or not 2<=len(arg)<=16 or not all(type(t) in [float,int] and abs(t)<=50 for t in arg):continue
            except (SyntaxError,ValueError,TypeError):continue
            yield n.name,path,n,src,want,tuple(arg),len(a.args)==1 and not a.keywords
if __name__=='__main__':
    a=list(literals());print(len(a),len(set(v[5] for v in a)))
    print(Counter(v[0] for v in a if v[6]))
    print(time.process_time(),resource.getrusage(0).ru_maxrss)
