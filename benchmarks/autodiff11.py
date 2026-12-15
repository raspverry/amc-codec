"""Minimal NumPy reverse-mode reference for the shared neural-lifting graph.

This is a CPU smoke-training implementation, not a general tensor framework.
"""
import numpy as np
from amc11_core import laplace_numpy,context_index,CONTEXT_LOG


def unbroadcast(g,shape):
    while g.ndim>len(shape):g=g.sum(axis=0)
    for i,d in enumerate(shape):
        if d==1 and g.shape[i]!=1:g=g.sum(axis=i,keepdims=True)
    return g.reshape(shape)


class T:
    __array_priority__=1000
    def __init__(self,x,edges=()):
        self.x=np.asarray(x)
        self.edges=edges
        self.grad=None
    @property
    def shape(self):return self.x.shape
    def __add__(self,b):
        b=t(b);return T(self.x+b.x,((self,lambda g:unbroadcast(g,self.shape)),(b,lambda g:unbroadcast(g,b.shape))))
    __radd__=__add__
    def __neg__(self):return T(-self.x,((self,lambda g:-g),))
    def __sub__(self,b):return self+-t(b)
    def __rsub__(self,b):return t(b)+-self
    def __mul__(self,b):
        b=t(b);return T(self.x*b.x,((self,lambda g:unbroadcast(g*b.x,self.shape)),(b,lambda g:unbroadcast(g*self.x,b.shape))))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=t(b);return T(self.x/b.x,((self,lambda g:unbroadcast(g/b.x,self.shape)),(b,lambda g:unbroadcast(-g*self.x/(b.x*b.x),b.shape))))
    def __matmul__(self,b):
        b=t(b);return T(self.x@b.x,((self,lambda g:g@b.x.T),(b,lambda g:self.x.T@g)))
    def __getitem__(self,k):
        def pull(g):
            v=np.zeros_like(self.x);v[k]+=g;return v
        return T(self.x[k],((self,pull),))
    def reshape(self,s):return T(self.x.reshape(s),((self,lambda g:g.reshape(self.shape)),))
    def tanh(self):
        r=np.tanh(self.x);return T(r,((self,lambda g:g*(1-r*r)),))
    def exp(self):
        r=np.exp(self.x);return T(r,((self,lambda g:g*r),))
    def sum(self):
        return T(self.x.sum(),((self,lambda g:np.ones_like(self.x)*g),))
    def mean(self):return self.sum()/self.x.size
    def backward(self):
        # topological order, iterative traversal to avoid deep Python recursion
        order=[];seen=set();stack=[(self,False)]
        while stack:
            a,done=stack.pop()
            if done:order.append(a);continue
            if id(a) in seen:continue
            seen.add(id(a));stack.append((a,True))
            stack.extend((p,False) for p,_ in a.edges)
        self.grad=np.ones_like(self.x)
        for a in reversed(order):
            if a.grad is None:continue
            for p,fn in a.edges:
                g=fn(a.grad)
                p.grad=g if p.grad is None else p.grad+g
        return self.grad


def t(x):return x if isinstance(x,T) else T(x)


class ADOps:
    @staticmethod
    def reshape(x,s):return t(x).reshape(s)
    @staticmethod
    def cat(xs,axis):
        xs=[t(x) for x in xs];ax=axis%xs[0].x.ndim;edges=[];i=0
        for x in xs:
            end=i+x.shape[ax];idx=[slice(None)]*x.x.ndim;idx[ax]=slice(i,end)
            edges.append((x,lambda g,k=tuple(idx):g[k]));i=end
        return T(np.concatenate([x.x for x in xs],axis),edges)
    @staticmethod
    def stack(xs,axis):
        xs=[t(x) for x in xs];sh=list(xs[0].shape);sh.insert(axis,1)
        return ADOps.cat(tuple(x.reshape(tuple(sh)) for x in xs),axis)
    @staticmethod
    def tanh(x):return t(x).tanh()
    @staticmethod
    def exp(x):return t(x).exp()
    @staticmethod
    def sum(x):return t(x).sum()
    @staticmethod
    def mean(x):return t(x).mean()
    @staticmethod
    def round_ste(x):
        x=t(x);return T(np.rint(x.x),((x,lambda g:g),))
    @staticmethod
    def context(k,coarse):return T(CONTEXT_LOG[context_index(t(k).x,coarse)][...,None])
    @staticmethod
    def laplace_bits(u,lb):
        u,lb=t(u),t(lb);v,du,db=laplace_numpy(u.x,lb.x)
        return T(v,((u,lambda g:unbroadcast(g*du,u.shape)),(lb,lambda g:unbroadcast(g*db,lb.shape))))
