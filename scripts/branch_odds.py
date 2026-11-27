"""Exact conditional-odds interventions on a ranked binary vocabulary tree."""

from itertools import combinations

import numpy as np
from scipy.special import expit


LIMIT = 3.
COUNT = 32
ZERO = 1e-12


class Tree:
    def __init__(self,scores):
        n = len(scores)
        if n<2 or n&(n-1):
            raise ValueError("Vocabulary must have a power-of-two size")
        self.n = n
        heap = np.empty(2*n,dtype=np.float64)
        heap[n:] = scores
        start = n//2
        while start:
            stop = 2*start
            heap[start:stop] = np.logaddexp(heap[stop:2*stop:2],heap[stop+1:2*stop:2])
            start //= 2
        self.odds = heap[2::2]-heap[3::2]
        self.lp = heap[n:]-heap[1]
        self.p = np.exp(self.lp)
        self.mass = np.exp(heap[1:n]-heap[1])
        self.left = np.exp(heap[2::2]-heap[1])
        self.right = np.exp(heap[3::2]-heap[1])
        self.log_left = heap[2::2]-heap[1:n]
        self.log_right = heap[3::2]-heap[1:n]

    def against(self,other):
        return self.left*(self.log_left-other.log_left)+self.right*(self.log_right-other.log_right)

    def against_odds(self,z):
        return (self.left*(self.log_left+np.logaddexp(0.,-z))+
                self.right*(self.log_right+np.logaddexp(0.,z)))


def largest(x,k):
    """Return sorted zero-based internal-node offsets, with ties broken by heap index."""
    cutoff = np.partition(x,len(x)-k)[len(x)-k]
    above = np.flatnonzero(x>cutoff)
    same = np.flatnonzero(x==cutoff)
    return np.sort(np.concatenate((above,same[:k-len(above)])))


def intervals(i,n):
    heap = i+1
    level = np.floor(np.log2(heap)).astype(np.int64)
    width = n>>level
    lo = (heap-(1<<level))*width
    return lo,lo+width//2,lo+width


def leaves(lp,i,s,z):
    lo,mid,hi = intervals(i,len(lp))
    left = np.logaddexp(0.,-s)-np.logaddexp(0.,-z)
    right = np.logaddexp(0.,s)-np.logaddexp(0.,z)
    boundary = np.zeros(len(lp)+1)
    for positions,change in ((lo,left),(mid,right-left),(hi,-right)):
        np.add.at(boundary,positions,change)
    return lp+np.cumsum(boundary[:-1])


def actual_metrics(lp,true_lp,order,label):
    # Restore original token number for all argmax ties.
    model = np.empty_like(lp)
    model[order] = lp
    q = np.exp(true_lp)
    kl = float(q@(true_lp-lp))
    if abs(np.exp(lp).sum()-1)>5e-11:
        raise ValueError("Vocabulary readout lost normalization")
    return dict(kl=kl,nll=float(-model[label]),top=int(model.argmax()))


def drift(b,s):
    delta = s-b
    return np.where(np.abs(delta)>ZERO,delta,0.)


def clipped(b,d,u):
    end = b+LIMIT*d
    return np.clip(u,np.minimum(b,end),np.maximum(b,end))


def categories(i,mass,d,n):
    height = int(np.log2(n))-np.floor(np.log2(i+1)).astype(int)
    h = np.searchsorted([1,2,5,10],height)
    m = np.searchsorted([.01,.1],mass,side="right")
    return 6*h+2*m+(d>0)


def calibrate(b,d,q_left,q_right,cat,groups):
    coefficients = np.ones(groups)
    residuals = []
    for g in range(groups):
        at = cat==g
        B,D,L,R = b[at],d[at],q_left[at],q_right[at]
        if not np.any(D):
            residuals.append(0.)
            continue
        def gradient(a):
            return float(D@((L+R)*expit(B+a*D)-L))
        if gradient(0.)>=0.:
            a = 0.
        elif gradient(LIMIT)<=0.:
            a = LIMIT
        else:
            lo,hi = 0.,LIMIT
            for _ in range(48):
                mid = (lo+hi)/2
                if gradient(mid)>0.:
                    hi = mid
                else:
                    lo = mid
            a = (lo+hi)/2
        value = gradient(a)
        violation = max(0.,-value) if a==0. else max(0.,value) if a==LIMIT else abs(value)
        residuals.append(violation)
        coefficients[g] = a
    return coefficients,max(residuals)


def toy_check():
    rng = np.random.default_rng(20501)
    maxerr = 0.
    cases = 0
    for n in (4,8,16):
        for _ in range(8):
            b,s,u = [Tree(a) for a in rng.normal(size=(3,n))]
            optimum = clipped(b.odds,drift(b.odds,s.odds),u.odds)
            losses = u.against(s)
            gain = losses-u.against_odds(optimum)
            for k in (1,2,3):
                ix = largest(gain,k)
                answer = losses.sum()-gain[ix].sum()
                best = np.inf
                for nodes in combinations(range(n-1),k):
                    at = np.asarray(nodes)
                    # Rebuild by multiplying child probabilities along every root-to-leaf path.
                    target = s.odds.copy()
                    target[at] = optimum[at]
                    word = np.ones(1)
                    start = 1
                    while start<n:
                        left = expit(target[start-1:2*start-1])
                        word = np.column_stack((word*left,word*(1-left))).ravel()
                        start *= 2
                    best = min(best,float(u.p@(u.lp-np.log(word))))
                made = leaves(s.lp,ix,s.odds[ix],optimum[ix])
                maxerr = max(maxerr,abs(best-answer),abs(float(u.p@(u.lp-made))-answer))
                cases += 1
    if maxerr>1e-11:
        raise ValueError(f"Exhaustive vocabulary test failed: {maxerr}")
    return dict(cases=cases,max_error=maxerr)
