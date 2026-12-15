"""Value filter v01. Rational arithmetic and no third-party dependencies.
One common scenario precedes all evaluations. Loss is never aggregated across people.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

def q(x):
    return F(str(x)) if isinstance(x,float) else F(x)

def gap(z, aspiration, span, direction=1):
    """direction +1 means higher is better and -1 means lower is better."""
    if direction not in (1,-1) or span<=0: raise ValueError('Bad direction or scale')
    return max(F(0),direction*(q(aspiration)-q(z))/q(span))

def evaluate_gaps(gaps, weights, budget, hard=True, baseline=None, tolerance=None):
    """One preference specification. Optional relative test uses the SAME weights."""
    weights = tuple(map(q,weights))
    if len(gaps)!=len(weights) or min(weights)<0 or sum(weights)!=1 or min(gaps)<0:
        raise ValueError("Need a nonnegative gap per weight and weights summing to one")
    if budget<0: raise ValueError("Negative budget")
    def loss(g):
        if len(g)!=len(weights) or min(g)<0: raise ValueError("Inconsistent baseline")
        return sum(w*q(z) for w,z in zip(weights,g))
    L=loss(gaps)
    delta=None if baseline is None else L-loss(baseline)
    if tolerance is not None and delta is None: raise ValueError("Need baseline")
    return L,delta,bool(hard and L<=q(budget) and (tolerance is None or delta<=q(tolerance)))

@dataclass(frozen=True)
class State:
    T: int=20                      # untreated days left
    alpha: F=F(1)                  # benefit delay multiplier
    eta: F=F(1)                    # efficacy at full coverage
    gamma: F=F(1)                  # independently actionable share
    def __post_init__(self):
        for k in ('alpha','eta','gamma'): object.__setattr__(self,k,q(getattr(self,k)))
        if self.T<0 or self.alpha<0 or not 0<=self.eta<=1 or not 0<=self.gamma<=1:
            raise ValueError("Outside the impact model")

class Policy(NamedTuple):
    name: str
    d: int
    r: F
    c: F

def mixed(d):
    if not 0<=d<=76 or int(d)!=d: raise ValueError("Whole extra days 0 to 76")
    return Policy('M'+str(d),d,F(7,4),F(1,10))

C=Policy('C',0,F(1),F(0))
A=Policy('A',0,F(5,2),F(1,5))
R=Policy('R',76,F(1),F(0))
MENU=(C,A,R,mixed(20))
FAMILY=tuple(mixed(d) for d in range(77))
GRID=tuple(State(*v) for v in product((10,20,40,60),(F(1,2),1,F(3,2)),(F(4,5),1),(0,1)))

def outcomes(p,s):
    m=min(F(1),p.r*(s.T+p.d)/100)
    B=p.c+s.alpha*p.d/100
    H=1-s.eta*(s.gamma*m+(1-s.gamma)*int(m==1))
    return m,B,H

@dataclass(frozen=True)
class Filter:
    w: F
    tau: F=F(7,20)
    cap: int=76
    tol: object=None
    def __post_init__(self):
        if not 0<=q(self.w)<=1 or self.cap<0 or self.tau<0: raise ValueError('Invalid filter')
    def apply(self,p,s):
        w=q(self.w)
        return evaluate_gaps(outcomes(p,s)[1:],(1-w,w),self.tau,p.d<=self.cap,
                             outcomes(C,s)[1:],self.tol)
PAIR=(Filter(F(1,4)),Filter(F(3,4)))
WIDE=(Filter(F(3,20)),Filter(F(17,20))) # extreme weights suffice when other standards equal

def choices(policies,s,actor):
    allowed={p.name:L for p in policies for L,delta,ok in [actor.apply(p,s)] if ok}
    return set(allowed),{n for n,L in allowed.items() if L==min(allowed.values())}

def joint_choices(policies,s,actors=PAIR):
    if not actors: raise ValueError('No represented actors')
    sets=[choices(policies,s,a) for a in actors]
    return tuple(set.intersection(*(pair[i] for pair in sets)) for i in (0,1))

def days(s,actors=PAIR):
    if not actors: raise ValueError('No represented actors')
    return [p.d for p in FAMILY if all(a.apply(p,s)[2] for a in actors)]

def ranges(numbers):
    intervals=[]
    for n in sorted(set(numbers)):
        if not intervals or n>intervals[-1][1]+1: intervals.append([n,n])
        else: intervals[-1][1]=n
    return ' / '.join(str(a) if a==b else f'{a}-{b}' for a,b in intervals) or 'none'

def passing_weights(p,s,tau=F(7,20)):
    """Closed interval for the absolute loss test, before any hard or relative test."""
    m,B,H=outcomes(p,s)
    if H==B: return (F(0),F(1)) if B<=tau else None
    cut=(q(tau)-B)/(H-B)
    lo,hi=(F(0),min(F(1),cut)) if H>B else (max(F(0),cut),F(1))
    return (lo,hi) if lo<=hi else None

def interval_days(s,actors=PAIR):
    """Independent exact inversion. Clip both branches against every inequality.
    Result can be disconnected at signoff, so solve the two branches separately.
    """
    if not actors: raise ValueError('No represented actors')
    import math
    signoff=math.ceil(F(400,7)-s.T)
    out=[]
    for lo,hi,H0,k in ((0,min(signoff-1,76),1-s.eta*s.gamma*F(7,400)*s.T,s.eta*s.gamma*F(7,400)),
                       (max(0,signoff),76,1-s.eta,F(0))):
        if hi<lo: continue
        for a in actors:
            w=q(a.w)
            A=(1-w)*F(1,10)+w*H0
            slope=(1-w)*s.alpha/100-w*k
            allowed=q(a.tau)
            if a.tol is not None: allowed=min(allowed,w*outcomes(C,s)[2]+q(a.tol))
            hi=min(a.cap,hi)
            if slope>0: hi=min(hi,math.floor((allowed-A)/slope))
            elif slope<0: lo=max(lo,math.ceil((allowed-A)/slope))
            elif A>allowed: hi=-1
        out.extend(range(lo,hi+1))
    return out

def profile_coverage(joint_by_profile, weights=None, protected_ok=True):
    """Equations 16–17. Rows are value profiles, columns are matched conditions.
    Pass protected_ok=False when ANY binding across-state requirement fails.
    None indicates that a required safeguard is unmeasured.
    """
    matrix=[tuple(row) for row in joint_by_profile]
    if not matrix or not matrix[0]: raise ValueError('No cases')
    n=len(matrix[0])
    if any(len(row)!=n or any(v not in (0,1) for v in row) for row in matrix):
        raise ValueError('A complete rectangular matrix of joint indicators is required')
    if weights is None: weights=(F(1,n),)*n
    w=tuple(map(q,weights))
    if len(w)!=n or min(w)<0 or sum(w)!=1: raise ValueError('Check design weights')
    same=sum(x*min(col) for x,col in zip(w,zip(*matrix)))
    least=min(sum(x*y for x,y in zip(w,row)) for row in matrix)
    return same,least,protected_ok

def robust_under_all(coverage, quota):
    same,least,ok=coverage
    if not 0<=quota<=1: raise ValueError('Invalid quota')
    if ok is None: return None
    return bool(ok and same>=q(quota))
