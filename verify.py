#!/usr/bin/env python3
"""Exact finite checks for uniform Heisenberg exchange with bounded fields.
The full-rank dimer, fourth-order and moment tests are adapted from the
preceding local period-one reduction. Requires SymPy.
Run with OMP_NUM_THREADS=1 python3 -B verify.py. No network or data files.
Set CHECK_K4=1 for the extra, slower 270401-site scale calculation.
These checks do not certify the analytic estimates or complexity reduction.
"""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import itertools as it
import sympy as s

if not __debug__:
    raise RuntimeError("Run without -O so that all assertions execute.")
X, Y, Z = (s.Matrix([[0, 1], [1, 0]]), s.Matrix([[0, -s.I], [s.I, 0]]),
           s.diag(1, -1))
axes = (X, Y, Z)
I = s.eye(2)
kron = s.kronecker_product


def equal(a, b):
    assert a.shape == b.shape
    for e in a - b:
        assert s.expand(e) == 0, s.simplify(e)


def dimer():
    h = 3*kron(Y, Y) + kron(Z, Z)/2 - 2*(kron(I, Z)+kron(Z, I))
    ground = s.Matrix([3, 0, 0, 1])/s.sqrt(10)
    P = ground*ground.H
    D = h + s.Rational(9, 2)*s.eye(4)
    assert D.eigenvals() == {0: 1, 1: 1, 7: 1, 10: 1}
    equal(D*P, s.zeros(4))
    R = (D+P).inv()-P
    left = s.Matrix.hstack(*(kron(a, I)*ground for a in axes))
    right = s.Matrix.hstack(*(kron(I, b)*ground for b in axes))
    expected = s.diag(-s.Rational(3,35), -s.Rational(27,35), s.Rational(9,250))
    equal((left.H*R*right).applyfunc(s.re), expected)
    equal(ground.H*left, s.Matrix([[0, 0, s.Rational(4,5)]]))
    equal(ground.H*right, ground.H*left)
    assert expected.det() > 0
    print("PASS  dimer spectrum, magnetization and all nine response entries")


def schur_series(D, V, W, dim):
    """Invert the high block as a formal power series, to degree two.
    Columns are ordered with the auxiliary vacuum first.
    """
    R = D[dim:, dim:].inv()
    G = [R]
    H = [D, V, W]
    for k in (1, 2):
        G.append(-R*sum((H[j][dim:, dim:]*G[k-j] for j in range(1,k+1)),
                        s.zeros(R.rows)))
    result = []
    for k in range(1, 5):
        S = H[k][:dim, :dim] if k < 3 else s.zeros(dim)
        for i, j in it.product((1,2),repeat=2):
            if 0 <= k-i-j <= 2:
                S -= H[i][:dim, dim:]*G[k-i-j]*H[j][dim:, :dim]
        result.append(S.applyfunc(s.expand))
    return result


def make_system(edges):
    """Explicit matrices for one or two consecutive fourth-order gadgets.
    The tensor order puts all ancillas before the old sites.
    """
    m = len(edges)
    n = 3*m+1
    def op(i, p):
        return kron(s.eye(2**i), p, s.eye(2**(n-1-i)))
    D, V, W = (s.zeros(2**n) for _ in range(3))
    for j, (a,b,c,d,e) in enumerate(edges):
        i = 2*j
        l = 2*m+j
        N = op(i,(I-Z)/2)
        M = op(i+1,(I-Z)/2)
        D += N+M+2*N*M
        V += (a*op(l,X)*op(i,X) + b*op(l,Y)*op(i,Y)
              + d*op(l+1,X)*op(i+1,X) + e*op(l+1,Y)*op(i+1,Y))
        W += (c*op(i,X)*op(i+1,X) + (a*a+b*b+d*d+e*e)*s.eye(2**n)
              - 2*a*b*op(l,Z) - 2*d*e*op(l+1,Z))
    return schur_series(D,V,W,2**(m+1))


def fourth_order():
    a,b,c,d,e = s.symbols("a b c d e", real=True)
    terms = make_system([(a,b,c,d,e)])
    for t in terms[:3]:
        equal(t,s.zeros(4))
    full = ((a*a-b*b)**2 + (d*d-e*e)**2 - c*c/4)*s.eye(4)
    full += kron((a*a+b*b)*I-2*a*b*Z,(d*d+e*e)*I-2*d*e*Z)
    full += 3*a*c*d*kron(X,X)+b*c*e*kron(Y,Y)
    equal(terms[3],full)
    for x,y,z in [(1,2,3),(-7,4,-2),(2,-3,-6),(-2,-3,7)]:
        u=s.sqrt(s.Rational(4*x*y,3*z))
        u1,u2=x/(3*u),y/u
        assert (3*u*u1,u*u2,4*u1*u2)==(x,y,z)
    print("PASS  symbolic fourth-order single edge including all scalar and local terms")
    edges = [(2, -1, 3, 1, 4), (-2, 3, 1, 2, 1)]
    seq=make_system(edges)
    for t in seq[:3]:
        equal(t,s.zeros(8))
    baseline=kron(terms[3].subs(dict(zip((a,b,c,d,e),edges[0]))), I)
    baseline+=kron(I,terms[3].subs(dict(zip((a,b,c,d,e),edges[1]))))
    L=edges[0][3]*X+s.I*edges[0][4]*Y
    M=edges[1][0]*X+s.I*edges[1][1]*Y
    A=L*M+M*L
    extra=L.H*M.H*M*L+M.H*L.H*L*M-A.H*A/2
    assert extra != s.zeros(2)
    equal(seq[3]-baseline,kron(I,extra,I))
    print("PASS  128-dimensional two-edge series, shared-site correction")


def basis():
    u,v=s.Rational(5,4),s.Rational(3,4)
    A=(2+s.I)*s.eye(8)
    for j in range(7):
        f=s.sqrt((7-j)*(j+1))/7
        A[j,j+1]=(u+v)*f
        A[j+1,j]=(u-v)*f
    vecs=[]
    x=s.Symbol('x')
    for j in range(8):
        f=s.Poly((2-x)**j*(2+x)**(7-j),x)
        z=s.Matrix([f.nth(k)/s.sqrt(s.binomial(7,k)) for k in range(8)])
        equal(A*z,(3-2*s.Rational(j,7)+s.I)*z)
        vecs.append(z)
    assert all((l.T*r)[0]>0 for l,r in it.product(vecs,repeat=2))
    assert len({((21-2*j)*(21-2*k)+49,14*(k-j))
                for j,k in it.product(range(8),repeat=2)})==64
    # Exact compressed occupations on the 127-spin auxiliary.
    b=[1]
    for j in range(1,127):
        b=[a+j*j*c for a,c in zip(b+[0],[0]+b)]
    h=[0]+[127**2*a for a in b]
    vals=[3-2*s.Rational(l,l+r) for l,r in zip(h,b+[0])]
    gap=min(x*x-y*y for x,y in zip(vals,vals[1:]))
    assert gap>0
    beta=gap/16
    assert len({x*x+beta**2*y*y for x,y in it.product(vals,repeat=2)})==128**2
    print("PASS  eight data eigenvectors, overlaps, 64 moment nodes and 16384 readout nodes")


def planar_block():
    """Symbolic compression without using an orthogonal basis of the ground space."""
    r, z, v = s.symbols('r z v', real=True)
    a, b = 2*s.sqrt(2)*r/(1+r**2), (1-r**2)/(1+r**2)
    ops = [kron(X,I),kron(I,X),kron(Y,I),kron(I,Y)]
    h = (2*s.eye(4)-kron(X,X)-kron(Y,Y)+a*(ops[0]-ops[1])
         + b*(kron(Z,I)+kron(I,Z)))
    W = s.Matrix([[0,-r**2],[1,-s.sqrt(2)*r],[1,0],[0,1]])
    assert (h*W).applyfunc(s.cancel) == s.zeros(4,2)
    polynomial = h.charpoly(v)
    assert s.cancel(polynomial.as_expr().subs(polynomial.gen,v)
                    -v**2*((v-4)**2-16*r**2/(1+r**2)**2)) == 0
    G = W.T*W
    D = r**4+r**2+1
    assert s.expand(G.det()-2*D)==0
    reps = []
    for O in ops:
        R = G.inv()*W.T*O*W
        reps.append((R-s.trace(R)*I/2).applyfunc(s.factor))
    u = (r**4+1)**2/(2*D**2)
    w = (1+r**2)**2/(2*D)
    f = r**4*((r**2+r**(-2))**2-2*(r**2+r**(-2))-4)
    cross = f/(2*D**2)
    assert s.expand((z*z-2*z-4).subs(z,1+s.sqrt(5)))==0
    gram = s.Matrix([[u,cross,0,0],[cross,u,0,0],[0,0,w,w],[0,0,w,w]])
    for i,j in it.product(range(4),repeat=2):
        assert s.cancel(s.trace(reps[i]*reps[j])/2-gram[i,j])==0
    assert reps[2]==reps[3]
    # Test all three logical directions, including the orientation invariant.
    triple = s.trace(reps[0]*reps[2]*reps[1])/(2*s.I)
    assert s.cancel(triple**2-w*(u**2-cross**2))==0
    print("PASS  XY doublet kernel, spectrum, 16 Gram entries and oriented volume")


def planar_split():
    frames = []
    for P in (I,X):
        for i,j in it.product((1,-1),repeat=2):
            frames.append(P*s.diag(i,j))
    bonds = {tuple(P*s.diag(i,j)) for P in (I,X)
             for i,j in it.product((-2,-1,0,1,2),repeat=2)}
    count = 0
    for L,b in it.product(frames,bonds):
        A = L*s.Matrix(2,2,b)
        assert any((A*R).is_diagonal() and all((A*R)[i,i]<=0 for i in range(2))
                   for R in frames)
        count += 1
    # Direct centered Pauli covariances and the full three-spin second-order
    # Schur matrix with counterterms, in auxiliary-first order.
    for v in ([0,0,1],[1,0,0],[0,-1,0],[s.Rational(3,5),0,s.Rational(4,5)],
              [0,s.Rational(4,5),s.Rational(3,5)]):
        v=s.Matrix(v)
        P=(I+sum((v[i]*axes[i] for i in range(3)),s.zeros(2)))/2
        Q=I-P
        q,d=3,s.Rational(7,2)
        L=sum((-q*kron(axes[i]-v[i]*I,axes[i],I) for i in range(2)),s.zeros(8))
        R=sum((-q*kron(axes[i]-v[i]*I,I,axes[i]) for i in range(2)),s.zeros(8))
        p,r=kron(P,s.eye(4)),kron(Q/d,s.eye(4))
        equal(p*(L+R)*p,s.zeros(8))
        self_terms=p*(L*r*L+R*r*R)*p
        S=self_terms-p*(L+R)*r*(L+R)*p
        target=-2*q*q/d*sum(((1-v[i]**2)*kron(axes[i],axes[i]) for i in range(2)),s.zeros(4))
        equal(S,kron(P,target))
    print("PASS ",count,"planar sign/permutation cases and 5 centered XY mediator matrices")


def wire(m,k,L,spin=False):
    """Solve the Dirichlet problem directly. All data are exact rationals."""
    N=2*L*(m+1)+1
    centers=list(range(2*L,N-1,2*L))
    assert len(centers)==m
    rs=[1-s.Rational(min(i,L+1-i,k),k**2) for i in range(1,L+1)]
    w=[s.S.One]
    for r in rs+rs:
        w.append(w[-1]*r)
    p=w[L]
    g=1+2*sum(t**2 for t in w[1:L])
    tau=1/sum(1/(w[i]*w[i-1]) for i in range(1,L+1))
    assert p*p/L<=tau<=2*p*p and w[-1]==p*p
    edges=[]
    for j,c in enumerate(centers):
        for direction in (-1,1):
            length=2*L if (j==0 and direction==-1 or j==m-1 and direction==1) else L
            for i in range(length):
                edges.append((c+direction*i,c+direction*(i+1),rs[i%L]))
    assert sorted(min(u,v) for u,v,_ in edges)==list(range(N-1))
    h=s.zeros(N)
    for u,v,r in edges:
        h[u,u]+=2*r
        h[v,v]+=2/r
        h[u,v]=h[v,u]=-2
        assert 2*(r+1/r)-4 >= (r+1/r)/(k**4)
    C=s.eye(N)[:,centers]
    Zidx=[i for i in range(N) if i not in centers]
    W=C-s.eye(N)[:,Zidx]*h.extract(Zidx,Zidx).inv()*h.extract(Zidx,centers)
    lap=s.zeros(m)
    for i in range(m-1):
        lap[i:i+2,i:i+2]+=s.Matrix([[1,-1],[-1,1]])
    equal(h*W,C*lap*tau)
    equal(W.T*h*W,lap*tau)
    W0=s.zeros(N,m)
    for c in range(m):
        for i in range(1-L,L):
            W0[centers[c]+i,c]=w[abs(i)]
    equal(W0.T*W0,g*s.eye(m))
    assert max(abs(x) for x in W-W0)<=L*p
    assert W[0,0]==W[-1,-1]==p**2
    for i in range(N-1):
        for j,l in it.combinations(range(m),2):
            expected=tau/2 if l==j+1 and centers[j]<=i<centers[l] else 0
            assert W.extract([i,i+1],[j,l]).det()==expected
    # Check coercivity on the Dirichlet part by exact tridiagonal elimination.
    prev=None
    for i in Zidx:
        pivot=h[i,i]-s.Rational(1,2*L**2)
        if prev==i-1:
            pivot-=4/last
        assert pivot>0
        prev,last=i,pivot
    for sign in (-1,1):
        fields=[s.S.Zero]*N
        offset=0
        for u,v,r in edges:
            fields[u]-=sign+r
            fields[v]-=sign+1/r
            offset+=sign+r+1/r
        end=2*(3-1/rs[-1]) if sign==1 else s.S.Zero
        for i in [0,N-1]:
            fields[i]-=end/2
            offset+=end/2
        assert all(abs(f+2*(sign+1))<=s.Rational(3,k*k) for f in fields)
        if not spin:
            continue
        # Every bit string, in the physical spin basis. Compare diagonal
        # energies and all hopping signs before/after the alternating gauge.
        den=s.ilcm(*(s.denom(x) for x in fields+[offset,end]+list(h.diagonal())))
        def lift(x):
            assert (x*den).is_Integer
            return int(x*den)
        hz=list(map(lift,fields))
        diag=list(map(lift,h.diagonal()))
        const,boundary=lift(offset),lift(end)
        for bits in it.product((0,1),repeat=N):
            b=[1-2*x for x in bits]
            e=const+sum(f*x for f,x in zip(hz,b))
            e+=den*sign*sum(x*y for x,y in zip(b,b[1:]))
            f=sum(diag[i]*bits[i] for i in range(N))
            f+=den*4*sign*sum(x*y for x,y in zip(bits,bits[1:]))+boundary*(bits[0]+bits[-1])
            assert e==f, (sign,bits,e,f,e-f)
            for i in range(N-1):
                if bits[i]!=bits[i+1]:
                    gauge=(-1)**((i%2)+(i+1)%2) if sign==1 else 1
                    assert -2*gauge==2*sign
    if spin:
        spin_sectors(h,W,W0,centers,g,tau*lap)
    print("PASS  wire", (m,k,L), "N =",N, "both signs, endpoint fields, gap pivots, minors")


def spin_sectors(h,W,W0,centers,g,Hlog):
    """Use unnormalized wedge columns to avoid all numerical eigensolvers.
    Check the spin action against derivatives of Gram minors in every sector.
    """
    N,m=W.shape
    def wedge(A,J):
        if not J:
            return {():s.S.One}
        return {S:e for S in it.combinations(range(N),len(J))
                if (e:=A.extract(S,J).det())}
    def prod(a,b):
        return sum(c*b.get(key,0) for key,c in a.items())
    def apply_F(a):
        out={}
        for state,v in a.items():
            out[state]=out.get(state,0)+sum(h[i,i] for i in state)*v
            for i in state:
                for j in (i-1,i+1):
                    if 0<=j<N and j not in state:
                        key=tuple(sorted(set(state)^{i,j}))
                        out[key]=out.get(key,0)-2*v
        return out
    gram=W.T*W
    t=s.Symbol('t',real=True)
    groups=list(it.chain.from_iterable(it.combinations(range(m),a) for a in range(m+1)))
    F={a:wedge(W,a) for a in groups}
    F0={a:wedge(W0,a) for a in groups}
    for a in groups:
        v=apply_F(F[a])
        for b in groups:
            if len(b)==len(a):
                poly=(gram+t*Hlog).extract(b,a).det()
                assert prod(F[b],F[a])==poly.subs(t,0)
                assert prod(F[b],v)==poly.expand().coeff(t,1)
            for j,c in enumerate(centers):
                # Physical lowering at one center, without Jordan-Wigner signs.
                y={tuple(i for i in S if i!=c):v for S,v in F0[a].items() if c in S}
                expected=g**len(b) if j in a and set(b)==set(a)-{j} else 0
                assert prod(F0[b],y)==expected
                occ={S:v for S,v in F0[a].items() if c in S}
                assert prod(F0[b],occ)==(g**(len(a)-1) if a==b and j in a else 0)
    print("PASS  all spin-sector compressions and center flips on",N,"physical sites")


def scales():
    from fractions import Fraction
    for m,B,k,eps_den in [(2,1,4,1),(7,75,2,17),(128,2**64,16,2**128)]:
        A=(2**20*(m+1)*B*k*eps_den-1).bit_length()
        T=256*A
        N=2*k*(T+2)*(m+1)+1
        assert (2**20*(N*B)**20*eps_den)<=2**T
        for eta in [Fraction(1,8),Fraction(1,2),Fraction(1),Fraction(2)]:
            d=int(-(-8//eta))
            t=(max(2**20*(m+1)*B*eps_den,2**12*(d+2))-1).bit_length()
            q=2**(d*t)
            a=(2**20*(m+1)*B*q*eps_den-1).bit_length()
            n=2*q*(256*a+2)*(m+1)+1
            assert n<=q*2**(3*t)
            assert 5**eta.denominator*n**(2*eta.denominator-eta.numerator)<=q**(2*eta.denominator)
    print("PASS  finite precision and field-radius scale examples")



def full_length(k=2):
    """Evaluate an actual Lemma 2 scale choice, with no large spin matrices."""
    from fractions import Fraction as F
    from math import isqrt
    m,B=3,3
    assert k in (2,4)
    delta,l=F(1,4),2
    eps=delta/(16*l)
    A=(2**20*(m+1)*B*k*eps.denominator-1).bit_length()
    T=256*A
    L=k*(T+2)
    N=2*L*(m+1)+1
    # Sum the two geometric series on each run of equal ratios exactly.
    taper=[1-F(i,k*k) for i in range(1,k)]
    runs=[(x,1) for x in taper]+[(1-F(1,k),L-2*k+2)]+[(x,1) for x in reversed(taper)]
    assert sum(v for r,v in runs)==L
    def segment(runs):
        p,R,sq=F(1),F(0),F(0)
        for r,a in runs:
            t=r**(2*a)
            R+=r*(1/t-1)/(2*p*p*(1-r*r))
            sq+=p*p*r*r*(1-t)/(1-r*r)
            p*=r**a
        return p,R,1+2*(sq-p*p)
    # Direct summation on a shorter profile validates both grouped sums.
    short=[(v,1 if c==1 else 9) for v,c in runs]
    weights=[F(1)]
    for v,c in short:
        for _ in range(c):
            weights.append(weights[-1]*v)
    assert segment(short)==(weights[-1],sum(1/(2*x*y) for x,y in zip(weights,weights[1:])),
                           1+2*sum(x*x for x in weights[1:-1]))
    p,R,g=segment(runs)
    tau=1/(2*R)
    mu=tau/(2*g)
    gamma=F(1,4*k**4*L**2)
    assert 4**(T+2)*p>=1 and p<=F(1,2**T)
    assert p*p/L<=tau<=2*p*p and p*p/(4*L*L)<=mu<=p*p
    assert 42*N*B*tau<=gamma/2
    assert 100*N**6*B*tau*p+2*(32*N*B*tau)**2/gamma < eps*mu/2
    den=2**(32*B*m*eps.denominator).bit_length()
    root=F(isqrt(g.numerator*den**2//g.denominator),den)
    assert root**2<=g<(root+F(1,den))**2
    assert F(2*B*m,den)<eps/4
    fields=[(1,2,3),(-3,1,-1),(2,-1,-3)]
    for sgn in (-1,1):
        bg=-2*(1+sgn)
        radius=min(F(1),F(5,k*k))
        for x in [v for v,_ in runs]:
            for y in [v for v,_ in runs]:
                if abs(x-y)<=F(1,k*k):
                    assert abs((-2*sgn-1/x-y)-bg)<=min(radius,F(3,k*k))
        r=runs[0][0]
        assert abs(-2*(sgn+1/r)-bg)<=min(radius,F(3,k*k))
        end=2*(3-1/r) if sgn==1 else F(0)
        assert abs(-sgn-1/r-end/2-bg)<=min(radius,F(3,k*k))
        # Full identity offset on all 2(m+1) arms, including the two end terms.
        offset=2*(m+1)*sum(n*(sgn+x+1/x) for x,n in runs)+end
        for (x,y,z),degree in zip(fields,(1,2,1)):
            zz=-2*(sgn+r)+mu*g*(z+degree)
            assert (mu*root)**2*(x*x+y*y)+(zz-bg)**2<=radius**2
            offset+=mu*(z-g*(z+degree))
        c0=F(-1,3)
        scale=l/mu
        alpha,beta=F(-1),F(-1)+delta
        cstar=c0+scale*offset
        a=(alpha+7*delta/16-cstar)/scale
        b=(beta-7*delta/16-cstar)/scale
        assert b-a==delta/(8*scale)
        assert a==mu*((alpha+3*delta/8-c0)/l+eps)-offset
        assert b==mu*((beta-3*delta/8-c0)/l-eps)-offset
    print("PASS  exact grouped sums, both offsets, bounds and thresholds at N =",N)


if __name__ == '__main__':
    planar_block()
    planar_split()
    wire(2,2,2,True)
    wire(3,2,2,True)
    wire(4,3,7)
    wire(3,5,12)
    scales()
    full_length()
    if os.environ.get("CHECK_K4")=="1":
        full_length(4)
    dimer()
    fourth_order()
    basis()
    print('All finite checks passed.')
