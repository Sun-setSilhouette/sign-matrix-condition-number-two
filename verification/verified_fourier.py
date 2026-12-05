"""严格 Fourier 计算所需的数学辅助函数。

主程序 verify.py 按步骤调用这里的函数。这里保留已经使用过的
逐次运算误差上界和整数残差算法，不把 NumPy FFT 当作严格证明。
浮点矩阵乘法仅在整数精确性保护条件通过时使用。
"""
import math
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
U = 2.0**-48  # 每次浮点计算使用的保守误差常数。


def up(x):return math.nextafter(float(x),math.inf)

def add(a,b):return up(a+b)

def mul(a,b):return up(a*b)

def mag(a):return float(np.max(np.abs(a.real)+np.abs(a.imag)))*(1+U)

def product_error(ma,ea,mb,eb):
 return add(add(add(mul(ma,eb),mul(mb,ea)),mul(ea,eb)),mul(U,add(mul(ma,mb),1)))

@lru_cache(maxsize=8)
def exact_pi_decimal_digits():
 def bounds(x,N):
  s=F(0)
  for k in range(N):s+= (-1)**k*F(1,(2*k+1)*x**(2*k+1))
  first=F(1,(2*N+1)*x**(2*N+1))
  return (s,s+first) if N%2==0 else (s-first,s)
 al,au=bounds(5,70);bl,bu=bounds(239,70)
 L=16*al-4*bu;U=16*au-4*bl
 D=10**80;v=(L.numerator*D)//L.denominator
 appr=F(v,D)
 assert appr<=L<=U and U-appr<F(2,D)
 return appr,F(2,D)

@lru_cache(maxsize=8)
def dyadic_primitive(n):
 S=1<<90; p,pi_error=exact_pi_decimal_digits();x=F(2,n)*p
 # Taylor alternating series for |theta| <= pi <4.
 terms=32;term=F(1);c=term
 for k in range(1,terms):
  term=-term*x*x/F((2*k-1)*(2*k));c+=term
 term=x;s=term
 for k in range(1,terms):
  term=-term*x*x/F((2*k)*(2*k+1));s+=term
 # First excluded terms, alternating sign and decreasing in magnitude.
 re_error=F(4)**(2*terms)/math.factorial(2*terms)
 im_error=F(4)**(2*terms+1)/math.factorial(2*terms+1)
 assert re_error+2*pi_error/n<F(1,S)
 assert im_error+2*pi_error/n<F(1,S)
 def rnd(v):
  t=v*S
  return (2*t.numerator+t.denominator)//(2*t.denominator)
 return rnd(c),rnd(-s),S

@lru_cache(maxsize=8)
def validated_roots(n):
 if n<2:return np.asarray([1+0j],dtype=np.complex128)
 ar,ai,S=dyadic_primitive(n)
 assert ar*ar+ai*ai<=S*S+5*S
 cr,ci=S,0;out=np.empty(n,dtype=np.complex128)
 for k in range(n):
  out[k]=complex(cr/S,ci/S)
  xr=cr*ar-ci*ai;xi=cr*ai+ci*ar
  cr=(xr+S//2)//S;ci=(xi+S//2)//S
 # Conservative norm/component bound after n fixed-point products,
 # exact pi/Taylor approximation, and one binary64 conversion.
 assert F(10*n,S)+F(1,2**52)<F(1,2**48)
 return out

roots = validated_roots  # 用有理数 pi 和 Taylor 界生成根，不需要外部精度库。

# 缓存二进制倒序与单位根，供逐层蝶形计算使用。
@lru_cache(maxsize=2)
def plan(n):
 bits=n.bit_length()-1
 if n!=1<<bits:raise ValueError('radix two required')
 ix=np.arange(n,dtype=np.int64);rev=np.zeros(n,dtype=np.int64)
 for _ in range(bits):rev=(rev<<1)|(ix&1);ix>>=1
 return rev,roots(n)

# 每一层同时计算中心值和误差半径。
def fft_numpy(x,error=0,inverse=False):
 n=x.shape[-1];rev,w=plan(n);a=np.asarray(x,dtype=np.complex128)[...,rev].copy();e=float(error);size=2
 while size<=n:
  v=a.reshape(a.shape[:-1]+(-1,size));left=v[...,:size//2].copy();right=v[...,size//2:].copy()
  tw=w[::n//size][:size//2];tw=tw.conj() if inverse else tw
  mr=mag(right);ml=mag(left);pe=product_error(mr,e,1+2*U,2*U)
  z=right*tw
  # Componentwise addition/subtraction has absolute error <= U*(ml+mag(z)+1).
  e=add(add(e,pe),mul(U,add(add(ml,mag(z)),1)))
  v[...,:size//2]=left+z;v[...,size//2:]=left-z;size*=2
 if inverse:a/=n;e=up(e/n) # exact binary scaling
 if not np.isfinite(a).all() or not math.isfinite(e):raise ArithmeticError('nonfinite FFT')
 return a,e


@lru_cache(maxsize=2)
def chirp_plan(q):
 n=1<<(2*q-1).bit_length();r=roots(2*q);ix=np.arange(q,dtype=np.int64)
 c=r[(ix*ix)%(2*q)].copy();v=np.zeros(n,dtype=np.complex128);v[:q]=c.conj();v[n-q+1:]=c[1:][::-1].conj()
 f,e=fft(v,2*U)
 return n,c,f,e

# 用 Bluestein 公式处理不是 2 的幂的长度。
def dft_rows(rows,input_error=0):
 q=rows.shape[-1];n,c,k,ek=chirp_plan(q);a=np.zeros((len(rows),n),dtype=np.complex128);a[:,:q]=rows*c
 initial=product_error(mag(rows),input_error,1+2*U,2*U)
 f,ef=fft(a,initial);ep=product_error(mag(f),ef,mag(k),ek);g,eg=fft(f*k,ep,True)
 er=product_error(mag(g[:,:q]),eg,1+2*U,2*U)
 return g[:,:q]*c,er

# 先检查整数运算不会超出双精度的精确整数范围。
def exact_mm(a,b):
 # All inputs are integral binary64 values. This bound covers every product
 # and every partial sum, for any dot-product evaluation order (also FMA).
 bound=a.shape[-1]*int(np.max(np.abs(a)))*int(np.max(np.abs(b)))
 # A row/column absolute-sum bound also covers every partial dot product.
 # Only take these sums when their nonnegative integer arithmetic is exact.
 if bound>=2**52:
  k=a.shape[-1];ma=int(np.max(np.abs(a)));mb=int(np.max(np.abs(b)))
  if k*ma<2**52:
   bound=min(bound,int(np.max(np.abs(a).sum(axis=-1)))*mb)
  if k*mb<2**52:
   bound=min(bound,ma*int(np.max(np.abs(b).sum(axis=-2))))
 if bound>=2**52:raise ArithmeticError('exact matmul overflow guard')
 return a@b


def exact_complex(ar,ai,br,bi):
 r=exact_mm(ar,br)-exact_mm(ai,bi);i=exact_mm(ar,bi)+exact_mm(ai,br)
 if max(np.max(np.abs(r)),np.max(np.abs(i)))>=2**52:raise ArithmeticError('exact sum guard')
 return r,i

# 数值特征向量只用于提出基；接受取决于精确整数残差。
def spectral_bounds(re,im,n):
 # re,im: integer DFT centres, frequency x b x b.
 b=re.shape[-1]
 gr,gi=exact_complex(re.swapaxes(-1,-2),-im.swapaxes(-1,-2),re,im)
 # A fourth-power norm bound often avoids computing any eigenvectors.
 centre=n*16777216
 for shift in (max(0,centre.bit_length()-13),max(0,centre.bit_length()-12)):
  unit=1<<shift
  er=np.rint((gr-np.eye(b)[None,:,:]*centre)/unit);ei=np.rint(gi/unit)
  try:
   e2r,e2i=exact_complex(er,ei,er,ei)
   ae2=np.abs(e2r)+np.abs(e2i)
   if b*np.max(ae2)<2**52:
    rho2=math.isqrt(int(np.max(ae2.sum(axis=-1))))+1
    delta2=(rho2+2*b)*unit
    if delta2*4<centre:return centre-delta2,centre+delta2
   e4r,e4i=exact_complex(e2r,e2i,e2r,e2i)
   ae=np.abs(e4r)+np.abs(e4i)
   if b*np.max(ae)>=2**52:continue
   m=int(np.max(ae.sum(axis=-1)))
   rho=math.isqrt(math.isqrt(m))+2
   # Verify the rounded integer fourth root, including near-boundary cases.
   while rho**4<m:rho+=1
   delta=(rho+2*b)*unit
   if delta*4<centre:return centre-delta,centre+delta
  except ArithmeticError:pass
 gr=np.rint(gr/4096);gi=np.rint(gi/4096)
 diag=np.diagonal(gr,axis1=-2,axis2=-1)
 absG=np.abs(gr)+np.abs(gi)
 if b*np.max(absG)>=2**52:raise ArithmeticError('Gershgorin sum guard')
 rad=absG.sum(axis=-1)-np.abs(diag)
 gl=int(np.min(diag-rad));gu=int(np.max(diag+rad))
 if gl>=n*4096*0.6 and gu<=n*4096*1.5:return (gl-2*b)*4096,(gu+2*b)*4096
 vals,Q=np.linalg.eigh(gr+1j*gi) # proposals only
 D=np.rint(vals);QFAC=65536;qr=np.rint(Q.real*QFAC);qi=np.rint(Q.imag*QFAC)
 yr,yi=exact_complex(gr,gi,qr,qi)
 # Diagonal multiplication is exact as well.
 if max(np.max(np.abs(qr)),np.max(np.abs(qi)))*np.max(np.abs(D))>=2**51:raise ArithmeticError('diagonal guard')
 rr=yr-qr*D[:,None,:];ri=yi-qi*D[:,None,:]
 fr,fi=exact_complex(qr.swapaxes(-1,-2),-qi.swapaxes(-1,-2),qr,qi)
 fr-=np.eye(b)[None,:,:]*QFAC**2
 # Integer reductions remain exact because all terms are nonnegative and
 # their conservative upper bound stays below 2**52.
 absf=np.abs(fr)+np.abs(fi);absr=np.abs(rr)+np.abs(ri)
 if b*max(np.max(absf),np.max(absr))>=2**52:raise ArithmeticError('reduction guard')
 fmin=QFAC**2-absf.sum(axis=-1).max(axis=-1)
 rrow=absr.sum(axis=-1).max(axis=-1);rcol=absr.sum(axis=-2).max(axis=-1)
 lowers=[];uppers=[]
 for j in range(len(re)):
  f=int(fmin[j]);v=int(rrow[j])*int(rcol[j])
  if f<=0:raise ArithmeticError('singular proposed basis')
  delta=math.isqrt((v+f-1)//f)+1
  lowers.append(int(D[j].min())-delta);uppers.append(int(D[j].max())+delta)
 return (min(lowers)-2*b)*4096,(max(uppers)+2*b)*4096


def small_dft_rows(rows,input_error=0):
 """Direct p-point transform for small extension-field coordinates."""
 p=rows.shape[-1];w=roots(p);freq=np.arange(p,dtype=np.int64)
 out=np.zeros_like(rows,dtype=np.complex128);err=0
 for j in range(p):
  x=rows[:,j,None];term=x*w[(freq*j)%p]
  pe=product_error(mag(x),input_error,1+2*U,2*U)
  err=add(add(err,pe),mul(U,add(add(mag(out),mag(term)),1)))
  out+=term
 return out,err

fft = fft_numpy  # 只使用便携 Python/NumPy 版本，不加载本地二进制。


# 稠密矩阵：数值特征向量仅提出整数基；正交性和残差用精确整数验证。
def dense_bounds(A):
 n=len(A);A=A.astype(np.float64)
 # Every product is 1 or -1 and every partial integer sum has magnitude <= n.
 assert n < 2**52
 G=A.T@A
 del A
 vals,U=np.linalg.eigh(G)
 S=1<<32
 Q=np.rint(U*S).astype(np.int64)
 del U
 assert n*int(np.abs(G).max())*int(np.abs(Q).max()) < 2**62
 B=1<<16;hi=Q//B;lo=Q-hi*B
 hf=hi.astype(np.float64);lf=lo.astype(np.float64)
 assert n*float(np.abs(G).max())*max(float(np.abs(hf).max()),float(np.abs(lf).max())) < 2**52
 GQ=(G@hf).astype(np.int64)*B+(G@lf).astype(np.int64)
 T=1<<20
 while max(int(np.abs(GQ).max())*T,int(np.abs(Q).max())*(math.ceil(float(np.abs(vals).max())*T)+1)) >= 2**61:T//=2
 assert T>=1
 D=np.rint(vals*T).astype(np.int64)
 R=GQ*T-Q*D[None,:]
 assert n*int(np.abs(R).max()) < 2**62
 ar=np.abs(R);rr=int(ar.sum(axis=1).max());rc=int(ar.sum(axis=0).max())
 del R,ar,GQ,G
 # Check the exact Gram matrix of the proposed integer basis in small blocks.
 B=1<<16;hi=Q//B;lo=Q-hi*B
 hf=hi.astype(np.float64);lf=lo.astype(np.float64)
 assert 2*n*max(float(np.abs(hf).max()),float(np.abs(lf).max()))**2 < 2**52
 del hi,lo,Q
 largest=0
 for first in range(0,n,32):
  last=min(n,first+32)
  hh=hf[:,first:last].T@hf
  cross=hf[:,first:last].T@lf+lf[:,first:last].T@hf
  ll=lf[:,first:last].T@lf
  for i in range(last-first):
   total=0
   for j in range(n):
    value=int(hh[i,j])*B*B+int(cross[i,j])*B+int(ll[i,j])
    if first+i==j:value-=S*S
    total+=abs(value)
   largest=max(largest,total)
 fmin=S*S-largest
 assert fmin>0
 quotient=(rr*rc+fmin-1)//fmin
 delta=math.isqrt(quotient)
 if delta*delta<quotient:delta+=1
 low=int(D.min())-delta;high=int(D.max())+delta
 return {'Delta':T,'ell':low,'u':high,'method':'exact_integer_basis_residual'}
