"""Batch rows through the ORIGINAL verified group_dft and spectral kernels.

group_dft already accepts multiple rows and returns a common rigorous error
radius (as used by the original block_spectral_check). Each batch's radius
is included in the global maximum. Matrix construction, integer guards,
Gram error inflation, DC bounds, and acceptance criterion are unchanged.
"""
import math,os,tempfile
from pathlib import Path
import numpy as np

def streamed_border_check(record,verify,batch_rows=64):
    import verified_fourier as vf
    m=record['matrix'];b,q,t=m['b'],m['q'],m['t'];n=record['n'];S=1<<12
    assert n==b*q+t and q==m['p']**m['d'] and 0<t<b
    H=np.array([[1 if x=='+' else -1 for x in row] for row in m['hadamard_rows']],dtype=np.int64)
    assert H.shape==(b,b) and all(set(row)<=set('+-') for row in m['hadamard_rows'])
    assert np.array_equal(H@H.T,b*np.eye(b,dtype=np.int64))
    assert len(m['flips'])==b and all(len(row)==b for row in m['flips'])
    eta=verify.character(m['p'],m['d'],m['modulus']);P=H[:,:t]
    target=m['r']*(b*np.eye(b,dtype=np.int64)-P@P.T)
    lower=None;upper=None;e=0
    # Bound transient FFT memory; the original functions retain full error bounds.
    fft_length=1<<(2*q-1).bit_length()
    chunk=max(1,min(batch_rows,(1<<17)//fft_length))
    # Real rows give conjugate blocks at k and q-k on a cyclic group.
    # The implemented group has one coordinate when d=1. For d>1 keep all.
    stop = (q+1)//2 if m['d']==1 else q
    with tempfile.TemporaryDirectory(prefix='signmatrix_batch_',dir=os.environ.get('SIGNMATRIX_VERIFY_TEMP')) as folder:
        re=im=None
        try:
            if b*b*stop*16<=256*1024**2:
                re=np.empty((b,b,stop),dtype=np.float64);im=np.empty_like(re)
            else:
                re=np.memmap(Path(folder)/'real.bin',dtype=np.float64,mode='w+',shape=(b,b,stop))
                im=np.memmap(Path(folder)/'imag.bin',dtype=np.float64,mode='w+',shape=(b,b,stop))
            rf=re.reshape(b*b,stop);inf=im.reshape(b*b,stop)
            sparse = m['d']==1 and q < 2**30
            if sparse:
                # Quantize certified roots and one verified transform of eta.
                # At scale T each real/imag root error is < 1 integer unit:
                # 1/2 rounding unit + T * 2**-48 < 1.
                T = 256*S
                roots = vf.roots(q)
                wr = np.rint(roots.real*T).astype(np.int64)
                wi = np.rint(roots.imag*T).astype(np.int64)
                base, base_error = verify.group_dft(eta[None,:],[q])
                base_r = np.rint(base[0,:stop].real*S)
                base_i = np.rint(base[0,:stop].imag*S)
                base_radius = math.ceil(vf.up(base_error*S))+1
                freq = np.arange(stop,dtype=np.int64)
            for first in range(0,b*b,chunk):
                last=min(b*b,first+chunk)
                rows=np.tile(eta,(last-first,1))
                full=[]
                for offset,k in enumerate(range(first,last)):
                    i,j=divmod(k,b);row=rows[offset];row*=int(H[i,j]);positions=m['flips'][i][j]
                    assert len(set(positions))==len(positions) and all(0<=x<q for x in positions)
                    row[positions]*=-1
                    assert int(row.sum())==int(target[i,j])
                    if sparse and len(positions)<=24 and len(positions)*stop <= 1<<19:
                        # Flipping x adds -2*H[i,j]*eta[x]*root(k*x) at k.
                        # k*x < 2**60; each integer correction sum < 48*(T+1).
                        index=(np.asarray(positions,dtype=np.int64)[:,None]*freq)%q
                        coeff=(-2*int(H[i,j])*eta[positions].astype(np.int64))
                        cr=coeff @ wr[index]
                        ci=coeff @ wi[index]
                        rf[k]=int(H[i,j])*base_r+np.rint(cr/256)
                        inf[k]=int(H[i,j])*base_i+np.rint(ci/256)
                        e=max(e,base_radius+(2*len(positions)+255)//256+1)
                    else:
                        full.append(offset)
                if full:
                    z,error=verify.group_dft(rows[full],[m['p']]*m['d'])
                    z=z[:,:stop]
                    sel=first+np.asarray(full)
                    xr=np.rint(z.real*S);xi=np.rint(z.imag*S)
                    assert max(np.abs(xr).max(),np.abs(xi).max())<2**50
                    rf[sel]=xr;inf[sel]=xi;e=max(e,math.ceil(vf.up(error*S))+1)
            for first in range(1,stop,64):
                lo,hi=vf.spectral_bounds(np.ascontiguousarray(re[:,:,first:first+64].transpose(2,0,1)),np.ascontiguousarray(im[:,:,first:first+64].transpose(2,0,1)),n)
                lower=lo if lower is None else min(lower,lo)
                upper=hi if upper is None else max(upper,hi)
        finally:
            if isinstance(re,np.memmap):re._mmap.close()
            if isinstance(im,np.memmap):im._mmap.close()
    error=2*b*e*(math.isqrt(2*max(0,upper))+1)+2*b*b*e*e
    lower-=error;upper+=error
    lo,hi=verify.dc_bounds(m,S*S);lower=min(lower,lo);upper=max(upper,hi)
    if lower<=0 or upper>4*lower:raise ArithmeticError('当前严格 Fourier 包围不够紧')
    return dict(Delta=S*S,ell=int(lower),u=int(upper),method='validated_Fourier_integer_residual_sparse_half')
