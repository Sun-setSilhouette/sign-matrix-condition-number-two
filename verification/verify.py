"""读取、检查和重新验证公开矩阵。只需要 Python 和 NumPy。

python verify.py 108811                 # 只检查这一份文件及其参数
python verify.py --all                  # 检查全部文件、哈希和阶数覆盖
python verify.py 108811 --spectral      # 重新进行严格 Fourier 谱验证
python verify.py 3 --exact-gram         # 重建矩阵，精确检查两侧 Gram 界

文件检查不等于谱证明。--spectral 会重新算误差界；--exact-gram 是
适用于任意矩阵的慢速参考核验，使用整数 Gram 和有理数消元。
"""
from pathlib import Path
from fractions import Fraction
import argparse, base64, hashlib, json, math, sys, zlib, tempfile, os
import numpy as np

sys.dont_write_bytecode = True  # 验证时不在发布目录生成缓存文件。
sys.stdout.reconfigure(encoding='utf-8')  # 中文输出在终端和日志中保持一致。
ROOT = Path(__file__).resolve().parent
# 测试时可以传入数据库位置；公开数据库本身无需这项设置。

def locate(n):
    for family in ['bordered', 'residual']:
        path = ROOT / 'data' / family / 'all_orders_json' / f'n_{n:07d}.json'
        if path.exists():
            return path
    raise ValueError('数据库中没有这个阶数：' + str(n))


def read_record(path):
    record = json.loads(path.read_text(encoding='utf-8'))
    D, lower, upper = [int(record['gram_bound'][k]) for k in ['Delta','ell','u']]
    assert D > 0 and 0 < lower <= upper <= 4*lower
    return record


def multiply(x,y,p,modulus):
    # 有限域元素用 p 进制数字表示，最低位是常数项。
    d = len(modulus)-1
    a = [(x//p**i)%p for i in range(d)]
    b = [(y//p**i)%p for i in range(d)]
    c = [0]*(2*d-1)
    for i in range(d):
        for j in range(d):
            c[i+j] = (c[i+j]+a[i]*b[j])%p
    for k in range(2*d-2,d-1,-1):
        for j in range(d):
            c[k-d+j] = (c[k-d+j]-c[k]*modulus[j])%p
    return sum(c[i]*p**i for i in range(d))


def character(p,d,modulus):
    # 平方位置取 +1，其余非零位置取 -1；零位置也按配方取 +1。
    q = p**d
    eta = -np.ones(q,dtype=np.int8)
    if d == 1:
        x = np.arange(1,(p+1)//2,dtype=np.int64)
        eta[x*x%p] = 1
    else:
        for x in range(1,q):
            eta[multiply(x,x,p,modulus)] = 1
    eta[0] = 1
    return eta


def bordered_rows(record):
    m = record['matrix']; b,q,t = m['b'],m['q'],m['t']
    assert record['n'] == b*q+t and 0 < t < b
    assert q == m['p']**m['d']
    assert m['p'] >= 3 and m['p']%2 == 1
    assert all(m['p']%v for v in range(2,math.isqrt(m['p'])+1))
    assert len(m['modulus']) == m['d']+1 and m['modulus'][-1] == 1
    assert all(set(row) <= set('+-') for row in m['hadamard_rows'])
    assert m['group_kind'] == 'finite_field_additive'
    H = np.array([[1 if x=='+' else -1 for x in row] for row in m['hadamard_rows']],dtype=np.int64)
    assert H.shape == (b,b) and np.array_equal(H@H.T,b*np.eye(b,dtype=np.int64))
    eta = character(m['p'],m['d'],m['modulus'])
    rows = H[:,:,None]*eta
    assert len(m['flips']) == b and all(len(row)==b for row in m['flips'])
    for i in range(b):
        for j in range(b):
            positions = m['flips'][i][j]
            assert len(set(positions)) == len(positions)
            assert all(0 <= x < q for x in positions)
            rows[i,j,positions] *= -1
    P = H[:,:t]
    target = m['r']*(b*np.eye(b,dtype=np.int64)-P@P.T)
    assert np.array_equal(rows.sum(axis=2),target)
    return rows,H


def decode_sequence(m):
    # 这里只重建符号序列，不展开循环矩阵。
    if m['kind'] == 'packed_signs':
        assert m['positive_bit'] == 1
        data = zlib.decompress(base64.b64decode(m['data']))
        count = math.prod(m['shape'])
        bits = np.unpackbits(np.frombuffer(data,dtype=np.uint8),bitorder=m['bitorder'])[:count]
        return (2*bits.astype(np.int8)-1).reshape(m['shape'])
    if m['kind'] == 'flips':
        a = decode_sequence(m['base']).copy()
        assert len(set(m['indices'])) == len(m['indices'])
        a.reshape(-1)[m['indices']] *= -1
        return a
    if m['kind'] == 'crt_character':
        p,q=m['p'],m['q'];x=np.arange(p*q,dtype=np.int64)
        cp=character(p,1,[0,1]);cq=character(q,1,[0,1]);cp[0]=0;cq[0]=0
        a=cp[x%p]*cq[x%q]
        a[(x%p==0)&(x%q!=0)]=m['alpha']
        a[(x%p!=0)&(x%q==0)]=m['beta']
        a[0]=m['gamma']
        return a
    if m['kind'] == 'legendre':
        a = character(m['p'],1,[0,1]);a[0]=m.get('zero_sign',1)
        return a
    raise ValueError('不支持的序列类型：'+m['kind'])


def group_dft(rows,moduli):
    # 分别在每个群坐标上变换，同时传播严格误差半径。
    import verified_fourier as vf
    z = np.asarray(rows,dtype=np.complex128).reshape((len(rows),)+tuple(reversed(moduli)))
    error = 0
    for axis,length in enumerate(reversed(moduli),1):
        a = np.moveaxis(z,axis,-1);shape=a.shape
        flat = a.reshape(-1,length)
        transform = vf.small_dft_rows if length <= 31 else vf.dft_rows
        flat,error = transform(flat,error)
        z = np.moveaxis(flat.reshape(shape),-1,axis)
    return z.reshape(len(rows),math.prod(moduli)),error


def dc_bounds(m,scale):
    # 两种边框用不同的公式。根号用整数开方向外包围。
    b,q,t,r = [m[k] for k in ['b','q','t','r']]
    S = 1<<60
    if m['border_kind'] == 'all_one':
        v = t*t+4*b*q
        root = math.isqrt(v*S*S)
        lower = ((2*b*q+t*t)*S-t*(root+1))*scale//(2*S)
        upper = -(-((2*b*q+t*t)*S+t*(root+1))*scale//(2*S))
        if t > 1:
            lower = min(lower,b*q*scale);upper=max(upper,b*q*scale)
    else:
        assert m['border_kind'] == 'hadamard_principal'
        root = math.isqrt((4*q+1)*S*S)+1
        lower = (b*(2*q+1)*S-b*root)*scale//(2*S)
        upper = -(-(b*(2*q+1)*S+b*root)*scale//(2*S))
    if b > t:
        lower = min(lower,b*b*r*r*scale);upper=max(upper,b*b*r*r*scale)
    return lower,upper


def spectral_check(record):
    # 重新生成严格区间；不把旧 certificate 的数值当作证明。
    import verified_fourier as vf
    n=record['n'];m=record['matrix'];S=1<<12
    if record['schema'] == 'signmatrix.bordered.public.v1':
        try:
            return streamed_border_check(record)
        except ArithmeticError:
            # 小阶矩阵可以直接验证实际 Gram 的整数基残差。
            # 这不是放宽接受条件；必须得到另一个严格小于 2 的证明。
            if record['n'] > 4000:
                raise
            result=vf.dense_bounds(full_matrix(record,locate(record['n'])))
            if result['ell']<=0 or result['u']>=4*result['ell']:
                raise ArithmeticError('后备整数残差核验仍然无法判定')
            return result
    else:
        assert m['kind'] == 'group_circulant_matrix'
        row=decode_sequence(m['first_row']).reshape(1,n)
        assert math.prod(m['group_moduli']) == n
        z,error=group_dft(row,m['group_moduli']);e=math.ceil(vf.up(error*S))+1
        lower=None;upper=None
        for value in z[0]:
            x,y=round(value.real*S),round(value.imag*S)
            centre=x*x+y*y;radius=4*(abs(x)+abs(y))*e+4*e*e
            lo,hi=centre-radius,centre+radius
            lower=lo if lower is None else min(lower,lo)
            upper=hi if upper is None else max(upper,hi)
    result={'Delta':S*S,'ell':int(lower),'u':int(upper),'method':'validated_group_DFT'}
    if lower <= 0 or upper > 4*lower:
        raise ArithmeticError('当前 Fourier 包围不够紧；没有证明失败，也不算通过。可用精确 Gram 参考核验。')
    return result



def streamed_border_check(record):
    # 每次只变换一个生成序列。大的中心数组放在临时文件中，避免内存暴涨。
    import verified_fourier as vf
    m=record['matrix'];b,q,t=m['b'],m['q'],m['t'];n=record['n'];S=1<<12
    assert n==b*q+t and q==m['p']**m['d'] and 0<t<b
    H=np.array([[1 if x=='+' else -1 for x in row] for row in m['hadamard_rows']],dtype=np.int64)
    assert all(set(row)<=set('+-') for row in m['hadamard_rows'])
    assert np.array_equal(H@H.T,b*np.eye(b,dtype=np.int64))
    eta=character(m['p'],m['d'],m['modulus']);P=H[:,:t]
    target=m['r']*(b*np.eye(b,dtype=np.int64)-P@P.T)
    lower=None;upper=None;e=0
    with tempfile.TemporaryDirectory(prefix='signmatrix_',dir=os.environ.get('SIGNMATRIX_VERIFY_TEMP')) as folder:
        if b*b*q*16 <= 256*1024**2:
            re=np.empty((b,b,q),dtype=np.float64);im=np.empty_like(re)
        else:
            re=np.memmap(Path(folder)/'real.bin',dtype=np.float64,mode='w+',shape=(b,b,q))
            im=np.memmap(Path(folder)/'imag.bin',dtype=np.float64,mode='w+',shape=(b,b,q))
        try:
            for i in range(b):
                for j in range(b):
                    row=eta.copy();row*=int(H[i,j]);positions=m['flips'][i][j]
                    assert len(set(positions))==len(positions) and all(0<=x<q for x in positions)
                    row[positions]*=-1
                    assert int(row.sum())==int(target[i,j])
                    z,error=group_dft(row.reshape(1,q),[m['p']]*m['d'])
                    xr=np.rint(z[0].real*S);xi=np.rint(z[0].imag*S)
                    assert max(np.abs(xr).max(),np.abs(xi).max())<2**50
                    re[i,j]=xr;im[i,j]=xi;e=max(e,math.ceil(vf.up(error*S))+1)
            for first in range(1,q,64):
                lo,hi=vf.spectral_bounds(re[:,:,first:first+64].transpose(2,0,1),im[:,:,first:first+64].transpose(2,0,1),n)
                lower=lo if lower is None else min(lower,lo)
                upper=hi if upper is None else max(upper,hi)
        finally:
            if isinstance(re,np.memmap):re._mmap.close();im._mmap.close()
    error=2*b*e*(math.isqrt(2*max(0,upper))+1)+2*b*b*e*e
    lower-=error;upper+=error
    lo,hi=dc_bounds(m,S*S);lower=min(lower,lo);upper=max(upper,hi)
    if lower<=0 or upper>4*lower:raise ArithmeticError('当前严格 Fourier 包围不够紧')
    return {'Delta':S*S,'ell':int(lower),'u':int(upper),'method':'validated_Fourier_integer_residual'}


def text_array(record,path):
    # 每行 n 个 ASCII + 或 -，末尾一个 LF；逐行读取并核对哈希。
    n=record['n'];m=record['matrix'];file=(path.parent/m['file']).resolve()
    assert file.is_relative_to((ROOT/'data/residual/matrices').resolve())
    A=np.empty((n,n),dtype=np.int8);digest=hashlib.sha256()
    with file.open('rb') as stream:
        for i in range(n):
            row=stream.readline();digest.update(row)
            assert len(row)==n+1 and row[-1:]==b'\n'
            values=np.frombuffer(row[:-1],dtype=np.uint8)
            assert np.all((values==43)|(values==45))
            A[i]=np.where(values==43,1,-1)
        assert not stream.read(1)
    assert digest.hexdigest()==m['sha256']
    return A


def rows_array(record):
    # JSON 中每个字符串就是矩阵的一行，+ 对应 1，- 对应 -1。
    n=record['n'];m=record['matrix'];rows=m['rows']
    assert m['shape']==[n,n] and len(rows)==n
    A=np.empty((n,n),dtype=np.int8)
    for i,row in enumerate(rows):
        assert len(row)==n
        values=np.frombuffer(row.encode('ascii'),dtype=np.uint8)
        assert np.all((values==43)|(values==45))
        A[i]=np.where(values==43,1,-1)
    return A


def packed_array(record,path):
    if record['matrix']['kind']=='sign_matrix_rows':return rows_array(record)
    if record['matrix']['kind']=='sign_matrix_text_file':return text_array(record,path)
    # 先只读为 int8；判断循环结构不需要创建大型 int64 矩阵。
    m=record['matrix'];n=record['n'];assert m['positive_bit']==1
    raw=(path.parent/m['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==m['compressed_sha256']
    data=zlib.decompress(raw);assert len(data)==n*m['row_bytes']
    bits=np.unpackbits(np.frombuffer(data,dtype=np.uint8).reshape(n,m['row_bytes']),axis=1,bitorder=m['bitorder'])[:,:n]
    return 2*bits.astype(np.int8)-1


def check_block_rows(A,rows,moduli):
    # 所有条目必须真的等于所声称的循环/群循环展开，不能只相信来源标签。
    b=rows.shape[0];q=math.prod(moduli)
    if A.shape!=(b*q,b*q):return False
    columns=np.arange(q)
    for i in range(b):
        for start in range(0,q,32):
            indices=np.array([difference_indices(x,columns,moduli) for x in range(start,min(start+32,q))])
            for j in range(b):
                if not np.array_equal(A[i*q+start:i*q+min(start+32,q),j*q:(j+1)*q],rows[i,j][indices]):return False
    return True


def block_spectral_check(rows,moduli,n):
    import verified_fourier as vf
    b=rows.shape[0];q=math.prod(moduli);S=1<<12
    z,error=group_dft(rows.reshape(b*b,q),moduli)
    z=z.reshape(b,b,q).transpose(2,0,1)
    re=np.rint(z.real*S);im=np.rint(z.imag*S)
    assert max(np.abs(re).max(),np.abs(im).max())<2**50
    e=math.ceil(vf.up(error*S))+1;lower=None;upper=None
    for first in range(0,q,64):
        lo,hi=vf.spectral_bounds(re[first:first+64],im[first:first+64],n)
        lower=lo if lower is None else min(lower,lo)
        upper=hi if upper is None else max(upper,hi)
    error=2*b*e*(math.isqrt(2*max(0,upper))+1)+2*b*b*e*e
    lower-=error;upper+=error
    if lower<=0 or upper>4*lower:raise ArithmeticError('当前分块包围不够紧')
    return {'Delta':S*S,'ell':int(lower),'u':int(upper),'method':'validated_Fourier_integer_residual'}


def group_factorizations(n):
    # 枚举乘积为 n 的有序因子列表，例如 9 对应 [9]、[3,3]。
    # 不预先假定循环群与有限域加法群相同。
    yield [n]
    for d in range(2,math.isqrt(n)+1):
        if n%d:continue
        for first in sorted({d,n//d}):
            for rest in group_factorizations(n//first):
                yield [first]+rest


def matrix_decompositions(A):
    # 先检查少量行，快速排除错误候选；接受前仍检查完整矩阵。
    n=len(A)
    for b in range(1,min(127,n//2)+1):
        if n%b:continue
        q=n//b
        for moduli in group_factorizations(q):
            rows=np.array([[A[i*q,j*q:(j+1)*q] for j in range(b)] for i in range(b)])
            good=True
            for x in range(1,min(q,5)):
                indices=difference_indices(x,np.arange(q),moduli)
                if not np.array_equal(A[x,:q],rows[0,0,indices]):
                    good=False;break
            if good:yield rows,moduli


def residual_check(record,path):
    n=record['n']
    if n==3:
        exact_gram_check(record,path)
        return {'Delta':1,'ell':1,'u':4,'method':'exact_semidefinite_Gram'}
    A=packed_array(record,path)
    # 只从公开矩阵识别结构；每个候选分解都必须逐项检查。
    for rows,moduli in matrix_decompositions(A):
        if check_block_rows(A,rows,moduli):
            try:
                return block_spectral_check(rows,moduli,n)
            except ArithmeticError:
                # 结构正确但快速谱界不够紧，继续尝试其他分解或完整矩阵。
                continue
    # 其余矩阵用精确整数基残差，比逐个 Fraction 消元快。
    import verified_fourier as vf
    result=vf.dense_bounds(A)
    if result['ell']<=0 or result['u']>=4*result['ell']:raise ArithmeticError('整数基残差包围不够紧')
    return result

def difference_indices(i,columns,moduli):
    # 展平的群元素以混合进制存储，第一坐标变化最快。
    out=np.zeros(len(columns),dtype=np.int64);stride=1
    for p in moduli:
        out+=((columns//stride%p-i//stride%p)%p)*stride;stride*=p
    return out


def full_matrix(record,path):
    n=record['n'];m=record['matrix'];columns=np.arange(n)
    if m.get('kind') == 'sign_matrix_rows':
        return rows_array(record).astype(np.int64)
    if m.get('kind') == 'sign_matrix_text_file':
        return text_array(record,path).astype(np.int64)
    if m.get('kind') == 'packed_sign_matrix_file':
        assert m['positive_bit'] == 1
        file=(path.parent/m['file']).resolve()
        assert file.is_relative_to((ROOT/'data/residual').resolve())
        raw=file.read_bytes();assert hashlib.sha256(raw).hexdigest()==m['compressed_sha256']
        data=zlib.decompress(raw);assert len(data)==n*m['row_bytes']
        bits=np.unpackbits(np.frombuffer(data,dtype=np.uint8).reshape(n,m['row_bytes']),axis=1,bitorder=m['bitorder'])[:,:n]
        return 2*bits.astype(np.int64)-1
    if m.get('kind') == 'group_circulant_matrix':
        row=decode_sequence(m['first_row']).reshape(-1)
        return np.array([row[difference_indices(i,columns,m['group_moduli'])] for i in range(n)],dtype=np.int64)
    if record['schema'] == 'signmatrix.bordered.public.v1':
        rows,H=bordered_rows(record);b,q,t=m['b'],m['q'],m['t'];A=np.empty((n,n),dtype=np.int64)
        for i in range(b):
            for j in range(b):
                for x in range(q):
                    # 加边采用 a(x-y)，即将差的方向反过来。
                    indices=difference_indices(x,np.arange(q),[m['p']]*m['d'])
                    reverse=np.zeros(q,dtype=np.int64)
                    for digit in range(m['d']):
                        reverse+=(-(indices//m['p']**digit%m['p']))%m['p']*m['p']**digit
                    A[i*q+x,j*q:(j+1)*q]=rows[i,j,reverse]
        P=np.repeat(H[:,:t],q,axis=0);A[:b*q,b*q:]=P;A[b*q:,:b*q]=P.T
        A[b*q:,b*q:]=1 if m['border_kind']=='all_one' else H[:t,:t]
        return A
    raise ValueError('未知矩阵格式')


def positive_semidefinite(matrix):
    # 有理数 Schur 消元。零主元必须对应全零的剩余列。
    # 这一步没有特征值近似，也不使用浮点接受判断。
    n=len(matrix)
    a=[[Fraction(int(matrix[i,j])) for j in range(i+1)] for i in range(n)]
    for k in range(n):
        pivot=a[k][k]
        if pivot < 0:return False
        if pivot == 0:
            if any(a[i][k] != 0 for i in range(k+1,n)):return False
            continue
        for i in range(k+1,n):
            for j in range(k+1,i+1):
                a[i][j]-=a[i][k]*a[j][k]/pivot
    return True


def exact_gram_check(record,path):
    # 通用参考检验，直接检验保存的 ell、u，而非只检查它们的大小。
    A=full_matrix(record,path);n=len(A)
    assert np.all((A==1)|(A==-1)) and n*n < 2**63
    G=A.T@A
    D,lo,hi=[int(record['gram_bound'][k]) for k in ['Delta','ell','u']]
    # object dtype 确保乘以很大的证书整数时不会溢出。
    I=np.eye(n,dtype=object);G=G.astype(object)
    assert positive_semidefinite(D*G-lo*I)
    assert positive_semidefinite(hi*I-D*G)


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,nargs='?')
    parser.add_argument('--all',action='store_true')
    parser.add_argument('--spectral',action='store_true')
    parser.add_argument('--exact-gram',action='store_true')
    parser.add_argument('--root',type=Path,default=ROOT,help=argparse.SUPPRESS)
    args=parser.parse_args();ROOT=args.root.resolve()
    if not args.all and args.n is None:parser.error('请给出阶数，或使用 --all')
    hashes=json.loads((ROOT/'SHA256.json').read_text(encoding='utf-8'))
    paths=[ROOT/p for p in hashes] if args.all else [locate(args.n)]
    order_paths=[path for path in paths if '/all_orders_json/' in path.as_posix()]
    checked=0
    for path in paths:
        assert path.resolve().is_relative_to(ROOT)
        relative=path.relative_to(ROOT).as_posix()
        with path.open('rb') as file:actual=hashlib.file_digest(file,'sha256').hexdigest()
        assert actual==hashes[relative]
        if '/all_orders_json/' not in path.as_posix():continue
        r=read_record(path)
        if args.spectral:
            if r['matrix'].get('kind') in ('sign_matrix_rows', 'sign_matrix_text_file', 'packed_sign_matrix_file'):
                print(r['n'],residual_check(r,path),flush=True)
            else:
                print(r['n'],spectral_check(r),flush=True)
        elif args.exact_gram:exact_gram_check(r,path);print(r['n'],'精确 Gram 两侧均通过',flush=True)
        checked+=1
        if checked%1000==0:print('已检查文件',checked,flush=True)
    if args.all:
        orders={int(path.stem.split('_')[1]) for path in order_paths}
        assert len(orders)==94005
        with (ROOT/'data/scalar/exceptions_odd.csv').open(encoding='utf-8-sig') as file:
            import csv
            expected={int(row['n']) for row in csv.DictReader(file)}
        assert orders==expected
    label='谱重算' if args.spectral else '精确 Gram' if args.exact_gram else '文件、哈希和参数检查（未重算谱）'
    print(label,'完成：',checked,'份',flush=True)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not use python -O: verification requires assertions.')
    main()
