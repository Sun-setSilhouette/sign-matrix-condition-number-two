"""Check ORIGINAL claimed bounds using group Fourier blocks and rigorous balls.

No new spectral bounds are selected or emitted. DC is checked with integers;
all nonzero frequencies use Arb enclosures and Hermitian Schur elimination.
Precision is explicit; insufficient precision returns INCONCLUSIVE, not PASS.
"""
import argparse
import json
import os
from pathlib import Path
from exact_common import (read_certificate, bounds, border_data, integer, require,
                          check_integer_bounds, result_record)

# Small Fourier blocks usually lose time to BLAS thread startup. Respect any
# explicit user setting; this changes only proposal speed, not verification.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')


def dc_gram(data):
    b, q, t, p, d, H, P, C, eta, flips, S = data
    # T^T M^T M T, T=diag(sqrt(q) I_b, I_t); all entries integers.
    K = [[0]*(b+t) for _ in range(b+t)]
    for i in range(b):
        for j in range(b):
            K[i][j] = q*sum(S[k][i]*S[k][j] for k in range(b)) + q*q*sum(P[i][k]*P[j][k] for k in range(t))
        for j in range(t):
            v = q*sum(S[k][i]*P[k][j] for k in range(b)) + q*sum(P[i][k]*C[k][j] for k in range(t))
            K[i][b+j] = K[b+j][i] = v
    for i in range(t):
        for j in range(t):
            K[b+i][b+j] = q*sum(P[k][i]*P[k][j] for k in range(b)) + sum(C[k][i]*C[k][j] for k in range(t))
    return K, [q]*b + [1]*t


def group_dft(values, p, d):
    from flint import acb
    out = [acb(x) for x in values]
    q, stride = len(out), 1
    for _ in range(d):
        for base in range(0, q, stride*p):
            for offset in range(stride):
                ix = [base+offset+j*stride for j in range(p)]
                z = acb.dft([out[i] for i in ix])
                for i, v in zip(ix, z):
                    out[i] = v
        stride *= p
    return out


def ball_psd(a):
    """Input encloses a KNOWN Hermitian matrix; diagonal is mathematically real.

    Return PASS only when every positive pivot is certified or an exact zero
    pivot has an exact zero remaining column. Negative pivot proves FAIL after
    certified positive pivots; otherwise return INCONCLUSIVE.
    """
    from flint import acb
    n = len(a)
    a = [row[:] for row in a]
    for k in range(n):
        pivot = a[k][k].real
        if not pivot.is_finite():
            return 'INCONCLUSIVE'
        if pivot < 0:
            return 'FAIL'
        if pivot == 0:
            if all(a[i][k] == 0 for i in range(k+1, n)):
                continue
            # Enclosure excluding zero proves a nonzero column at a zero diagonal.
            if any(not a[i][k].contains(0) for i in range(k+1, n)):
                return 'FAIL'
            return 'INCONCLUSIVE'
        if not pivot > 0:
            return 'INCONCLUSIVE'
        for i in range(k+1, n):
            for j in range(i, n):
                v = a[i][j] - a[i][k]*a[j][k].conjugate()/pivot
                if not v.is_finite():
                    return 'INCONCLUSIVE'
                if i == j:
                    v = acb(v.real)
                a[i][j], a[j][i] = v, v.conjugate()
    return 'PASS'


def check_frequency(F, D, lo, hi):
    from flint import acb, acb_mat
    b = len(F)
    Z = acb_mat(F)
    G = Z.conjugate().transpose()*Z
    for label, s, h in [('lower', 1, -lo), ('upper', -1, hi)]:
        A = [[s*D*G[i,j] + (h if i == j else 0) for j in range(b)] for i in range(b)]
        for i in range(b):
            A[i][i] = acb(A[i][i].real)
            for j in range(i):
                A[i][j] = A[j][i].conjugate()
        # Optional floating-point work only proposes a change of coordinates.
        # Acceptance is exclusively a subsequent rigorous Arb congruence test.
        # Positive scalar rescaling keeps the numerical proposal in range.
        if b >= 8 and preconditioned_pd(A, max(D.bit_length(), lo.bit_length(), hi.bit_length())):
            continue
        status = ball_psd(A)
        if status != 'PASS':
            return status, label
    return 'PASS', 'both'


def congruence_pd(A, C):
    """Certify C* A C positive definite by strict Hermitian diagonal dominance.

    C need not be trusted or assumed invertible: a positive definite C* A C
    proves C is injective, hence invertible (square), and A is positive definite.
    """
    from flint import acb_mat
    B = C.conjugate().transpose() * acb_mat(A) * C
    for i in range(len(A)):
        diag = B[i,i].real
        radius = sum((abs(B[i,j]) for j in range(len(A)) if j != i), 0)
        if not diag.is_finite() or not radius.is_finite() or not diag > radius:
            return False
    return True


def preconditioned_pd(A, scale_bits):
    from flint import acb, acb_mat
    try:
        import numpy as np
    except ImportError:
        return False  # the rigorous Schur fallback does not need NumPy
    scale = 1 << scale_bits
    B = [[v / scale for v in row] for row in A]
    try:
        M = np.array([[complex(float(v.real.mid()), float(v.imag.mid())) for v in row]
                      for row in B], dtype=np.complex128)
        if not np.isfinite(M).all():
            return False
        L = np.linalg.cholesky(M)
        R = np.linalg.solve(L.conjugate().T, np.eye(len(A)))
        if not np.isfinite(R).all():
            return False
        # Binary floating-point values become exact dyadic input to Arb.
        C = acb_mat([[acb(float(v.real), float(v.imag)) for v in row] for row in R])
        return congruence_pd(B, C)
    except (np.linalg.LinAlgError, OverflowError, ValueError, ZeroDivisionError):
        return False


def verify_at_precision(data, D, lo, hi, bits, progress=None):
    from flint import acb, ctx
    b, q, t, p, d, H, P, C, eta, flips, S = data
    # eta_hat is shared by every block. Exact sparse flip formula avoids b^2 DFTs.
    with ctx.workprec(bits):
        eta_hat = group_dft(eta, p, d)
        roots = [(acb(-2*j)/p).exp_pi_i() for j in range(p)]
        powers = [p**j for j in range(d)]
        used = sorted({x for row in flips for cell in row for x in cell})
        digits = {x: [(x//s) % p for s in powers] for x in used}
        for k in range(1, q):
            kd = [(k//s) % p for s in powers]
            correction = {x: eta[x]*roots[sum(a*c for a,c in zip(kd, digits[x])) % p] for x in used}
            F = [[H[i][j]*(eta_hat[k] - 2*sum((correction[x] for x in flips[i][j]), acb(0)))
                  for j in range(b)] for i in range(b)]
            status, side = check_frequency(F, D, lo, hi)
            if status != 'PASS':
                return status, dict(frequency=k, checked_side=side, precision_bits=bits)
            if progress and (k % 1000 == 0 or k == q-1):
                progress(k, q-1, bits)
    return 'PASS', dict(frequencies_checked=q-1, precision_bits=bits)


def verify(r, precision=128, max_precision=2048, progress=None):
    require(type(precision) is int and precision >= 32, 'precision must be >= 32 bits')
    require(type(max_precision) is int and max_precision >= precision, 'max_precision < precision')
    D, lo, hi = bounds(r)
    data = border_data(r)
    K, weights = dc_gram(data)
    ok, side = check_integer_bounds(K, D, lo, hi, weights)
    if not ok:
        return 'FAIL', dict(frequency=0, checked_side=side, arithmetic='exact_integer')
    bits = precision
    while True:
        status, details = verify_at_precision(data, D, lo, hi, bits, progress)
        if status != 'INCONCLUSIVE' or bits >= max_precision:
            return status, details
        bits = min(2*bits, max_precision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate', type=Path)
    parser.add_argument('--precision', type=int, default=128)
    parser.add_argument('--max-precision', type=int, default=2048,
                        help='precision ceiling, not time/memory limit; inconclusive at ceiling')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    try:
        import flint
        import sys
        r, digest = read_certificate(args.certificate)
        def progress(k, total, bits):
            print(json.dumps(dict(event='progress', frequency=k, total=total, precision_bits=bits)), file=sys.stderr, flush=True)
        status, details = verify(r, args.precision, args.max_precision,
                                 progress if args.progress else None)
        out = result_record(r, digest, status, 'Arb_group_Fourier_and_exact_DC',
                            python_flint_version=flint.__version__, **details)
        code = {'PASS': 0, 'FAIL': 1, 'INCONCLUSIVE': 3}[status]
    except (KeyboardInterrupt, MemoryError) as e:
        out, code = dict(status='INCONCLUSIVE', reason=type(e).__name__), 3
    except Exception as e:
        out, code = dict(status='ERROR', reason=type(e).__name__ + ': ' + str(e)), 2
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
