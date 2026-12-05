"""Exact decoding and integer semidefinite checks; no floating-point arithmetic.

The matrix semantics are specified in MATHEMATICS.md. Do not replace explicit
checks by assert: validation must survive python -O.
"""
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zlib

if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)


class InvalidCertificate(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidCertificate(message)


def integer(x, name='integer'):
    if type(x) is int:
        return x
    if type(x) is str and re.fullmatch(r'-?(0|[1-9][0-9]*)', x):
        return int(x)
    raise InvalidCertificate(name + ': exact integer required (not float/bool)')


def natural(x, name, minimum=1):
    v = integer(x, name)
    require(v >= minimum, name + ': out of range')
    return v


def _pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, 'duplicate JSON key: ' + k)
        out[k] = v
    return out


def _bad_number(s):
    raise InvalidCertificate('noninteger JSON number: ' + s)


def read_certificate(path):
    raw = Path(path).read_bytes()
    r = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                   parse_float=_bad_number, parse_constant=_bad_number)
    require(type(r) is dict, 'certificate must be an object')
    natural(r['n'], 'n')
    bounds(r)
    return r, hashlib.sha256(raw).hexdigest()


def bounds(r):
    g = r['gram_bound']
    D, lo, hi = [integer(g[k], k) for k in ('Delta', 'ell', 'u')]
    require(D > 0 and 0 < lo <= hi <= 4 * lo,
            'require Delta > 0 and 0 < ell <= u <= 4 ell')
    return D, lo, hi


def signs(row, n):
    require(type(row) is str and len(row) == n and set(row) <= {'+', '-'},
            'invalid sign row')
    return [1 if c == '+' else -1 for c in row]


def is_prime(p):
    if p < 2:
        return False
    if p % 2 == 0:
        return p == 2
    return all(p % k for k in range(3, math.isqrt(p) + 1, 2))


def trim(a):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    return a


def poly_rem(a, b, p):
    a, b = trim(a), trim(b)
    if not b:
        raise ZeroDivisionError('zero polynomial')
    inv = pow(b[-1], -1, p)
    while len(a) >= len(b):
        v, k = a[-1] * inv % p, len(a) - len(b)
        for j in range(len(b)):
            a[k + j] = (a[k + j] - v * b[j]) % p
        a = trim(a)
    return a


def poly_mul(a, b, f, p):
    c = [0] * max(0, len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i + j] = (c[i + j] + x * y) % p
    return poly_rem(c, f, p)


def poly_pow(a, e, f, p):
    result = [1]
    while e:
        if e & 1:
            result = poly_mul(result, a, f, p)
        a = poly_mul(a, a, f, p)
        e >>= 1
    return result


def poly_sub(a, b, p):
    return trim([((a[i] if i < len(a) else 0) -
                  (b[i] if i < len(b) else 0)) % p
                 for i in range(max(len(a), len(b)))])


def irreducible(f, p):
    # Rabin criterion, tested at every proper-divisor index d/r, r prime.
    d = len(f) - 1
    factors = {r for r in range(2, d + 1) if d % r == 0 and is_prime(r)}
    checks = {d // r for r in factors}
    x = poly_rem([0, 1], f, p)
    h = x
    for i in range(1, d + 1):
        h = poly_pow(h, p, f, p)
        if i in checks:
            a, b = list(f), poly_sub(h, x, p)
            while b:
                a, b = b, poly_rem(a, b, p)
            if len(a) != 1:
                return False
    return h == x


def character(p, d=1, modulus=None):
    # Caller validates p and modulus. Encoding: low p-adic digit first.
    q = p ** d
    eta = [-1] * q
    eta[0] = 1
    if d == 1:
        for x in range(1, (p + 1) // 2):
            eta[x * x % p] = 1
    else:
        for x in range(1, q):
            a = [(x // p**i) % p for i in range(d)]
            c = poly_mul(a, a, modulus, p)
            eta[sum(v * p**i for i, v in enumerate(c))] = 1
    return eta


def border_data(r):
    require(r['schema'] == 'signmatrix.bordered.public.v1', 'wrong border schema')
    m = r['matrix']
    b, q, t, p, d = [natural(m[k], k) for k in ('b', 'q', 't', 'p', 'd')]
    rr = integer(m['r'], 'r')
    require(natural(r['n'], 'n') == b*q+t and 0 < t < b, 'border dimensions')
    require(p >= 3 and is_prime(p) and q == p**d, 'invalid prime power')
    f = [integer(x, 'modulus coefficient') for x in m['modulus']]
    require(len(f) == d+1 and f[-1] == 1 and all(0 <= x < p for x in f),
            'invalid monic modulus')
    require(irreducible(f, p), 'reducible field modulus')
    for k, value in {
        'group_kind': 'finite_field_additive',
        'base_kind': 'quadratic_character_eta_zero_plus_one',
        'core_entry_rule': 'a_ij(x-y)',
        'coupling_rule': 'first_t_stored_H_columns',
        'reverse_coupling_rule': 'transpose',
    }.items():
        require(m[k] == value, 'unsupported ' + k)
    require(len(m['hadamard_rows']) == b, 'Hadamard row count')
    H = [signs(row, b) for row in m['hadamard_rows']]
    require(all(sum(H[i][k]*H[j][k] for k in range(b)) == (b if i == j else 0)
                for i in range(b) for j in range(i+1)), 'H is not Hadamard')
    P = [row[:t] for row in H]
    if m['border_kind'] == 'all_one':
        C = [[1]*t for _ in range(t)]
    elif m['border_kind'] == 'hadamard_principal':
        C = [row[:t] for row in H[:t]]
    else:
        raise InvalidCertificate('unsupported border_kind')
    eta = character(p, d, f)
    require(len(m['flips']) == b, 'flips row count')
    flips, sums = [], []
    eta_sum = sum(eta)
    for i in range(b):
        require(len(m['flips'][i]) == b, 'flips column count')
        fi, si = [], []
        for j in range(b):
            pos = [integer(x, 'flip') for x in m['flips'][i][j]]
            require(len(set(pos)) == len(pos) and all(0 <= x < q for x in pos),
                    'invalid or duplicate flip')
            s = H[i][j] * (eta_sum - 2 * sum(eta[x] for x in pos))
            target = rr * ((b if i == j else 0) - sum(P[i][k]*P[j][k] for k in range(t)))
            require(s == target, 'row-sum identity does not hold')
            fi.append(pos)
            si.append(s)
        flips.append(fi)
        sums.append(si)
    return b, q, t, p, d, H, P, C, eta, flips, sums


def difference(x, y, moduli):
    stride, out = 1, 0
    for m in moduli:
        out += ((x // stride - y // stride) % m) * stride
        stride *= m
    return out


def _decompress(raw):
    obj = zlib.decompressobj()
    data = obj.decompress(raw) + obj.flush()
    require(obj.eof and not obj.unused_data and not obj.unconsumed_tail,
            'truncated or trailing zlib data')
    return data


def unpack(raw, count, bitorder):
    require(bitorder in ('little', 'big'), 'invalid bitorder')
    require(len(raw) == (count+7)//8, 'packed byte length mismatch')
    return [1 if (raw[i//8] >> (i%8 if bitorder == 'little' else 7-i%8)) & 1 else -1
            for i in range(count)]


def sequence(m):
    kind = m['kind']
    if kind == 'packed_signs':
        require(type(m['positive_bit']) is int and m['positive_bit'] == 1, 'positive_bit')
        shape = [natural(v, 'shape') for v in m['shape']]
        require(bool(shape), 'empty shape')
        raw = base64.b64decode(m['data'], validate=True)
        return unpack(_decompress(raw), math.prod(shape), m['bitorder'])
    if kind == 'flips':
        a = sequence(m['base'])
        ix = [integer(x, 'index') for x in m['indices']]
        require(len(set(ix)) == len(ix) and all(0 <= x < len(a) for x in ix), 'sequence flips')
        for x in ix:
            a[x] *= -1
        return a
    if kind in ('legendre', 'crt_character'):
        p = natural(m['p'], 'p')
        require(p >= 3 and is_prime(p), 'p must be an odd prime')
        a = character(p)
        if kind == 'legendre':
            v = integer(m.get('zero_sign', 1))
            require(v in (-1, 1), 'zero_sign')
            a[0] = v
            return a
        q = natural(m['q'], 'q')
        require(q >= 3 and q != p and is_prime(q), 'distinct odd CRT primes required')
        c = character(q)
        alpha, beta, gamma = [integer(m[k], k) for k in ('alpha', 'beta', 'gamma')]
        require(all(v in (-1, 1) for v in (alpha, beta, gamma)), 'CRT signs')
        return [gamma if x == 0 else alpha if x % p == 0 else beta if x % q == 0
                else a[x % p]*c[x % q] for x in range(p*q)]
    raise InvalidCertificate('unsupported sequence kind')


def _external(m, cert_path, root, hash_key):
    root = Path(root).resolve()
    name = m['file']
    require(type(name) is str and not Path(name).is_absolute(), 'relative file required')
    p = (Path(cert_path).resolve().parent / name).resolve()
    require(p.is_relative_to(root), 'external file outside --data-root')
    raw = p.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == m[hash_key], 'external file hash mismatch')
    return raw


def residual_rows(r, cert_path, root):
    require(r['schema'] == 'signmatrix.residual.public.v1', 'wrong residual schema')
    n, m = natural(r['n'], 'n'), r['matrix']
    kind = m['kind']
    if kind == 'sign_matrix_rows':
        require(m['shape'] == [n,n] and all(type(v) is int for v in m['shape']), 'shape')
        require(len(m['rows']) == n, 'row count')
        for row in m['rows']:
            yield signs(row, n)
    elif kind == 'sign_matrix_text_file':
        raw = _external(m, cert_path, root, 'sha256')
        require(len(raw) == n*(n+1), 'text byte count')
        for i in range(n):
            row = raw[i*(n+1):(i+1)*(n+1)]
            require(row[-1:] == b'\n', 'missing LF')
            yield signs(row[:-1].decode('ascii'), n)
    elif kind == 'packed_sign_matrix_file':
        require(type(m['positive_bit']) is int and m['positive_bit'] == 1, 'positive_bit')
        rb = natural(m['row_bytes'], 'row_bytes')
        require(rb == (n+7)//8, 'row_bytes mismatch')
        raw = _decompress(_external(m, cert_path, root, 'compressed_sha256'))
        require(len(raw) == n*rb, 'packed length mismatch')
        for i in range(n):
            yield unpack(raw[i*rb:(i+1)*rb], n, m['bitorder'])
    elif kind == 'group_circulant_matrix':
        moduli = [natural(v, 'group modulus') for v in m['group_moduli']]
        require(bool(moduli) and math.prod(moduli) == n, 'group dimensions')
        a = sequence(m['first_row'])
        require(len(a) == n, 'first-row length')
        for i in range(n):
            yield [a[difference(j, i, moduli)] for j in range(n)]
    else:
        raise InvalidCertificate('unsupported residual matrix kind')


def gram_from_sign_rows(rows, n):
    # AA^T, isospectral to A^TA for square A. XOR counts mismatched signs.
    packed = []
    for row in rows:
        require(len(row) == n and all(type(x) is int and x in (-1,1) for x in row),
                'invalid matrix entries')
        raw = bytearray((n+7)//8)
        for j, x in enumerate(row):
            if x == 1:
                raw[j//8] |= 1 << (j%8)
        packed.append(int.from_bytes(raw, 'little'))
    require(len(packed) == n, 'matrix row count')
    return [[n - 2*(packed[i]^packed[j]).bit_count() for j in range(n)] for i in range(n)]


def psd_integer(matrix):
    """Exact fraction-free symmetric Schur elimination, including singular PSD.

    Active matrix a = previous * current Schur complement. All positive pivots
    preserve inertia; zero diagonal of a PSD matrix must have zero row/column.
    divmod guards the exact-division invariant, never truncates silently.
    """
    n = len(matrix)
    require(all(len(row) == n for row in matrix), 'PSD matrix is not square')
    require(all(type(x) is int for row in matrix for x in row), 'PSD requires integers')
    require(all(matrix[i][j] == matrix[j][i] for i in range(n) for j in range(i)),
            'PSD matrix is not symmetric')
    a = [row[:] for row in matrix]
    previous = 1
    for k in range(n):
        pivot = a[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(a[i][k] != 0 for i in range(k+1, n)):
                return False
            continue
        for i in range(k+1, n):
            for j in range(i, n):
                numerator = pivot*a[i][j] - a[i][k]*a[j][k]
                value, remainder = divmod(numerator, previous)
                if remainder:
                    raise ArithmeticError('fraction-free exact division invariant failed')
                a[i][j] = a[j][i] = value
        previous = pivot
    return True


def check_integer_bounds(G, D, lo, hi, weights=None):
    n = len(G)
    w = [1]*n if weights is None else weights
    require(len(w) == n and all(type(x) is int and x > 0 for x in w), 'metric weights')
    for label, s, h in [('lower', 1, -lo), ('upper', -1, hi)]:
        A = [[s*D*G[i][j] + (h*w[i] if i == j else 0)
              for j in range(n)] for i in range(n)]
        if not psd_integer(A):
            return False, label
    return True, 'both'


def result_record(r, digest, status, method, **details):
    return dict(status=status, n=integer(r['n']), certificate_sha256=digest,
                claimed_gram_bound=r['gram_bound'], method=method,
                **details)
