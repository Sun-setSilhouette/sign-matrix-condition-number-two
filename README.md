# Improved Asymptotics and Explicit Thresholds for Sign Matrix Condition Numbers

**Author:** Yuhui Zhang (Tsinghua University)

## Main results

This manuscript presents an independent proof of the sharp uniform bound

```math
\sup_{n\geqslant1}\kappa(n)=2,
```

where $\kappa(n)$ denotes the minimum spectral condition number among real sign matrices of order $n$.

Moreover,

```math
\kappa(n)<2\qquad(n\neq3),
```

with equality attained only at order $3$.

The proof combines probabilistic estimates, explicit Hadamard order thresholds, structured matrix constructions, and rigorous computational verification of the remaining finite range.

## Manuscript status

This repository contains the original manuscript submitted to arXiv on November 9, 2026, which has not yet been publicly announced there.

The proof was developed independently of the subsequent result by Matias Andia recorded in OpenProblemsInNLA on November 23, 2026.

## Computational materials

The finite-order verification covers 94,005 exceptional odd orders, including 93,441 bordered additive-block constructions and 564 residual sign matrices.

The accompanying computational dataset, spectral certificates, and verification programs are being prepared for public release. These materials are not yet publicly available, and the computational part of the proof cannot currently be independently reproduced from this repository alone.

## AI assistance

AI assistance was used in the development of mathematical arguments, computational searches, verification procedures, and manuscript preparation.

The author takes responsibility for the mathematical claims and the accompanying computational results.

## Related open problem

[IS-04 — A condition number of two for a sign matrix in every dimension](https://github.com/ajt60gaibb/OpenProblemsInNLA/tree/main/eigenvalues-and-inverse-problems/IS-04)

## Feedback

Comments, corrections, and suggestions are welcome.
