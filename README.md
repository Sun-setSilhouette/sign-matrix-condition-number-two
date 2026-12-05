# Improved Asymptotics and Explicit Thresholds for Sign Matrix Condition Numbers

**Author:** Yuhui Zhang (Tsinghua University)

## Main result

This manuscript presents an independent proof of the sharp uniform bound

```math
\sup_{n\geqslant1}\kappa(n)=2,
```

where $\kappa(n)$ denotes the minimum spectral condition number among real sign matrices of order $n$.

Moreover,

```math
\kappa(n)<2\qquad(n\neq3),
```

with equality attained at order $3$.

The proof combines analytic estimates, explicit Hadamard order thresholds, and rigorous computational verification of the remaining finite range.

## Manuscript status

An earlier version of this manuscript was submitted to arXiv on November 9, 2026, and has not yet been publicly announced. This repository contains the revised manuscript, which remains subject to further revision.

The proof was developed independently of the subsequent result by Matias Andia recorded in OpenProblemsInNLA on November 23, 2026.

## Computational materials

The finite-order verification covers 94,005 exceptional odd orders, including 93,441 bordered additive-block constructions and 564 residual sign matrices.

The accompanying computational dataset, spectral certificates, and verification programs are being prepared for public release. The full dataset is not yet publicly available.

## AI assistance

The role of AI assistance in the research, computational verification, and manuscript preparation is described in the manuscript.

## Related open problem

[IS-04 — A condition number of two for a sign matrix in every dimension](https://github.com/ajt60gaibb/OpenProblemsInNLA/tree/main/eigenvalues-and-inverse-problems/IS-04)

Comments and suggestions are welcome.
