# Sign Matrix Database and Reproducibility Instructions

## 1. Database overview

The database contains certificates for 94,005 exceptional odd orders, with one JSON file for each order:

- 93,441 bordered additive-block constructions;
- 564 residual sign matrices.

For the residual matrices, the complete matrix is stored in `matrix.rows`, where `+` and `-` represent \(1\) and \(-1\), respectively.

The directory `data/scalar` contains the programs and data used for the scalar-criterion computation.

The `gram_bound` field in each JSON file records integer bounds corresponding to

```math
\ell I\preceq\Delta A^{\top}A\preceq uI.
```

The file `spectral_bounds_94005_20261106.csv` records the bounds actually used in the completed verification.

The `bound_source` field distinguishes two cases:

- `recomputed`: 93,989 certificates with recomputed rigorous spectral bounds;
- `verified_stored`: 16 certificates whose original stored bounds were independently checked using Arb interval arithmetic.

All 94,005 orders passed the corresponding verification procedures. Only order 3 satisfies \(u=4\ell\); all remaining orders satisfy \(u<4\ell\). The recomputed bounds need not coincide with the original bounds stored in the JSON files.

## 2. Required files

The complete reproducibility package consists of:

- the verification programs and documentation;
- `requirements.txt`;
- `SHA256.json`;
- `spectral_bounds_94005_20261106.csv`;
- `data/scalar/`;
- all matrix certificates.

The matrix certificates are distributed in ten ZIP archives:

- `certificates_001.zip` through `certificates_009.zip`;
- `residual_all.zip`.

These archives contain their original relative paths under `data/`. To reconstruct the uncompressed database, extract all archives directly into the directory containing this README, without introducing an additional `data/` directory.

No separate certificate for order 10,249 is required.

Alternatively, the verification programs can read the certificates directly from the ZIP archives without extracting the entire database.

Historical search logs, intermediate proof directories, and other development files are not required for reproduction.

The SHA-256 manifest is provided to check file integrity. Hash verification alone does not establish the spectral inequalities.

## 3. Verification environment and individual checks

The optimized spectral verification was performed using Python 3.12.14 and NumPy 2.3.5.

The required dependency can be installed in a separate Python environment using:

```bash
python -m pip install numpy==2.3.5
```

All commands below should be executed from the directory containing this README.

Do not use `python -O`, since some integer-range and input-validity checks rely on Python assertions.

Examples of individual verification commands are:

```bash
python verify.py 19
python verify.py --all

python verify.py 19 --spectral
python verify.py 11 --spectral

python verify.py 3 --exact-gram
```

The first two commands check file integrity, hashes, and construction parameters. They do not establish the spectral bounds. The `--all` option requires the complete extracted database.

The `--spectral` option recomputes rigorous spectral bounds. For bordered matrices, the verification uses the Fourier decomposition. For residual matrices, the program first checks any available decomposition and otherwise uses integer residual bounds for the complete matrix.

The `--exact-gram` option verifies the stored bounds by exact rational positive-semidefiniteness tests. It provides a reference verification method but may be computationally expensive for large matrices.

## 4. Complete optimized spectral verification

To attempt spectral verification for all 94,005 exceptional orders, run:

```bash
python -u Actual_Optimized_Verifier/batch_spectral.py --root . --output reproduce_results --workers 1 --timeout 0 --memory-gib 0
```

The option `--workers 1` processes one order at a time. The number of workers may be increased according to the available computational resources.

The options `--timeout 0` and `--memory-gib 0` disable the program's per-order time limit and per-process memory limit, respectively. The computation remains subject to the physical resources of the machine.

The default settings are a timeout of 600 seconds per order and a memory limit of 3 GiB per process. The memory-limiting mechanism applies only to POSIX systems.

### Verification directly from ZIP archives

To avoid extracting the complete database, place all ten certificate archives in a directory named, for example, `certificate_archives/`, and run:

```bash
python -u Actual_Optimized_Verifier/batch_spectral.py --root . --archive-root certificate_archives --output reproduce_results --workers 1 --timeout 0 --memory-gib 0
```

In this mode, the certificates are read from the archives as required, and their original SHA-256 hashes are checked.

The program also supports the earlier directory structure in which residual JSON files are stored separately outside the archives.

### Verification output

The output directory contains:

- `results.jsonl`: verification status, spectral bounds, certificate hashes, and computation times for individual orders;
- `progress.json`: overall verification progress.

The computation can be resumed by running the same command again. The option `--retry-nonpass` can be used to repeat unsuccessful or inconclusive checks.

Only a status of `pass` indicates that rigorous spectral bounds have been obtained.

The following statuses do not constitute successful verification:

- `timeout`;
- `memory_limit`;
- `worker_exit`;
- `error`;
- `inconclusive`.

To verify the strict condition number bound, the resulting integers must additionally satisfy \(u<4\ell\) for every order other than 3.

## 5. Supplementary Arb verification for 16 orders

For 16 orders, the Fourier enclosures obtained in the original optimized computation were too wide to establish the required inequalities.

The original stored bounds for these orders were subsequently verified using Arb interval arithmetic and an exact computation of the zero-frequency block.

The verification environment was:

- Python 3.13;
- python-flint 0.9.0;
- NumPy 2.3.2.

The dependencies can be installed in a separate Python environment using:

```bash
python -m pip install python-flint==0.9.0 numpy==2.3.2
```

For example:

```bash
python Original_Bounds_Verifier/verify_bordered.py data/bordered/all_orders_json/n_0005195.json --precision 128 --max-precision 128
```

This command requires the corresponding JSON certificate to be extracted.

The complete list of the 16 orders, together with the corresponding batch verification instructions, is provided in:

`Original_Bounds_Verifier/README.md`

A result of `PASS` establishes the validity of the original stored bounds. A result of `INCONCLUSIVE` indicates that the chosen precision is insufficient.

Incomplete computations, insufficient precision, and abnormal program termination must not be interpreted as successful verification.

## 6. Reproducibility and version information

Different NumPy or LAPACK environments may produce different candidate bases and, consequently, different rigorous spectral bounds.

The objective of reproduction is to establish valid spectral inequalities for the same matrix certificates, rather than to obtain identical numerical endpoints.

The file `spectral_bounds_94005_20261106.csv` preserves the results of the original completed verification. It is not automatically overwritten by subsequent computations.

The compatibility revisions made for public release concern command dispatch, archive reading, execution options, and version records. The Fourier error propagation, integer residual calculations, zero-frequency computations, Arb verification, and acceptance criteria remain unchanged.

The current execution signature includes the principal verification program, the optimized computational routines, and the scheduling, archive-reading, and result-merging programs.

Earlier execution signatures did not cover all optimized computational files and should therefore not be used to resume computations under the current version. A new output directory should be used for reproduction.

The original certificate contents, recorded spectral bounds, and verification kernels have been preserved. The SHA-256 manifest has been updated to correspond to the current release of the verification programs and documentation.

## 7. Associated manuscript

These computational materials accompany:

**Yuhui Zhang, Improved Asymptotics and Explicit Thresholds for Sign Matrix Condition Numbers.**

The original manuscript was submitted to arXiv on November 9, 2026.

The computational verification supports the finite-order component of the result

```math
\sup_{n\geqslant1}\kappa(n)=2,
```

with equality attained only at order 3.

Comments, corrections, and independent verification results are welcome.
