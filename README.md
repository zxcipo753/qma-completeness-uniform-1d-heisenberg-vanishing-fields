# QMA-completeness of uniform Heisenberg chains with vanishing field perturbations

**Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu**  
Preprint · December 26, 2026

[Paper](main.pdf) · [LaTeX source](main.tex) · [Exact checks](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/qma-completeness-uniform-1d-heisenberg-vanishing-fields)

## Result

On an open chain of $N$ qubits, fix the sign $s$ and put the same exchange on every bond.

```math
H_s(h)=s\sum_{j=1}^{N-1}(X_jX_{j+1}+Y_jY_{j+1}+Z_jZ_{j+1})
       +\sum_{j=1}^N h_j\cdot\sigma_j .
```

The input lists rational field vectors and rational thresholds $a<b$. Deciding whether the **total ground energy** is at most $a$ or at least $b$ is QMA-complete with an inverse-polynomial promise gap. The following restrictions each suffice for every fixed rational $0<\eta\le 2$, including at the endpoints. Field norms are Euclidean and the exchange is in Pauli units.

| Exchange | Field restriction at each site | Sufficient fixed norm bound |
| --- | --- | --- |
| Ferromagnetic, $s=-1$ | $\lVert h_j\rVert_2\le N^{-2+\eta}$ | Any positive constant |
| Antiferromagnetic, $s=+1$ | $\lVert h_j+4e_z\rVert_2\le N^{-2+\eta}$ | Any constant strictly above four |

A field bound of five works for both signs. The fields can vary from site to site. The result leaves open a radius $C/N^2$ with fixed $C$, an antiferromagnetic bound of four, and a constant decision gap.

## Reading the proof

Theorem 1 gives the field bounds. The reduction runs in the opposite order to the lemmas in the paper.

| Step | Construction |
| --- | --- |
| Lemma 5 | Weighted occupation spaces encode an eight-state chain as a qubit chain with XYZ bonds. |
| Lemma 4 | A dimer and a fourth-order interaction reduce all bond ranks to at most two. |
| Lemma 3 | A two-spin ground space accommodates different incident planes. One mediator per edge then yields uniform $-(XX+YY)$ exchange with polynomially bounded fields. |
| Lemma 2 | Separating the logical spins controls both the field variations and the density interaction in the uniform Heisenberg chain. |

Section 6 gives the history-length-dependent penalties for the eight-state source, tracks the scalar offsets and decision thresholds, and proves QMA membership. The argument builds on the [eight-state theorem](https://doi.org/10.26421/QIC13.9-10-1) and the [occupation encoding of Gharibian, Karaiskos and Rudolph](https://arxiv.org/abs/2612.40049).

## Reproduction

Build the paper from this directory with [Tectonic](https://tectonic-typesetting.github.io/). The references are part of the source.

```sh
tectonic main.tex
```

The checks use Python and SymPy. One tested environment uses Python 3.13.5 and SymPy 1.14.0. With that Python available, the following commands create an isolated environment and run both sets of checks.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install sympy==1.14.0
python3 -I -B -W error verify.py
CHECK_K4=1 python3 -I -B -W error verify.py
```

Each run ends with `All finite checks passed.` The script uses assertions, exact arithmetic and no external data.

- The doublet calculation checks the kernel, spectrum, 16 Gram entries and the **square** of the oriented volume. The signed $+i$ identity is proved in §3.2. The script also checks 392 planar frame cases and five mediator matrices.
- At lengths 13, 17, 71 and 97 it checks Dirichlet extensions, pivots, adjacent minors and endpoint fields. At 13 and 17 it also tests both signs on every bit string, free compressions in each logical sector, and center lowering and occupation on disjoint supports.
- The default run checks grouped sums, error bounds, rounding, offsets and thresholds for $N=131105$. The optional run adds $N=270401$. These are scalar calculations. They do not construct the many-spin Hamiltonians.
- Further checks cover the dimer response, a symbolic fourth-order edge, a shared-terminal example, the eight eigenvectors and overlaps, 64 moment nodes and 16,384 interpolation nodes.

The proof of the uniform bounds, the treatment of arbitrary overlaps and particle numbers, and the complexity reduction are analytic. The verifier does not run an end-to-end reduction on arbitrary inputs.

## Citation and licensing

Qian Peng and Peiwei Wu. *QMA-completeness of uniform Heisenberg chains with vanishing field perturbations*. Preprint, December 26, 2026. See [CITATION.cff](CITATION.cff) for machine-readable citation data.

The [license file](LICENSE) contains CC BY 4.0 for the manuscript and documentation and the MIT License for the verifier.

## Lean 4 Companion Archive (`v1.0.1`)

`heisenberg-uniform-qma-lean4-v101.tar.gz` provides a partial Stage-1 Lean 4 formalization archive covering 96 verified structural root theorems (zero `sorry`, standard axioms only); the complete analytic proof remains in `main.tex` / `main.pdf`.
