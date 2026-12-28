# Goldman (2009) examples

> Written primarily by AI under human direction: GPT-6.1-Sol (drafted);
> Claude Opus 5.5 (revised). 2026-12-28.

These examples reconstruct models from Mark S. Goldman's
*Memory without Feedback in a Neural Network*, Neuron 61:621-634,
[DOI 10.1016/j.neuron.2008.12.012](https://doi.org/10.1016/j.neuron.2008.12.012).
The printed Figure 4 weights are exact. The Figure 3/6-style chains use newly
chosen bases because the original random realizations are unreported.
Page numbers below are the printed pages of that article.

Run from the repository root in the pinned Julia environment:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

`goldman2009.jl` defines the examples and analytic responses; including it
does not fit a model or write files. For the two-neuron feedforward case:

```julia
include("examples/goldman2009.jl")
using .Goldman2009, LinearAlgebra

W = Float64.(FIGURE4.B.W)
Q = U2 / sqrt(2)
T = Q' * W * Q
tau, t = 0.1, 0.2
r = exp(generator(W, tau) * t) * R0
paper_mode_amplitudes = Q' * r / sqrt(2)
```

## Source cases and reconstruction choices

| Example | Definition and status | Response convention |
| --- | --- | --- |
| Figure 4A, pure feedback | Exact printed weights `W=0.5*[1 1;1 1]` | `r0=2*e1`, dimensionless time `s=t/tau` |
| Figure 4B, functionally feedforward | Exact printed weights `W=0.5*[1 -1;1 -1]` | Same post-pulse state |
| Figure 4C, mixed interactions | Exact printed weights `W=[0.5 -0.3;0.5 -0.3]` | Same post-pulse state |
| Figure 3-style three-mode chain | Goldman's construction with a chosen rational rotation; original basis unreported | `r0=Q0*e1` |
| Figure 6-style long chain | Goldman's construction at n=100 and tau=0.1 seconds; newly drawn recorded basis | Same first-mode post-pulse state; analytic equal-weight readout |

Goldman's equation (2), p.633, with positive time constant tau, is
`tau * dr/dt = -r + W*r + a*x(t)`.
The Figure 4 matrices are read from the connection labels on p.626.
Their common orthonormal basis is `Q=[1 1;-1 1]/sqrt(2)`, giving lower factors
`T_A=diag(0,1)`, `T_B=[0 0;1 0]`, and `T_C=[0 0;0.8 0.2]`.
For Figures 3 and 6, the unit lower shift `J[i+1,i]=1` gives `W=Q0*J*Q0'`,
following Experimental Procedures on p.633.
The chosen three-mode basis `Q3=[-4 7 -4;1 -4 -8;-8 -4 1]/9` is an exact
determinant-one rational matrix: a new instance of the construction, not a
recovery of Goldman's unreported Figure 3 basis.
For the long chain, Haar sampling with an explicit RNG is our choice; the
article orthogonalizes random vectors but does not specify enough to identify
the original distribution or realization.

## Conventions

Rows are targets and columns are sources. In these examples we fit synaptic
weights `W`; simulate with the generator `(W-I)/tau`, including the leak.
Zero eigenvalues of `W` give decay rates `-1/tau`, not neutral dynamics.
For the real squared Schur penalty and diagonal-free chain/band masks,
fitting that generator has the same minimizers: the identity shift changes
no penalized entries and scaling by `1/tau` scales the loss by `1/tau^2`.
Absolute gradient tolerances and finite-budget trajectories can still differ.
This equivalence does not extend to entrywise L1, the mixed-degree complex
penalty, or the EPG objective.
Nor does it apply to the sampled transition `exp(generator(W, tau) * dt)`:
at positive `dt`, the ideal chain's transition is full lower triangular in
its planted basis. State which time representation your matrix uses.
Goldman's mode patterns have length sqrt(2); their plotted amplitudes are
unit-basis coordinates divided by sqrt(2). The feedforward case is defective,
so use the matrix exponential rather than an eigenvector inverse.
At size two the chain motif mask is empty: these cases explain coordinates
and dynamics, not an advantage of motif optimization.

## Fitting

`rotated_chain` builds the chains above in a chosen basis, and
`energy_fractions` and `sign_alignment` compare a fitted basis with the
planted one, up to column signs and without a permutation; see the package
README for `fit_motif` with explicit starts and solver settings.
The scripts behind our fitted three-mode comparison and the size-100 cohort
will come with the experiment code of the replication report.

`chain_modes(t/tau, 100)` gives the planted-mode amplitudes `z` after a pulse
into mode 1; neuron activity is `Q0 * z`. `equal_readout(t/tau, 100)` sums
the mode amplitudes. This is Goldman's analytic equation (1) reference, not
his optimized Figure 6C readout. It eventually decays.
