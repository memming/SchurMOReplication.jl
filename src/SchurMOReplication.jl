"""
    SchurMOReplication

Independent Julia replication of SchurMO (Schur Manifold Optimization,
arXiv:2612.02840): find an orthogonal basis `Q` whose transformed matrix
`T = Q' * A * Q` is close to a lower Schur form with a prescribed motif. This is not
the authors' code. See `README.md` in the repository for usage.

Sections, appendices, algorithms and tables cited in comments and docstrings ("the
paper") are those of arXiv:2612.02840v1.

Conventions: lower Schur form throughout; masks penalize entries of `T`; the public
gradient is the ambient (Euclidean) gradient with respect to `Q`. With an active
`ComplexSchurPenalty` absolute term (`lambda > 0`, `w > 0`), at a zero first-superdiagonal
entry it is the chosen ambient subgradient with `sign(0) = 0`, not necessarily a
derivative there.
The default penalty is `RealSchurPenalty()`.
"""
module SchurMOReplication

import CSV
import Dates
import LinearAlgebra
import Manifolds
import ManifoldsBase
import Manopt
import SHA

using LinearAlgebra: I, det, mul!, norm, schur

export ComplexSchurPenalty, LieIdentityTransport, PyManoptAdaptiveLinesearch, PyManoptBacktrackingLinesearch,
    RealSchurPenalty, SolverOptions, band_mask, band_score_loss_tol, band_search, best_split,
    blockify, chain_mask, circular_band_mask, cyclic_kendall_error, entry_l1_egrad, entry_l1_losses, epg_egrad,
    epg_givens_probe, epg_losses, fit_entry_l1, fit_epg, fit_motif,
    greedy_permutation, greedy_schur, greedy_schur_blocks, load_epg_raw, lower_schur,
    motif_egrad, motif_endpoint_status, motif_losses, motif_score, select_lowest_final_loss,
    select_lowest_rounded_loss, selected_restart, sparsity_metrics, verify_epg_export

include("motif.jl")
include("baseline.jl")
include("greedy.jl")
include("greedy_blocks.jl")
include("fit.jl")
include("entry_l1.jl")
include("band_search.jl")
include("blockify.jl")
include("epg.jl")
include("permutation.jl")
include("epg_fit.jl")
include("epg_probe.jl")

end
