using SafeTestsets

# Minimal suite: the tests that guard the correctness of the public calls.
@time @safetestset "losses and masks" include("test_losses.jl")
@time @safetestset "gradients and adapter" include("test_gradient.jl")
@time @safetestset "explicit complex Schur penalty" include("test_complex_penalty.jl")
@time @safetestset "lower Schur baseline" include("test_baseline.jl")
@time @safetestset "greedy Schur baseline" include("test_greedy.jl")
@time @safetestset "mixed-block greedy Schur baseline" include("test_greedy_blocks.jl")
@time @safetestset "PyManopt 2.2.1 ports" include("test_pymanopt_port.jl")
@time @safetestset "entrywise L1 sparsification" include("test_entry_l1.jl")
@time @safetestset "BandSearch controller and fit" include("test_band_search.jl")
@time @safetestset "BestSplit and Blockify" include("test_blockify.jl")
@time @safetestset "ring-order recovery error" include("test_permutation.jl")
@time @safetestset "EPG objective and fit" include("test_epg_fit.jl")
@time @safetestset "known 5x5 examples" include("test_five_by_five.jl")
@time @safetestset "Goldman (2009) example" include("test_goldman2009.jl")
