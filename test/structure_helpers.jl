# Shared test helper: structure of a lower real Schur form.
using LinearAlgebra: det, tr

# Lower quasi-triangular: nothing above the first superdiagonal, and a nonzero
# superdiagonal entry only where a 2x2 block holds a nonreal pair.
function is_lower_quasi_triangular(T; tol)
    n = size(T, 1)
    all(abs(T[i, j]) <= tol for j in 1:n for i in 1:n if j >= i + 2) || return false
    i = 1
    while i < n
        if abs(T[i, i + 1]) > tol
            # 2x2 block (i, i+1): must hold a complex-conjugate pair
            B = T[i:(i + 1), i:(i + 1)]
            (tr(B)^2 - 4 * det(B)) < 0 || return false
            i + 2 <= n && abs(T[i + 1, i + 2]) > tol && return false  # blocks cannot overlap
            i += 2
        else
            i += 1
        end
    end
    return true
end

# Diagonal blocks of a lower quasi-triangular T: start indices of 2x2 blocks and the
# indices of 1x1 blocks.
function schur_blocks(T; tol)
    n = size(T, 1)
    pairs = Int[]
    singles = Int[]
    i = 1
    while i <= n
        if i < n && abs(T[i, i + 1]) > tol
            push!(pairs, i)
            i += 2
        else
            push!(singles, i)
            i += 1
        end
    end
    return pairs, singles
end
