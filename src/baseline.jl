# Naive baseline: the library's real Schur decomposition in the lower convention.

"""
    lower_schur(A)

Naive Schur baseline (paper Sec. 4): LAPACK's real Schur decomposition via
`LinearAlgebra.schur`, in its default eigenvalue order, converted to the lower
convention. Reverses both index orders of the upper factor and the column order
of the basis, so `A = Q * T * Q'` with `T` lower quasi-triangular.

Transposing the upper factor is not a conversion: that gives a Schur form of `A'`.
Returns `(Q = ..., T = ...)`.
"""
function lower_schur(A::AbstractMatrix{<:Real})
    F = schur(Matrix(A))
    order = reverse(axes(F.T, 1))
    return (Q = F.Z[:, order], T = F.T[order, order])
end
