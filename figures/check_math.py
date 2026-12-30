"""Independent checks for the README example, including every movie iterate."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from palette import LINK, OUTSIDE, SELF
from visuals import FACET, TURN, load_chain, motif_positions, percentage, roles, rotation, sides

data = load_chain()
A, Q, T = data["input"], data["basis"], data["iterate"]
n = len(A)
i, j = np.indices((n, n))
off = (i < j) | (i > j + 1)
assert_array_equal(data["reference"] != 0, ~off)
assert_array_equal(roles(n) == OUTSIDE, off)
assert_array_equal(roles(n) == LINK, i == j + 1)
assert_array_equal(roles(n) == SELF, i == j)
assert data["weight"] == 0.5

# Allow accumulated roundoff in the two products and the baseline Schur solve.
tol = 100 * n * np.finfo(float).eps
basis = np.vstack((Q, data["schur_basis"][None]))
matrices = np.vstack((T, data["schur"][None]))
transpose = basis.swapaxes(-1, -2)
assert_allclose(transpose @ basis - np.eye(n), 0, atol=tol)
assert_allclose(np.linalg.det(Q), 1, atol=tol, rtol=0)
assert_allclose(transpose @ A @ basis, matrices, atol=tol * np.linalg.norm(A), rtol=0)
energy = np.sum(A**2)
assert_allclose(np.sum(matrices**2, axis=(1, 2)), energy, rtol=tol)
assert_allclose(np.triu(data["schur"], 1), 0, atol=tol * np.linalg.norm(A))

# Check tiny residuals by summing their squares, not by subtracting from one.
outside = (T[:, off] ** 2).sum(axis=1)
assert_allclose(outside / energy, data["outside"], rtol=tol, atol=0)
displayed = np.stack((A, data["schur"], T[-1]))
shares = (displayed[:, off] ** 2).sum(axis=1) / energy
assert_allclose(shares, data["shares"], rtol=tol, atol=0)
assert_allclose(1 - shares, data["scores"], atol=tol, rtol=0)
assert shares[0] > shares[1] > shares[2] > 0
assert shares[2] < 1e-5  # Required for the published upper bound.
assert data["starts"] == len(data["loss"]) == len(data["valid"])
selected = np.argmin(np.where(data["valid"], data["loss"], np.inf))
assert selected + 1 == data["selected"]
assert_allclose(0.5 * outside[-1], data["loss"][selected], rtol=tol, atol=0)
# The outer square encodes magnitude. Both facets must stay inside its boundary.
scale = abs(matrices).max()
area = sides(matrices, scale) ** 2
assert area.max() <= 1
assert_allclose(area / area.max(), abs(matrices) / scale, rtol=tol, atol=0)
assert np.max(abs(FACET)) < 0.5
assert np.all(FACET[:, 0] + FACET[:, 1] > 0)

i, j = np.indices((6, 6))
assert_array_equal(data["chain"], i > j + 1)
assert_array_equal(data["band"], i > j + 2)
assert_array_equal(data["split"], (i < 3) != (j < 3))
for key in ("chain", "band", "split"):
    positions = motif_positions(data, key)
    assert_array_equal(positions == "selfterm", i == j)
    assert_array_equal(positions == "schur", (i < j) & (key != "split"))
    assert_array_equal(positions == "motif", data[key])
    assert_array_equal(
        positions == "linkterm", (i != j) & (data[key] == 0) & ((i > j) | (key == "split"))
    )

# The separate two-axis film turns at constant speed for six seconds at 60 fps.
assert_allclose(rotation(90), [[0, -1], [1, 0]], atol=tol, rtol=0)
turns = np.stack([rotation(angle) for angle in np.linspace(0, TURN, 361)])
pair = data["reference"][:2, :2]
fixed = turns[-1] @ pair @ turns[-1].T
assert_allclose(fixed, [[0.2, -0.6], [0.4, -0.8]], atol=tol, rtol=0)
transposed = turns.swapaxes(1, 2)
assert_allclose(transposed @ turns - np.eye(2), 0, atol=tol)
assert_allclose(np.linalg.det(turns), 1, atol=tol, rtol=0)
moving = transposed @ fixed @ turns
q1, q2 = turns[:, :, 0], turns[:, :, 1]
component = moving[:, 0, 1, None] * q1
assert_allclose(q2 @ fixed.T - moving[:, 1, 1, None] * q2, component, atol=tol, rtol=0)
assert np.all(np.diff(moving[:, 0, 1]) > 0)
assert_allclose(moving[-1], [[-0.2, 0], [1, -0.4]], atol=tol, rtol=0)
print(f"Checked {len(turns)} rotations and projections including both endpoints.")
print(f"{len(T)} bases checked, start {selected + 1} of {data['starts']}")
print("Off-chain energy fractions:", shares, "->", [percentage(v) for v in shares])
