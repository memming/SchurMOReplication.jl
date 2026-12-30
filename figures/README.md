# A chain hidden in a dense matrix

> Written primarily by AI under human direction: GPT-6.3-Astra (drafted, figures). 2026-12-30.

The [README example](../README.md#usage) starts with twelve modes.
Each mode acts on itself and, except for the last, on its successor.
A random rotation hides that chain in a dense matrix `A`.
SchurMO searches for an orthogonal basis `Q` in which the same operator
has the desired pattern, `T = Q' * A * Q`.

In the [three views of the matrix](visual-abstract-readme.pdf),
square area represents the absolute value of an entry on a common scale.
Color marks its position relative to the chain, regardless of sign.
The percentage is the sum of **squared** entries outside the two chain
diagonals divided by the sum of all squared entries.
An orthogonal change of basis preserves the denominator.
The default [lower Schur form](../src/baseline.jl) still allows links
that skip modes.
Its ordering can depend on the numerical libraries in use.

The [penalty maps](motif-masks.pdf) show six-mode examples.
Arrows connect distinct modes where a link can occur without penalty.
The periwinkle diagonal marks self-interactions and teal marks those links.
Slashes mark the Schur term and crosses mark the motif mask.
For a real spectrum, the Schur term penalizes backward links.
The chain and band masks penalize forward jumps longer than one and two
steps, respectively.
For a proposed split, the objective penalizes links between the two groups
in both directions and leaves each diagonal block free.

## Rotate two axes

Watch the [18-second video](rotation.mp4) or the [looping GIF](rotation.gif).
Both videos in this guide are silent with on-screen captions.

Take the first two modes of the planted chain as a separate two-dimensional
example.
Its matrix has rows `(-0.2, 0)` and `(1, -0.4)`.
Hide it with a clockwise rotation through 45 degrees.
This gives a fixed matrix `A` with rows `(0.2, -0.6)` and `(0.4, -0.8)`.

The columns `q1` and `q2` of the rotation matrix `Q` are perpendicular unit
vectors.
In their coordinates, `T = Q' * A * Q`.
The left Hinton diagram holds `A` fixed while the right one shows `T`.
Both use the same area scale, so the two diagrams match at the start.
The arrows below each matrix show links between distinct coordinates.
The entry `T[1, 2]` is the component of `A * q2` along `q1`.
The dashed segment has length `abs(T[1, 2])` in the unit circle.
The area of the dark square on the right is proportional to that length.
After a 45-degree clockwise turn, `A * q2 = -0.4 * q2`.
The backward link vanishes while the forward link `T[2, 1]` equals one.
This turn illustrates the change of basis used in the fit.
The optimizer in the 12-mode example searches over many possible rotations.

## Watch the fit

Watch the [video (1 min 27 s)](hidden-chain.mp4) or the [looping GIF](hidden-chain.gif).

| Time | What to look for |
| --- | --- |
| 0:00 | Column 1 is the source. Its first forward link is in row 2. |
| 0:07 | Slashes and crosses mark the two penalties, weighted equally. |
| 0:14 | The input stays fixed as the basis changes. The step counter speeds up as the fit converges. |
| 0:27 | Compare the entry in row 2, column 1 of `A` with the same position in `T`. |
| 0:34 | Read each bar as one neuron's weight in a mode. Compare the fifth bar in both modes. |
| 0:43 | Follow one pair of neurons, then see all 144 terms combine into one arrow. |
| 1:00 | Reverse two mode axes. The two links shown change sign while `A` stays fixed. |
| 1:13 | Activate neuron 5. Its contribution through the first link is the same either way. |

Step zero uses the selected run's initial random basis.
That is why its off-chain percentage differs from the input's.
The movie samples actual iterates from the best of 20 starts.
The small positive residual in this noiseless example gives no guarantee of
recovery on other matrices.

### What does one arrow tell us?

Imagine that each of the 12 input variables represents a neuron.
If we want the weight from neuron 1 to neuron 2, we read `A[2, 1]`.
Now look at the same position in `T`.
It tells us how strongly activity in **mode** 1 drives **mode** 2.
Each mode is a pattern of activity across all 12 neurons.
For instance, neuron 5 has a positive weight in the first pattern
and a negative weight in the second.

To get the mode link, weight every column of `A` by the corresponding
bar in mode 1 and every row by the corresponding bar in mode 2.
For example, the weight from neuron 3 to neuron 2 contributes
`q2[2] * A[2, 3] * q1[3]`.
In this fit the two bars are negative and the entry of `A` is positive.
Their product contributes about `+0.230`.
Add the contributions from all 144 entries to get `T[2, 1] = q2' * A * q1`.
All 144 terms are nonzero in this example.
The one arrow summarizes the whole sum.
It cannot tell us which pair of neurons has a synapse.

Even the sign of that arrow depends on a choice.
A mode gives us an axis, and we can choose which end to call positive.
Reverse every bar in modes 1 and 3, keeping the other ten modes fixed.
The links from 1 to 2 and from 2 to 3 both change sign.
The link from 3 to 4 also changes sign, beyond the three modes shown.
Each of these links has exactly one reversed endpoint.

Now give neuron 5 one unit of activity and set the others to zero.
Its contribution to mode 1 is the fifth bar, `q1[5]`.
The part that reaches mode 2 through the first link is
`T[2, 1] * q1[5]`.
In the first description both factors are positive.
In the second both are negative.
The product is the same, about `+0.477` in both cases.
Mode 2's self-interaction adds about `+0.174`.
Including all terms, the total reaching mode 2 is about `+0.651` either way.
With all 12 modes, both descriptions give the same input weights and fit.
A positive mode link alone cannot establish that a synapse is excitatory.

To check this, let `D` be diagonal with minus signs in positions 1 and 3
and plus signs elsewhere.
Two sign reversals keep `Q * D` in the rotation group.
The transformed weights become `D * T * D`.
Their magnitudes stay fixed, so the squared penalties stay fixed too.
Reconstructing the input gives
`(Q * D) * (D * T * D) * (Q * D)' = Q * T * Q'`
because each pair of sign reversals cancels.
For an exact Schur form with distinct real eigenvalues in a fixed order,
sign choices are the only ambiguity in the basis.
That uniqueness result need not hold for an approximate fit.
See [What a fitted representation can identify](../report/schurmo_core.tex).

## Rebuild

After [installing the Julia project](../README.md#installation),
run the following from the repository root.

```sh
make -C figures
```

The build uses Julia 1.12, uv, Manim Community 0.22.1, FFmpeg with libx264,
Poppler's `pdftocairo`, and a TeX installation with
[the report's dependencies](../report/), standalone, TikZ, dvisvgm,
Lato and Libertinus.
uv supplies Python 3.12 and Manim.
`make -C figures stills` builds two vector PDFs and 300 dpi PNGs
in landscape and narrow layouts.
`make -C figures rotation` renders the two-axis example.
`make -C figures movie` renders the 12-mode fit.
Each produces a 1080p60 video and an 800-pixel GIF.
Intermediate files stay in `.tmp/build/`.

The [Makefile](Makefile) extracts the setup and chain fit from the README.
[The Julia exporter](export.jl) reruns the selected start with increasing
iteration limits and checks that the last basis and matrix match the fit.
`make -C figures check` uses [NumPy](check_math.py) to verify the bases,
similarity transforms, energy fractions, restart selection and masks.
It also checks the two-axis projections, the sum of all 144 terms
and both sign choices for the single-neuron input.
The [rotation](rotation.py) and [chain](hidden_chain.py) scenes use Manim.
Both use the same [Hinton diagrams](hinton.py) with outlines inside the squares.
They share [colors](palette.py) with the logo and [TikZ figures](style.tex).
[The drawing code](visuals.py) sets matrix scales, labels and arrow directions.

## Wordmark

The five tiles in the [logo](logo.svg) depict three self-interactions and
the two forward links between them.
[The lettering script](logo.py) uses Abductype 1.0.3 by Memming Park.
The SVG has a transparent background and needs no installed font.
Use the same file on light and dark backgrounds.
Only rebuilding the logo requires a separate Abductype checkout.

```sh
make -C figures logo ABDUCTYPE=/absolute/path/to/abductype
```
