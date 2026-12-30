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

Watch the [26-second video](rotation.mp4) or the [looping GIF](rotation.gif).
Both videos in this guide are silent with on-screen captions.

Take the first two modes of the planted chain as a separate two-dimensional
example.
Its matrix has rows `(-0.2, 0)` and `(1, -0.4)`.
Hide it with a clockwise rotation through 45 degrees.
This gives a fixed matrix `A` with rows `(0.2, -0.6)` and `(0.4, -0.8)`.

The columns `q1` and `q2` of the rotation matrix `Q` are perpendicular unit
vectors.
In their coordinates, `T = Q' * A * Q`.
The entry `T[1, 2]` is the component of `A * q2` along `q1`.
After a 45-degree clockwise turn, `A * q2 = -0.4 * q2`.
The backward link vanishes while the forward link `T[2, 1]` equals one.
This turn illustrates the change of basis used in the fit.
The optimizer in the 12-mode example searches over many possible rotations.

## Watch the fit

Watch the [35-second video](hidden-chain.mp4) or the [looping GIF](hidden-chain.gif).

| Time | What to look for |
| --- | --- |
| 0:00 | Column 1 is the source. Its first forward link is in row 2. |
| 0:07 | Slashes and crosses mark the two penalties, weighted equally. |
| 0:14 | The input stays fixed as the basis changes. The step counter speeds up as the fit converges. |
| 0:27 | Three signed columns of `Q` show how each mode combines the original variables. |

Step zero uses the selected run's initial random basis.
That is why its off-chain percentage differs from the input's.
The movie samples actual iterates from the best of 20 starts.
The small positive residual in this noiseless example gives no guarantee of
recovery on other matrices.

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
`make -C figures check` independently checks the bases, similarity transforms,
energy fractions, restart selection, masks and two-axis projections with
[a NumPy script](check_math.py).
The [rotation](rotation.py) and [chain](hidden_chain.py) scenes use Manim.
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
