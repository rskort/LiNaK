# Cell matrices, periodic boundaries, and distances

## Full cell representation

Let $H$ have lattice row vectors $\mathbf a,\mathbf b,\mathbf c$, with
origin $\mathbf o$. Cartesian and fractional coordinates satisfy

```{math}
:label: cell-transform
\mathbf r=\mathbf o+\mathbf sH,\qquad
\mathbf s=(\mathbf r-\mathbf o)H^{-1},\qquad V=|\det H|.
```

The metric is $G=HH^{\mathsf T}$: $\|\mathbf sH\|^2=\mathbf sG\mathbf s^{\mathsf T}$.
Cell lengths alone do not determine this metric for a tilted cell.
With lengths $a,b,c$ and angles $\alpha=\angle(\mathbf b,\mathbf c)$,
$\beta=\angle(\mathbf a,\mathbf c)$, $\gamma=\angle(\mathbf a,\mathbf b)$,
a conventional Cartesian embedding is

```{math}
H=\begin{pmatrix}
a&0&0\\
b\cos\gamma&b\sin\gamma&0\\
c\cos\beta&c(\cos\alpha-\cos\beta\cos\gamma)/\sin\gamma&c_z
\end{pmatrix},
```

where $c_z$ is the positive square root making the last row have length $c$.
Singular or geometrically inconsistent cells are invalid, not zero-volume
normalization cases.

## Wrapping versus minimum image

Primary-cell wrapping replaces periodic fractional components by
$s_\mu-\lfloor s_\mu\rfloor$. It preserves the periodic point but may separate
members of a molecule at the cell cut.

The minimum image displacement between two points solves a different problem:

```{math}
:label: exact-mic
\Delta\mathbf r_{\rm MIC}=\Delta\mathbf r-\mathbf n_*H,\qquad
\mathbf n_*=\underset{\mathbf n\in\mathcal P}{\arg\min}
\|\Delta\mathbf r-\mathbf nH\|.
```

$\mathcal P$ contains integer shifts only along periodic lattice directions.
The distance is $r=\|\Delta\mathbf r_{\rm MIC}\|$. In a diagonal orthorhombic
cell, componentwise rounding gives the closest image. Rounding fractional
coordinates independently in a general skew cell does **not** solve this
closest-vector problem in every case: the metric contains off-diagonal terms.

LiNaK retains complete matrices and uses ASE minimum image geometry for general
pair distances. Specialized orthorhombic kernels are restricted to compatible
geometry. The general path is not a diagonal approximation. Molecular centers
are first reconstructed with MIC bond vectors, then compared with periodic
distance geometry. See [molecular geometry](molecular-geometry.md).

## Maximum complete spherical RDF shell

Periodic copies of a point are separated by lattice translations. Define

```{math}
:label: lattice-inradius
\lambda_1(H)=\min_{\mathbf n\in\mathbb Z^3\setminus\{0\}}
\|\mathbf nH\|,\qquad r_{\rm safe}=\tfrac12\lambda_1(H).
```

This is the inradius of the lattice's Wigner–Seitz cell. For radii up to this
value, a sphere about the origin is a complete minimum-image shell, so its
ordinary Euclidean shell volume can normalize a uniform periodic reference.
Above it, parts of a spherical shell lie outside the MIC domain. Correcting
that geometry would require a different shell measure or estimator.

For changing cells, a single common RDF grid must respect the minimum safe
radius over all included frames. The shortest translation need not be one of
the three supplied basis vectors; integer combinations can be shorter.
A reduced lattice or a justified closest-vector enumeration is needed in the
general case. Testing only $a,b,c$ is insufficient for arbitrary cells.

The perpendicular cell heights are

```{math}
:label: cell-heights
h_a=\frac{V}{\|\mathbf b\times\mathbf c\|},\quad
h_b=\frac{V}{\|\mathbf c\times\mathbf a\|},\quad
h_c=\frac{V}{\|\mathbf a\times\mathbf b\|}.
```

Half the minimum height is a conservative lower bound on $r_{\rm safe}$,
because any nonzero translation has a nonzero integer projection onto at least
one reciprocal-plane direction. It is not generally the largest conventional
RDF radius.

## Worked tilted-cell example

For $a=13.8593$, $b=10.7354$, $c=40.7792$ Å and angles
$(90,90,97.4176)^\circ$:

```{math}
H\simeq\begin{pmatrix}
13.8593&0&0\\
-1.38594239&10.64556137&0\\
0&0&40.7792
\end{pmatrix}\;\mathrm{Å}.
```

The shortest translation has length 10.7354 Å, so $r_{\rm safe}=5.3677$ Å.
The minimum height is approximately 10.64556137 Å, whose half is
5.32278068 Å. Current automatic RDF selection uses this smaller height bound
and, with requested bins of 0.05 Å, rounds the endpoint down to **5.30 Å**.
See [RDF limitations](../rdf.md) for explicit radii and coarse-bin behavior.

```{figure} ../_static/examples/tilted-cell.svg
:alt: Two-dimensional tilted cell with the conservative height circle and shortest-translation circle.

The height-based bound is conservative; the lattice translation sets the
largest complete conventional MIC sphere.
```

## Cartesian bins and surface restrictions

Cartesian bounds come from all cell vertices, not only diagonal entries. A
Cartesian bin can intersect a skewed cell in a polyhedron of varying volume.
LiNaK computes those intersections for density geometry; see
[spatial operations](spatial-operations.md). A scalar axis-relative surface
coordinate is not a distance to an arbitrarily oriented plane.

Some operations have narrower geometry support than generic MIC distances.
Potential analysis assumes a Cartesian-Z slab with Z decoupled from lateral
translations; lateral skew is supported. Interface registration similarly
requires a compatible lateral cell. These restrictions must not be inferred
away from the general availability of a full cell matrix.

Implementation: [cell geometry](../../src/linak/cell_geometry.py),
[RDF](../../src/linak/analysis/rdf.py), and
[entity distances](../../src/linak/analysis/entities.py).
References: [ASE and numerical methods](../reference/bibliography.md).
