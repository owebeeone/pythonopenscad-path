# Python OpenSCAD Path

Path provides analytic curves, offsets, anchors and SVG/DXF conversion.
For modeling, use `pythonopenscad.path` and the
[Python OpenSCAD sweep guide](https://owebeeone.github.io/pythonopenscad/guides/curves/#extrude-an-analytic-path).
The examples below use the low-level package from this source checkout.

## Convert a drawing

This example creates two temporary drawings and reads their outlines.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
from pythonopenscad_path import dxf_to_contours, svg_to_contours

with TemporaryDirectory() as folder:
    svg = Path(folder) / "profile.svg"
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10mm" '
                   'height="10mm" viewBox="0 0 10 10"><path d="M0 0H10V10H0Z"/></svg>')
    dxf = Path(folder) / "profile.dxf"
    doc = ezdxf.new()
    doc.layers.add("CUT")
    doc.modelspace().add_lwpolyline([(0, 0), (10, 0), (10, 10), (0, 10)],
                                    close=True, dxfattribs={"layer": "CUT"})
    doc.saveas(dxf)
    assert len(svg_to_contours(svg)) == len(dxf_to_contours(dxf, layer="CUT")) == 1
```

Both functions return rings with implicit closure. Outer boundaries run
counterclockwise and holes run clockwise. SVG outputs XY millimetres, while
DXF uses the drawing coordinates directly.

## Supported SVG

Each path resolves its own fill rule before the converter unions the painted regions.

- One root SVG viewport, nested groups, and path elements. Paths support
  absolute and relative commands, lines, quadratic and cubic Béziers,
  elliptical arcs, and compound subpaths. Open subpaths close for filling.
- Presentation attributes and simple inline declarations for fill, fill rule,
  visibility, display, opacity, and fill opacity. Zero opacity suppresses
  geometry. Positive opacity and solid paint colors have the same geometric
  effect. Strokes contribute no outline.
- SVG affine transform lists on the root, groups and paths. Width and height
  accept CSS pixels and absolute units (mm, cm, Q, in, pt, pc). CSS pixels
  convert at 96 per inch. A viewBox supports `none` or the aligned `meet`
  modes. With no dimensions, the viewBox supplies the viewport size in pixels.
  With one dimension and a viewBox, the missing dimension follows its aspect
  ratio. Y is measured up from the viewport's bottom, or from the SVG origin
  when no height or viewBox establishes a bottom.
- Curves flatten after transformation, with a default chord tolerance of
  0.01 mm. Boolean operations round coordinates to a 0.000001 mm grid.

Convert basic shape elements, text, and references such as `use` to paths
before importing. The subset excludes stylesheets, paint servers, nested
viewports, percentage lengths, `slice` alignment, viewport clipping, clipping
paths, masks, filters, and markers. Unsupported visible elements and
geometry-affecting features raise an error. Metadata and unreferenced
definitions are ignored. Paths outside the viewport retain their geometry.

The internal path reader retains SVG IDs, source path indices, ordered original
segments, and affine matrices for filled paths before fill and union operations. Normalized contours describe the filled region and
can lose the correspondence to source segments. The native curve records
evaluate NumPy batches at normalized parameters in `[0, 1]`. Call
`segment.evaluate(t, matrix=path.matrix, direction="tangent")` for XY positions
and unit tangents in the transformed coordinate system. The optional direction
also accepts `"derivative"` or `"normal"`. Normals point to the left of travel
in the output plane. Zero derivatives give zero directions. Move records
carry the subpath origin, and close records evaluate as closing lines.

## Supported DXF

The reader accepts model-space outlines in the world XY plane at Z=0.

- CIRCLE and full ELLIPSE make closed rings. LINE, ARC, partial ELLIPSE, SPLINE,
  and lightweight or unfitted legacy 2D polylines can form closed outlines.
  Polylines support positive and negative bulges. Open entities must meet at
  unambiguous endpoints. The default join tolerance is 0.000001 drawing units,
  with small gaps joined by a straight edge.
- SPLINE supports degrees 1–25, including periodic and closed control-point
  splines and rational splines with finite positive weights. Each knot span
  becomes an exact polynomial or rational Bézier. Fit-only splines use
  ezdxf's CAD-style cubic reconstruction, with either both end tangents or
  neither, and up to 4,096 fit points. Fit points alone leave the shape
  underdetermined. Periodic fit-only splines require control points and knots.
- Planar INSERT supports nested blocks and arrays, with rotation, reflection,
  and nonuniform scaling. Geometry on block layer `0` inherits the insert
  layer. Other block layers keep their names. The reader rejects cycles,
  missing or external block references, and clipped blocks.
- HATCH contributes its embedded polyline or edge boundaries, including
  bulges, lines, circular and elliptical arcs, and splines. The hatch island
  style selects which loops participate, and nested loops can make holes.
  Hatch strokes, patterns, gradients, and colors contribute no geometry.
  When selected standalone entities supply an entire associative boundary, that
  boundary comes from the standalone entities. When only some linked entities
  are selected, the embedded loop replaces those fragments. Unassociated copies
  are independent geometry and can cancel under even-odd filling.

Omit the layer to select all model-space layers. Layer names match exactly
and a missing layer returns an empty profile. Nested boundaries and overlaps
use even-odd filling across the selected outlines. Coordinates use raw drawing
units, independent of `$INSUNITS`. Curve flattening defaults to 0.01 drawing
units. DXF records retain entity handles, model-space order, block ancestry,
layers, and curve geometry before joining and filling.

Open or ambiguous outlines, nonplanar data, width or thickness, 3D polylines,
solid and surface entities, text, and dimensions on selected layers raise
errors. Paper-space geometry is outside the reader's scope. Native OpenSCAD's
DXF reader has different coverage, so files using embedded HATCH boundaries
or SPLINE can render directly in Python OpenSCAD even when generated SCAD
cannot render them through OpenSCAD's native `import()`.

The private profile readers can also return an incoming and outgoing tangent
for each surviving boundary vertex. Directions are evaluated from the source
curve at the original sample parameters. If fill normalization creates or
combines edges without a unique source, the contour geometry is still
available and the tangent data is omitted. The extrusion renderer receives
sampled directions and positions.

## Analytic paths and offsets

Build a `Path` from ordered, closed `Contour` objects. Each `SourceSegment`
has a unique caller-assigned string ID. Use `SourceSegment.from_curve` for one
line, quadratic or cubic Bézier, positive-weight rational or polynomial
`BezierSpan`, endpoint-defined SVG `Arc`, or center-defined `EllipticalArc`.
Coordinates are complex numbers in a Cartesian XY plane. Lines and single spans
default to `[0, 1]`. For a spline with several spans, supply one `CurveSpan` per
span and give each its original knot interval, for example
`CurveSpan(first, (2, 4))` and `CurveSpan(second, (4, 9))`. The native curve
evaluates locally on `[0, 1]`; the public addresses use the supplied domain.

```python
from pythonopenscad_path import Contour, Line, Path, SourceAddress, SourceSegment

points = (0j, 10 + 0j, 10 + 10j, 10j)
names = ("bottom", "right", "top", "left")
edges = tuple(
    SourceSegment.from_curve(name, Line(a, b))
    for name, a, b in zip(names, points, points[1:] + points[:1])
)
path = Path((Contour(edges),), fill_rule="even_odd")
address = SourceAddress("bottom", 0.42)
design = path.frame(address)                  # position (4.2, 0)
inset = path.offset(-1)
cut = inset.frame(address)                    # position (4.2, 1)
expanded = path.offset(2)
round_join = next(p for p in expanded.rings[0] if p.join_id)
join_frame = expanded.frame(round_join.address(0.5))
```

- `Path` supports the `even_odd` and `nonzero` fill rules with simple, disjoint
  or strictly nested source contours. Source order and parameters are retained.
  A design frame's tangent points toward increasing source parameter. Its normal
  points out of the material on active boundaries and to the right of increasing
  parameter on contours suppressed by the fill rule.
- `Path.offset(d)` returns an `OffsetBoundary`. Positive distances expand
  material and shrink holes. Negative distances erode material. Zero returns the
  original active boundaries. Each ring leaves material on its left.
  `BoundaryPiece.source_id` and the ascending `t_range` describe the surviving
  original interval. `direction` and `traversal_range` give its orientation.
  A regular offset position is the source point plus `d` times its outward
  normal at the same parameter. A boundary frame gives the tangent in ring
  traversal order and the outward normal.
- A round join has its own `JoinId`, formed from the incoming and outgoing
  one-sided source addresses, and its own angular parameter, originally
  `[0, 1]`. A surviving join piece may occupy a subinterval. Join frames
  evaluate on the circular arc. At each original knot, use
  `SourceAddress(id, t, "left")` for the span on the lower-parameter side or
  `"right"` for the higher-parameter side. The default selects the right span,
  or the left span at the final endpoint. At a corner between source segments,
  each segment provides its own endpoint frame. At a trim intersection, each
  incident piece provides its endpoint frame through `piece.address(t)`.
- `OffsetBoundary.frame(address)` raises `BoundaryAnchorError` with a
  `reason` of `parameter_trimmed`, `segment_disappeared`, or
  `join_unavailable`. Original design anchors remain available through
  `Path.frame`. The boundary uses the input address directly.
- `OffsetBoundary.sample(tolerance=...)` returns rings of sampled pieces.
  Every `BoundarySample` contains an address and frame. Both sides of each
  piece junction are present, including the closing junction of a ring.
  To correlate two offsets, intersect the intervals of pieces with the same
  source ID and choose shared parameters there. Each piece can then evaluate
  those parameters directly. The same scheme applies to equal join IDs.
  Sample counts, vertex indices, and ring order may change across offsets.

`OffsetBoundary.sample(fa=..., fs=...)` selects angle in degrees and length
in outline units, and `fn=...` takes precedence for curved pieces. A native
curve also provides `sample_parameters(fa=..., fs=...)` in its local
`[0, 1]` domain. Omitting the settings from boundary sampling keeps the
chord-tolerance sampler.

Curves meet both supplied limits. For a circle, take the larger of `360/fa`
and `circumference/fs`, round up with a floor of five, and scale that count
to the retained arc before rounding up again. OpenSCAD's `$fa` and `$fs` rule
takes the smaller count instead. An omitted setting is left out of the
comparison. Tiny circles use the OpenSCAD three-fragment rule. For other
curves, subdivision estimates interior tangent turn and arc length.
Lines respond to length only. The estimates use finite probes and subdivision
limits. Boundary samples retain the original piece endpoints and addresses.

`Path.azimuth(segment_id, angle, t_range=None, root=0)` returns a source
address. The target normal is the reference normal rotated counterclockwise by
`angle` radians. The first endpoint of `t_range` defines the reference and the
search walks toward the second endpoint. The default range is the whole source
segment in increasing parameter order. Roots are indexed from zero in that
search order and normal directions distinguish opposite headings. A matching
straight interval contributes its first parameter in search order, once per
contiguous continuum. A missing root raises `AzimuthError`.
`OffsetBoundary.azimuth` applies the same selection on the original path and
checks whether that exact root survives. A trimmed root keeps its index.

### Rotation and bounds

`Path.rotated(angle, about=0j)` and `OffsetBoundary.rotated(angle, about=0j)`
return new geometry rotated counterclockwise around the given complex XY point.
Both accept plain numbers in degrees or an `Angle` from `anchorscad_lib.linear`.
For example, `30`, `angle(30)`, and `angle(radians=math.pi / 6)` describe
the same rotation.
Source IDs, original parameters, one-sided knot
addresses, and round-join addresses retain their meaning. Frames rotate
with the geometry. For an existing boundary, rotation carries over the
resolved rings and trim intervals, and `rotated_boundary.path` is the
correspondingly rotated design path.

```python
from anchorscad_lib.linear import angle
from pythonopenscad_path import Contour, Line, Path, SourceAddress, SourceSegment

points = (0j, 10+0j, 10+10j, 10j)
edges = tuple(SourceSegment.from_curve(str(i), Line(a, b))
              for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])))
inset = Path((Contour(edges),)).offset(-1)
address = SourceAddress("0", 0.42)
turned = inset.rotated(angle(30), about=5 + 5j)
same_anchor = turned.frame(address)
lower_xy, upper_xy = turned.bounds()
```

`bounds()` on either type returns `((min_x, min_y), (max_x, max_y))` in
the current axes, or `None` for empty geometry. Path bounds cover the source
curves. Boundary bounds cover the surviving pieces and round joins.
Bounds use endpoints, including knots and trim limits, and interior
coordinate extrema of the analytic curves. For regular constant-distance
offset pieces, the source stationary parameters also locate offset extrema.
For coordinate-constant spans the endpoints supply that coordinate.
Bounds are independent of sampling density. They use floating-point
arithmetic and numerical root isolation for Bézier extrema, and boundary
bounds inherit the precision of the resolved trim parameters.

### Resolution and supported topology

`Path.tolerance` is in coordinate units and defaults to `0.0001`. Source
distance and fill tests use chord traces with a fraction of that tolerance.
Offset topology uses adaptive chord probes to seed intersections. The solver
refines transverse intersections against the analytic candidates and uses the
resulting parameters as trim limits. Sampling uses adaptive chord probes with
its own optional tolerance. Frame evaluation always uses the analytic curve.
The chord probes are numerical estimates, and topology and root isolation
require features and events separated at the working resolution. Nearly
coincident events, near-tangencies, and high-curvature features smaller than
the trace resolution can be unresolved. Reduce tolerance for finer features,
subject to floating-point precision and subdivision limits. Use the returned
piece endpoints when addressing computed trims.

The solver handles regular line, Bézier, and elliptical curve offsets,
including supported component splits, merges, and deletions. Exact
coincident candidates, unresolved ring connections, and detected singular
or reversing surviving offset frames raise `PathTopologyError`. Source
contours must close to positional precision and resolved crossings or
touches are rejected. Source curves with undefined tangents are rejected.
The analytic API accepts programmatically supplied curves. The existing SVG
and DXF import functions continue to return sampled polygon rings.

### Variable sweep outlines with PathFactory

See the [worked factory example](https://owebeeone.github.io/pythonopenscad/guides/curves/#vary-an-outline-with-a-pathfactory)
for a widening section with an exact wall derivative.

Subclass `PathFactory` to describe an outline that changes along a sweep.
The original segment IDs and span domains carry correspondence between layers
where they describe the same feature.

- `samples()` yields strictly increasing normalized parameters `r` from
  zero to one, with both endpoints. `parameters()` snapshots and validates
  this schedule.
- Override `additional_samples(context)` to add parameters for a particular
  sweep. The optional hook receives a `PathFactorySamplingContext` with the
  signed physical extent, sweep mode, total twist in degrees, final XY scale,
  requested slices, world-space tolerance, and effective `fn`, `fa`, and
  `fs` settings, plus `path_fn`, `path_fa`, and `path_fs` for the outlines.
  `parameters(context)` merges these additions with the
  required `samples()` values. Renderers may insert further layers.
- `layer(r)` returns a `PathFactoryLayer(position, outline, contours=...)`
  for any `r` in that interval. The finite physical position is a height for
  linear sweeps or an angle in degrees for rotational sweeps. The outline
  is a `Path` or a resolved `OffsetBoundary`. A layer with several rings
  supplies a stable string name for every ring in `contours`, using one
  retained source or join address as the selector for each ring.
- `derivative(r, address)` returns exact `(dx/dr, dy/dr, dposition/dr)`
  at the fixed `SourceAddress` or `JoinAddress`, in local outline coordinates
  before placement. Return `None` where that derivative is unavailable.
- `boundaries(r)` optionally maps stable feature names to retained addresses.
  A consumer can insert and pin those vertices even when their parameters or
  source IDs change. Use one-sided source addresses when selecting a side
  of a curve junction.
- `corners(r)` optionally maps names to the addresses of corners that begin or
  end along the sweep. Where only one of two adjacent layers has a name, a
  consumer adds a point beside that corner to the other layer. Corners are not
  pinned, so they can move past the features named by `boundaries(r)`.

Use `PathFactoryApex(position, point)` from `layer(0)` or `layer(1)` when
the contour collapses to one finite local XY point. The position has the same
units as a regular layer. The apex has no outline or boundary selectors.
For analytic shading, implement `apex_tangent(r, address)` to return the
limiting local XY tangent in ring traversal order. Supply the corresponding
one-sided `derivative(r, address)` at the same address. The address comes from
the adjacent contour and can be inside a curve span. Consumers can use face
normals when a tangent or derivative is unavailable or their transformed
cross product vanishes.

### Track the caller of a path operation

Analytic curve constructors, CurveSpan, SourceSegment (including
`from_curve`), Contour, Path, `Path.offset`, PathFactoryLayer and PathFactoryApex
record their caller in `.provenance`. A SourceLocation contains a filename,
one-based line number and optional end line. Its fields work with the
`filename` and `lineno` convention used by Python traceback summaries.
No live frames are retained. Rotations preserve the original definitions.
Source addresses continue to identify geometry independently of code locations.

For adapters, the keyword-only `provenance=` argument supplies the location
directly and skips automatic capture. Pass `None` explicitly when the caller is
unknown. For example, an adapter that has saved an authoring trace can use
`site = SourceLocation.from_trace(trace)`, then supply `provenance=site` to
both the curve and the segment. New wrappers can use the same mechanism.

```python
from pythonopenscad_path import Line, SourceSegment, capture_provenance

def named_line(name, start, end):
    site = capture_provenance()  # caller of named_line
    curve = Line(start, end, provenance=site)
    return SourceSegment.from_curve(name, curve, provenance=site)

edge = named_line("bottom", 0j, 10+0j)
assert edge.provenance == edge.spans[0].curve.provenance
```

Locations are excluded from dataclass comparison, hashing and repr. Raw
filenames may contain local paths. Map them to verified repository-relative
paths before publishing. Automatic capture requires Python frame support and
returns None when the frame is unavailable.

## Development and distribution

```sh
uv run --extra test pytest
```

The converter parses path geometry using the
[SVG path grammar](https://www.w3.org/TR/SVG2/paths.html#PathDataBNF) and
[elliptical arc conversion](https://www.w3.org/TR/SVG2/implnote.html#ArcImplementationNotes).
NumPy evaluates the curves, and Pyclipper (MIT, with the Clipper core under the
Boost Software License) resolves polygon fill rules. DXF reading uses
[ezdxf](https://ezdxf.readthedocs.io/en/stable/), with the same NumPy evaluators
and contour operations used for both formats. The converter source lives in this
repository and Python OpenSCAD ships a synchronized private copy. Python OpenSCAD's
regular package release carries the converter.

## License

Python OpenSCAD Path is licensed under LGPL-2.1-or-later, the same license
as Python OpenSCAD. See [LICENSE](LICENSE) for the GNU LGPL 2.1 text.
