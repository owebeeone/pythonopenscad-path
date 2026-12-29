# Python OpenSCAD Path

Converts filled SVG paths and DXF outlines into polygon contours. The converter
has no dependency on AnchorSCAD Core, Python OpenSCAD, or Manifold.

```python
from pythonopenscad_path import dxf_to_contours, svg_to_contours

svg_contours = svg_to_contours("profile.svg")
dxf_contours = dxf_to_contours("profile.dxf", layer="CUT")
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
