import math

import ezdxf
import numpy as np
import pytest

from pythonopenscad_path import dxf_to_contours
from pythonopenscad_path._curves import Arc, BezierSpan, CubicBezier, EllipticalArc, Line, QuadraticBezier
from pythonopenscad_path._dxf import _read_entities


def _save(tmp_path, drawing):
    path = tmp_path / "outline.dxf"
    drawing.saveas(path)
    return path


def _area(contours):
    return sum((a[0] * b[1] - a[1] * b[0]) / 2 for ring in contours
               for a, b in zip(ring, ring[1:] + ring[:1]))


def _bounds(contours):
    xs, ys = zip(*(point for ring in contours for point in ring))
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("units", [0, 1, 4])
def test_layer_filter_raw_units_and_compound_hole(tmp_path, units):
    drawing = ezdxf.new("R2010", units=units)
    drawing.layers.new("CUT")
    drawing.layers.new("DETAIL")
    model = drawing.modelspace()
    model.add_lwpolyline([(0, 0), (20, 0), (20, 20), (0, 20)], close=True,
                        dxfattribs={"layer": "CUT"})
    model.add_circle((10, 10), 4, dxfattribs={"layer": "CUT"})
    model.add_lwpolyline([(30, 0), (40, 0), (40, 5), (30, 5)], close=True,
                        dxfattribs={"layer": "DETAIL"})
    drawing.layout().add_text("Paper-space note")
    path = _save(tmp_path, drawing)
    cut = dxf_to_contours(path, layer="CUT")
    assert _bounds(cut) == (0, 0, 20, 20)
    assert len(cut) == 2
    assert _area(cut) == pytest.approx(400 - math.pi * 4**2, abs=.2)
    assert _area(dxf_to_contours(path)) == pytest.approx(_area(cut) + 50)
    assert dxf_to_contours(path, layer="missing") == []
    assert dxf_to_contours(path, layer="cut") == []


@pytest.mark.parametrize("kind", ["legacy", "lightweight"])
@pytest.mark.parametrize("bulge", [-1, 1, 2])
def test_polyline_bulges_and_source_identity(tmp_path, kind, bulge):
    drawing = ezdxf.new("R2010")
    model = drawing.modelspace()
    model.add_circle((-10, 0), 1, dxfattribs={"layer": "BACKGROUND"})
    vertices = [(0, 0, bulge), (10, 0, 0)]
    if kind == "legacy":
        outline = model.add_polyline2d(vertices, format="xyb", close=True,
                                       dxfattribs={"layer": "CUT"})
    else:
        outline = model.add_lwpolyline(vertices, format="xyb", close=True,
                                       dxfattribs={"layer": "CUT"})
    path = _save(tmp_path, drawing)

    source, = _read_entities(path, "CUT")
    assert (source.handle, source.source_index, source.layer) == (outline.dxf.handle, 1, "CUT")
    curved, closing = source.segments
    assert isinstance(curved, Arc) and isinstance(closing, Line)
    assert (curved.start, curved.end) == (0j, 10+0j)
    assert curved.sweep is (bulge > 0)
    contours = dxf_to_contours(path, layer="CUT")
    angle = abs(4 * math.atan(bulge))
    radius = 10 / 4 * (abs(bulge) + 1 / abs(bulge))
    assert _area(contours) == pytest.approx((angle - math.sin(angle)) * radius**2 / 2, abs=.3)
    if bulge > 0:
        assert _bounds(contours)[1] < 0
        assert _bounds(contours)[3] == 0
    else:
        assert _bounds(contours)[1] == 0
        assert _bounds(contours)[3] == pytest.approx(5, abs=.01)


def test_joined_lines_and_reversed_arc_with_explicit_gap(tmp_path):
    drawing = ezdxf.new("R2010")
    model = drawing.modelspace()
    # Start the traversal at the arc's end so the reader reverses it.
    model.add_line((-.001, 0), (-5.001, 0))
    arc = model.add_arc((0, 0), 5, 0, 180)
    model.add_line((5, 0), (-.001, 0))
    path = _save(tmp_path, drawing)
    source = list(_read_entities(path, None))[1]
    assert source.handle == arc.dxf.handle
    assert isinstance(source.segments[0], EllipticalArc)
    assert source.segments[0].sweep_angle == math.pi
    with pytest.raises(ValueError, match="Open DXF outline"):
        dxf_to_contours(path)
    contours = dxf_to_contours(path, join_tolerance=.002)
    assert _bounds(contours) == pytest.approx((-5.001, 0, 5, 5), abs=.01)
    assert _area(contours) == pytest.approx(math.pi * 25 / 2, abs=.15)


def test_ellipse_with_partial_ellipse_and_lines(tmp_path):
    drawing = ezdxf.new("R2010")
    model = drawing.modelspace()
    model.add_ellipse((0, 0), (10, 0), ratio=.5)
    model.add_ellipse((30, 0), (10, 0), ratio=.5, start_param=0, end_param=math.pi)
    model.add_line((20, 0), (40, 0))
    path = _save(tmp_path, drawing)
    contours = dxf_to_contours(path)
    assert len(contours) == 2
    assert _area(contours) == pytest.approx(1.5 * math.pi * 50, abs=.6)


def test_reflected_ellipse_object_coordinate_system(tmp_path):
    drawing = ezdxf.new("R2010")
    drawing.modelspace().add_arc((2, 0), 2, 0, 180, dxfattribs={"extrusion": (0, 0, -1)})
    drawing.modelspace().add_line((0, 0), (-4, 0))
    contours = dxf_to_contours(_save(tmp_path, drawing))
    assert _bounds(contours) == pytest.approx((-4, 0, 0, 2), abs=.01)
    assert _area(contours) == pytest.approx(2 * math.pi, abs=.08)


def test_default_layer_fills_selected_overlaps_by_parity(tmp_path):
    drawing = ezdxf.new("R2010")
    model = drawing.modelspace()
    model.add_lwpolyline([(0, 0), (20, 0), (20, 20), (0, 20)], close=True,
                        dxfattribs={"layer": "FIRST"})
    model.add_lwpolyline([(10, 0), (30, 0), (30, 20), (10, 20)], close=True,
                        dxfattribs={"layer": "SECOND"})
    path = _save(tmp_path, drawing)
    contours = dxf_to_contours(path)
    assert len(contours) == 2
    assert _area(contours) == 400
    assert _area(dxf_to_contours(path, layer="SECOND")) == 400


@pytest.mark.parametrize(("make", "message"), [
    (lambda model: model.add_line((0, 0), (3, 0)), "Open DXF outline"),
    (lambda model: model.add_line((0, 0), (5e-7, 0)), "Open DXF outline"),
    (lambda model: model.add_lwpolyline([(0, 0), (1, 0), (0, 1)]), "Open DXF outline"),
    (lambda model: model.add_line((0, 0, 1), (3, 0, 1)), "world XY plane"),
    (lambda model: model.add_circle((0, 0), 2, dxfattribs={"extrusion": (0, 1, 0)}), "extrusion"),
    (lambda model: model.add_text("unsupported"), "Unsupported DXF entity TEXT"),
    (lambda model: model.add_polyline3d([(0, 0, 0), (1, 0, 0), (0, 1, 0)], close=True), "unfitted 2D"),
    (lambda model: model.add_lwpolyline([(0, 0), (1, 0), (0, 1)], close=True,
                                       dxfattribs={"const_width": 0.3}), "polyline widths"),
])
def test_unsupported_geometry_reports_source(tmp_path, make, message):
    drawing = ezdxf.new("R2010")
    source = make(drawing.modelspace())
    with pytest.raises(ValueError, match=message) as exc:
        dxf_to_contours(_save(tmp_path, drawing))
    assert f"handle={source.dxf.handle!r}" in str(exc.value)


def test_rejects_ambiguous_endpoint(tmp_path):
    drawing = ezdxf.new("R2010")
    model = drawing.modelspace()
    for start, end in [((0, 0), (1, 0)), ((0, 0), (0, 1)), ((0, 0), (-1, 0))]:
        model.add_line(start, end)
    with pytest.raises(ValueError, match="Ambiguous DXF endpoints"):
        dxf_to_contours(_save(tmp_path, drawing))


def test_malformed_dxf_is_reported(tmp_path):
    path = tmp_path / "broken.dxf"
    path.write_text("not a DXF", encoding="ascii")
    with pytest.raises(ValueError, match="Cannot read DXF drawing"):
        dxf_to_contours(path)


@pytest.mark.parametrize(("degree", "controls", "kind"), [
    (2, [(0, 0), (2, 3), (4, 0)], QuadraticBezier),
    (3, [(0, 0), (1, 3), (3, 3), (4, 0)], CubicBezier),
    (5, [(0, 0), (1, 2), (1, 3), (2, 4), (3, 2), (4, 0)], BezierSpan),
])
def test_spline_positions_derivatives_and_reversed_join(tmp_path, degree, controls, kind):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    model.add_line((0, 0), (4, 0))  # Forces the spline to be traversed backwards.
    entity = model.add_open_spline(controls, degree=degree)
    path = _save(tmp_path, drawing)
    source = list(_read_entities(path, None))[1]
    assert source.handle == entity.dxf.handle
    assert source.spline.degree == degree
    assert source.spline.controls == tuple(complex(*point) for point in controls)
    segment, = source.segments
    assert isinstance(segment, kind)
    t = np.linspace(0, 1, 51).reshape(3, 17)
    xy, derivative = segment.evaluate(t, direction="derivative")
    tool = entity.construction_tool()
    expected = np.array([[(v.x, v.y) for v in tool.derivative(u, 1)] for u in t.ravel()])
    np.testing.assert_allclose(xy.reshape(-1, 2), expected[:, 0], atol=1e-11)
    np.testing.assert_allclose(derivative.reshape(-1, 2), expected[:, 1], atol=1e-11)
    dense = [tuple(p) for p in segment.evaluate(np.linspace(0, 1, 3001))]
    assert _area(dxf_to_contours(path, tolerance=.0001)) == pytest.approx(-_area([dense]), abs=.002)


def test_weighted_quarter_circle_and_derivative(tmp_path):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    spline = model.add_rational_spline([(4, 0), (4, 4), (0, 4)],
                                       [1, math.sqrt(.5), 1], degree=2)
    model.add_line((0, 4), (0, 0))
    model.add_line((0, 0), (4, 0))
    path = _save(tmp_path, drawing)
    source = next(_read_entities(path, None))
    assert source.spline.weights == tuple(spline.weights)
    span, = source.segments
    t = np.linspace(0, 1, 151)
    xy, derivative = span.evaluate(t, direction="derivative")
    np.testing.assert_allclose(np.linalg.norm(xy, axis=1), 4, atol=1e-12)
    np.testing.assert_allclose(np.sum(xy * derivative, axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(derivative[[0, -1]], [[0, 4 * math.sqrt(2)], [-4 * math.sqrt(2), 0]])
    assert _area(dxf_to_contours(path, tolerance=.0001)) == pytest.approx(4 * math.pi, abs=.001)


@pytest.mark.parametrize("rational", [False, True])
def test_uniform_periodic_spline_preserves_seam_and_matches_ezdxf(tmp_path, rational):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    entity = model.add_spline()
    controls = [(0, 0, 0), (4, 0, 0), (5, 2, 0), (3, 5, 0), (0, 3, 0)]
    if rational:
        entity.set_closed_rational(controls, [1, .5, 2, 1.5, 1.], degree=3)
    else:
        entity.set_closed(controls, degree=3)
    path = _save(tmp_path, drawing)
    source, = _read_entities(path, None)
    assert source.closed and source.spline.knots == tuple(entity.knots)
    spans, tool = source.segments, entity.construction_tool()
    assert len(spans) == len(controls)
    p = entity.dxf.degree
    for i, segment in enumerate(spans):
        t = np.linspace(0, 1, 31)
        xy, derivative = segment.evaluate(t, direction="derivative")
        expected = np.asarray([[(v.x, v.y) for v in tool.derivative(p + i + u, 1)] for u in t])
        np.testing.assert_allclose(xy, expected[:, 0], atol=1e-12)
        np.testing.assert_allclose(derivative, expected[:, 1], atol=1e-12)
    for a, b in zip(spans, spans[1:] + spans[:1]):
        point_a, tangent_a = a.evaluate(1., direction="tangent")
        point_b, tangent_b = b.evaluate(0., direction="tangent")
        np.testing.assert_allclose(point_a, point_b, atol=1e-12)
        np.testing.assert_allclose(tangent_a, tangent_b, atol=1e-12)
    contours = dxf_to_contours(path, tolerance=.0001)
    expected_ring = [[(point.x, point.y) for point in tool.points(
        np.linspace(p, p + len(spans), 2001))]]
    assert _area(contours) == pytest.approx(_area(expected_ring), abs=.003)


def test_nonuniform_spline_knot_intervals(tmp_path):
    from ezdxf.math import BSpline
    drawing = ezdxf.new()
    model = drawing.modelspace()
    controls = [(0, 0), (.5, 1), (1, 2), (2, 1), (4, 0)]
    knots = (-2., -2., -2., -.5, .25, 3., 3., 3.)
    entity = model.add_spline()
    entity.dxf.degree = 2
    entity.control_points = controls
    entity.knots = knots
    model.add_line((4, 0), (0, 0))
    path = _save(tmp_path, drawing)
    source = next(_read_entities(path, None))
    assert source.spline.knots == knots
    tool = BSpline(controls, order=3, knots=[(u + 2) / 5 for u in knots])
    for segment, lo, hi in zip(source.segments, (0, .3, .45), (.3, .45, 1)):
        phases = np.linspace(0, 1, 23)
        xy, dxy = segment.evaluate(phases, direction="derivative")
        expected = np.array([[(v.x, v.y) for v in tool.derivative(t, 1)]
                             for t in lo + phases * (hi - lo)])
        np.testing.assert_allclose(xy, expected[:, 0], atol=1e-12)
        np.testing.assert_allclose(dxy, expected[:, 1] * (hi - lo), atol=1e-12)


@pytest.mark.parametrize("with_tangents", [False, True])
def test_fit_only_spline_uses_dxf_reconstruction(tmp_path, with_tangents):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    fit = [(0, 0), (1, 2), (3, 2), (4, 0)]
    entity = model.add_spline(fit)
    if with_tangents:
        entity.dxf.start_tangent = (0, 1, 0)
        entity.dxf.end_tangent = (0, -1, 0)
    model.add_line((4, 0), (0, 0))
    path = _save(tmp_path, drawing)
    source = next(_read_entities(path, None))
    assert source.spline.fit_points == tuple(complex(*point) for point in fit)
    tool = entity.construction_tool()
    intervals = sorted(set(tool.knots()))
    t = np.linspace(0, 1, 61)
    for segment, a, b in zip(source.segments, intervals, intervals[1:]):
        expected = [(p.x, p.y) for p in tool.points(a + t * (b - a))]
        np.testing.assert_allclose(segment.evaluate(t), expected, atol=1e-11)
    assert _area(dxf_to_contours(path)) > 4


@pytest.mark.parametrize(("case", "error"), [
    ("nonplanar", "world XY plane"),
    ("flagged_open", "endpoints do not meet"),
    ("zero_weight", "finite positive weights"),
    ("bad_knots", "Invalid DXF SPLINE knot vector"),
    ("degenerate", "Degenerate DXF SPLINE"),
    ("periodic_fit_only", "periodic fit-only"),
])
def test_invalid_spline_reports_handle(tmp_path, case, error):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    entity = model.add_open_spline([(0, 0), (2, 3), (4, 0)], degree=2)
    if case == "nonplanar":
        entity.control_points = [(0, 0), (2, 3, 1), (4, 0)]
    elif case == "flagged_open":
        entity.closed = True
    elif case == "zero_weight":
        entity.weights = [1., 0., 1.]
    elif case == "bad_knots":
        entity.knots = (0, 0, 0, 1, .5, 1)
    elif case == "degenerate":
        entity.control_points = [(1, 2)] * 3
    else:
        entity = model.add_spline([(0, 0), (2, 3), (4, 0)])
        entity.dxf.flags = entity.PERIODIC
    with pytest.raises(ValueError, match=error) as exc:
        dxf_to_contours(_save(tmp_path, drawing))
    assert f"handle={entity.dxf.handle!r}" in str(exc.value)


def test_open_bulged_polyline_chain(tmp_path):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    model.add_line((0, 0), (10, 0))
    model.add_lwpolyline([(0, 0, 1), (10, 0, 0)], format="xyb")
    assert _area(dxf_to_contours(_save(tmp_path, drawing))) == pytest.approx(math.pi * 25 / 2, abs=.15)


def test_nested_block_transform_and_layer_inheritance(tmp_path):
    drawing = ezdxf.new()
    profile = drawing.blocks.new("profile", base_point=(1, 1))
    outline = profile.add_circle((1, 1), 1)
    assembly = drawing.blocks.new("assembly")
    inner = assembly.add_blockref("profile", (4, 1), dxfattribs={"xscale": -2, "yscale": 3})
    drawing.layers.new("CUT")
    model = drawing.modelspace()
    outer = model.add_blockref("assembly", (10, 1), dxfattribs={"rotation": 90, "layer": "CUT"})
    path = _save(tmp_path, drawing)
    result = dxf_to_contours(path, layer="CUT", tolerance=.001)
    assert _bounds(result) == pytest.approx((6, 3, 12, 7), abs=.002)
    assert _area(result) == pytest.approx(6 * math.pi, abs=.02)
    source, = _read_entities(path, "CUT")
    assert source.handle == outline.dxf.handle
    assert source.insert_handles == (outer.dxf.handle, inner.dxf.handle)
    assert source.layer == "CUT"


def test_block_array_and_cycle(tmp_path):
    drawing = ezdxf.new()
    block = drawing.blocks.new("profile")
    block.add_lwpolyline([(0, 0), (2, 0), (2, 3), (0, 3)], close=True)
    model = drawing.modelspace()
    model.add_blockref("profile", (0, 0), dxfattribs={"column_count": 3, "column_spacing": 5})
    path = _save(tmp_path, drawing)
    rings = dxf_to_contours(path)
    assert len(rings) == 3
    assert _area(rings) == 18
    assert _bounds(rings) == (0, 0, 12, 3)
    block.add_blockref("profile", (0, 0))
    with pytest.raises(ValueError, match="Cyclic"):
        dxf_to_contours(_save(tmp_path, drawing))


def test_hatch_embedded_holes_pattern_and_curve_edges(tmp_path):
    drawing = ezdxf.new()
    hatch = drawing.modelspace().add_hatch()
    hatch.set_pattern_fill("ANSI31", style=0)
    hatch.paths.add_polyline_path([(0, 0), (20, 0), (20, 20), (0, 20)], is_closed=True, flags=1)
    hatch.paths.add_edge_path(flags=0).add_ellipse((5, 5), (2, 0), .5)
    edge = hatch.paths.add_edge_path(flags=0)
    edge.add_arc((14, 14), 3, 0, 180, ccw=False)
    edge.add_line((17, 14), (11, 14))
    path = _save(tmp_path, drawing)
    contours = dxf_to_contours(path, tolerance=.001)
    assert len(contours) == 3
    assert _area(contours) == pytest.approx(400 - math.pi * (2 + 4.5), abs=.04)
    assert [entity.boundary_index for entity in _read_entities(path, None)] == [0, 1, 2]


@pytest.mark.parametrize("partial_sources", [False, True])
def test_hatch_associated_boundary_imports_once(tmp_path, partial_sources):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    drawing.layers.new("CUT")
    drawing.layers.new("OTHER")
    vertices = [(0, 0), (4, 0), (4, 3), (0, 3)]
    hatch = model.add_hatch(dxfattribs={"layer": "CUT"})
    boundary = hatch.paths.add_polyline_path(vertices, is_closed=True)
    entities = [model.add_line(a, b, dxfattribs={
        "layer": "OTHER" if partial_sources and idx else "CUT",
    }) for idx, (a, b) in enumerate(zip(vertices, vertices[1:] + vertices[:1]))]
    hatch.associate(boundary, entities)
    path = _save(tmp_path, drawing)
    assert _area(dxf_to_contours(path)) == 12
    assert _area(dxf_to_contours(path, layer="CUT")) == 12


def test_hatch_rational_spline_boundary_and_open_diagnostic(tmp_path):
    drawing = ezdxf.new()
    hatch = drawing.modelspace().add_hatch()
    boundary = hatch.paths.add_edge_path()
    boundary.add_spline(control_points=[(4, 0), (4, 4), (0, 4)], degree=2,
                        weights=[1, math.sqrt(.5), 1])
    boundary.add_line((0, 4), (0, 0))
    boundary.add_line((0, 0), (4, 0))
    assert _area(dxf_to_contours(_save(tmp_path, drawing), tolerance=.0001)
                 ) == pytest.approx(4 * math.pi, abs=.001)
    boundary.edges.pop()
    with pytest.raises(ValueError, match="HATCH.*boundary=0.*Open DXF HATCH"):
        dxf_to_contours(_save(tmp_path, drawing))
