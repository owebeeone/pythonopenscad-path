import cmath
import math

import pytest

from anchorscad_lib.linear import angle as linear_angle
from pythonopenscad_path import (
    Arc, AzimuthError, BezierSpan, BoundaryAnchorError, Contour, CubicBezier,
    CurveSpan, EllipticalArc, JoinAddress, Line, Path, PathTopologyError,
    QuadraticBezier, SourceAddress, SourceSegment,
)


def contour(*curves, prefix="edge"):
    return Contour(tuple(
        curve if isinstance(curve, SourceSegment)
        else SourceSegment.from_curve(f"{prefix}{i}", curve)
        for i, curve in enumerate(curves)
    ))


def polygon(*points, prefix="edge"):
    return contour(*(Line(a, b) for a, b in zip(points, points[1:] + points[:1])),
                   prefix=prefix)


def by_source(boundary, source):
    return [piece for ring in boundary.rings for piece in ring if piece.source_id == source]


def assert_closed(boundary):
    for ring in boundary.rings:
        for a, b in zip(ring, ring[1:] + ring[:1]):
            assert a.frame(a.traversal_range[1]).position == pytest.approx(
                b.frame(b.traversal_range[0]).position, abs=1e-8
            )


def curved_path():
    # One original spline segment with two span domains, the second rational.
    first = QuadraticBezier(0j, 2.5 - 1.5j, 5 - 1.5j)
    second = BezierSpan((5 - 1.5j, 7.5 - 1.5j, 10 + 0j), (1., .8, 1.))
    spline = SourceSegment("spline", (CurveSpan(first, (2., 4.)), CurveSpan(second, (4., 9.))))
    return Path((contour(spline, Line(10 + 0j, 10 + 10j), Line(10 + 10j, 10j), Line(10j, 0j)),))


def test_inset_trims_original_curve_spans_and_retains_shared_parameters():
    path = curved_path()
    inset = path.offset(-1)
    deeper = path.offset(-2)
    assert_closed(inset)
    first, second = by_source(inset, "spline")
    assert 2 < first.t_range[0] < 4 == first.t_range[1]
    assert 4 == second.t_range[0] < second.t_range[1] < 9

    address = SourceAddress("spline", 5.4)
    design = path.frame(address)
    for boundary in (inset, deeper):
        frame = boundary.frame(address)
        assert frame.position == pytest.approx(design.position + boundary.distance * design.normal)
        assert frame.normal == pytest.approx(design.normal)
        assert frame.tangent == pytest.approx(design.tangent)
    assert second.address(address.t) == address

    with pytest.raises(BoundaryAnchorError) as failure:
        inset.frame(SourceAddress("spline", 2.))
    assert failure.value.reason == "parameter_trimmed"
    assert path.frame(SourceAddress("spline", 2.)).position == 0j
    for piece, samples in zip(inset.rings[0], inset.sample(0.002)[0]):
        assert tuple(sample.address.t for sample in (samples[0], samples[-1])) == piece.traversal_range
        for sample in samples:
            assert inset.frame(sample.address) == sample.frame


def test_round_join_has_stable_identity_and_independent_parameter():
    path = Path((polygon(0j, 10 + 0j, 10 + 10j, 10j),))
    enlarged = path.offset(2)
    assert_closed(enlarged)
    join = enlarged.rings[0][1]
    assert join.source_id is None
    assert join.join_id.incoming == SourceAddress("edge0", 1., "left")
    assert join.join_id.outgoing == SourceAddress("edge1", 0., "right")
    address = join.address(.5)
    assert isinstance(address, JoinAddress)
    frame = enlarged.frame(address)
    normal = (1 - 1j) / math.sqrt(2)
    assert frame.position == pytest.approx(10 + 2 * normal)
    assert frame.normal == pytest.approx(normal)
    assert frame.tangent == pytest.approx(1j * normal)
    assert path.offset(3).frame(address).position == pytest.approx(10 + 3 * normal)
    with pytest.raises(BoundaryAnchorError) as failure:
        path.offset(-1).frame(address)
    assert failure.value.reason == "join_unavailable"


def test_segment_disappears_without_renormalizing_neighbours():
    path = Path((polygon(0j, 10 + 0j, 10 + 9j, 9 + 10j, 10j),))
    address = SourceAddress("edge2", .42)
    assert path.offset(-1).frame(address).position == pytest.approx(
        path.frame(address).position - path.frame(address).normal
    )
    inset = path.offset(-2)
    assert_closed(inset)
    assert by_source(inset, "edge2") == []
    for query in (lambda: inset.frame(address), lambda: inset.azimuth("edge2", 0)):
        with pytest.raises(BoundaryAnchorError) as failure:
            query()
        assert failure.value.reason == "segment_disappeared"
    assert path.frame(address).position == pytest.approx(9.58 + 9.42j)
    assert path.offset(-8).rings == ()


def test_azimuth_selects_original_roots_even_when_an_earlier_one_is_trimmed():
    curve = CubicBezier(0j, 4 + .104j, 8 - 1.172j, 12 + .172j)
    path = Path((contour(curve, Line(curve.end, 12 + 10j),
                         Line(12 + 10j, 10j), Line(10j, 0j)),))
    source = "edge0"

    def angle_from(t):
        return cmath.phase(-1j / path.frame(SourceAddress(source, t)).normal)

    angle = angle_from(0.)
    assert path.azimuth(source, angle, root=0).t == pytest.approx(.04)
    assert path.azimuth(source, angle, root=1).t == pytest.approx(.65)
    with pytest.raises(AzimuthError):
        path.azimuth(source, angle, root=2)
    inset = path.offset(-1)
    with pytest.raises(BoundaryAnchorError) as failure:
        inset.azimuth(source, angle, root=0)
    assert failure.value.reason == "parameter_trimmed"
    assert failure.value.address.t == pytest.approx(.04)
    assert inset.azimuth(source, angle, root=1).t == pytest.approx(.65)
    assert path.azimuth(source, angle_from(.2), t_range=(.2, .9)).t == pytest.approx(.65)
    assert path.azimuth(source, angle_from(.9), t_range=(.9, 0.)).t == pytest.approx(.65)
    assert path.azimuth(source, angle_from(.9), t_range=(.9, 0.), root=1).t == pytest.approx(.04)


def test_azimuth_continuum_and_one_sided_knot_frames():
    corner = SourceSegment("corner", (
        CurveSpan(Line(0j, 10 + 0j), (2., 4.)),
        CurveSpan(Line(10 + 0j, 10 + 10j), (4., 9.)),
    ))
    path = Path((contour(corner, Line(10 + 10j, 10j), Line(10j, 0j)),))
    left = SourceAddress("corner", 4., "left")
    right = SourceAddress("corner", 4., "right")
    assert path.frame(left).normal == -1j
    assert path.frame(right).normal == 1
    assert path.offset(0).frame(SourceAddress("corner", 4.)).normal == 1
    assert path.azimuth("corner", 0, t_range=(3., 8.)) == SourceAddress("corner", 3.)
    assert path.azimuth("corner", math.pi / 2) == right
    assert path.azimuth("corner", -math.pi / 2, t_range=(9., 2.)) == left
    with pytest.raises(AzimuthError):
        path.azimuth("corner", math.pi)
    join = next(p.join_id for p in path.offset(1).rings[0]
                if p.join_id and p.join_id.incoming == left)
    assert join.outgoing == right


def test_hole_direction_fill_rules_and_analytic_arc_azimuth():
    outer = polygon(0j, 20 + 0j, 20 + 20j, 20j)
    hole = contour(EllipticalArc(10 + 10j, 5 + 0j, 5j, 0., math.tau), prefix="hole")
    path = Path((outer, hole))
    assert path.azimuth("hole0", math.pi / 2).t == pytest.approx(.25)
    hole_address = SourceAddress("hole0", .25)
    assert path.frame(hole_address).normal == pytest.approx(-1j)
    expanded = path.offset(2)
    piece, = by_source(expanded, "hole0")
    assert piece.traversal_range == (1., 0.)
    assert expanded.frame(hole_address).position == pytest.approx(10 + 13j)
    assert expanded.frame(hole_address).tangent == pytest.approx(1)
    assert len(path.offset(6).rings) == 1
    assert len(Path((outer, hole), fill_rule="nonzero").offset(2).rings) == 1
    with pytest.raises(PathTopologyError):
        path.offset(5)


def test_topology_split_preserves_multiple_rings_and_rejects_coincident_event():
    path = Path((polygon(0j, 5 + 0j, 5 + 2j, 9 + 2j, 9 + 0j, 14 + 0j, 14 + 5j,
                         9 + 5j, 9 + 3j, 5 + 3j, 5 + 5j, 5j),))
    inset = path.offset(-1)
    assert len(inset.rings) == 2
    assert_closed(inset)
    assert by_source(inset, "edge2") == []
    with pytest.raises(PathTopologyError, match="coincident"):
        path.offset(-.5)


def test_expansion_merges_components_and_trims_generated_join():
    path = Path((
        polygon(0j, 5 + 0j, 5 + 5j, 5j, prefix="left"),
        polygon(6 + 0j, 11 + 0j, 11 + 5j, 6 + 5j, prefix="right"),
    ))
    expanded = path.offset(1)
    assert len(expanded.rings) == 1
    assert_closed(expanded)
    join = next(p for p in expanded.rings[0] if p.join_id
                and p.join_id.incoming.segment_id == "left0")
    assert join.t_range == pytest.approx((0., 1 / 3))
    with pytest.raises(BoundaryAnchorError) as failure:
        expanded.frame(JoinAddress(join.join_id, .5))
    assert failure.value.reason == "parameter_trimmed"


def test_rejects_overlapping_source_contours():
    with pytest.raises(PathTopologyError, match="strictly nested"):
        Path((
            polygon(0j, 10 + 0j, 10 + 10j, 10j, prefix="first"),
            polygon(5 + 5j, 15 + 5j, 15 + 15j, 5 + 15j, prefix="second"),
        ))


def test_polygon_offset_smaller_than_curve_sampling_tolerance():
    path = Path((polygon(0j, 10 + 0j, 10 + 10j, 10j),), tolerance=.01)
    inset = path.offset(-.0001)
    assert_closed(inset)
    piece, = by_source(inset, "edge0")
    assert piece.t_range == pytest.approx((.00001, .99999))


def test_rational_azimuth_in_original_parameter_domain():
    path = curved_path()
    reference = path.frame(SourceAddress("spline", 4., "right"))
    target = path.frame(SourceAddress("spline", 6.4))
    angle = cmath.phase(target.normal / reference.normal)
    root = path.azimuth("spline", angle, t_range=(4., 9.))
    assert root.t == pytest.approx(6.4)
    assert path.offset(-1).azimuth("spline", angle, t_range=(4., 9.)) == root


def assert_bounds(actual, expected):
    assert actual is not None
    for corner, expected_corner in zip(actual, expected):
        assert corner == pytest.approx(expected_corner, abs=1e-11)


def assert_rotated_frame(original, rotated, angle, pivot):
    unit = cmath.exp(1j * angle)
    assert rotated.position == pytest.approx(pivot + unit * (original.position - pivot), abs=1e-11)
    assert rotated.tangent == pytest.approx(unit * original.tangent, abs=1e-11)
    assert rotated.normal == pytest.approx(unit * original.normal, abs=1e-11)


def test_rotated_polynomial_spline_has_tight_bounds_in_new_axes():
    path = Path((contour(
        SourceSegment.from_curve("spline", QuadraticBezier(0j, 4 - 6j, 8 + 0j), (2., 9.)),
        Line(8 + 0j, 8 + 10j), Line(8 + 10j, 10j), Line(10j, 0j),
    ),), tolerance=.1)
    angle, pivot = math.pi / 6, 3 + 2j
    unit = cmath.exp(1j * angle)
    shift = pivot - unit * pivot
    rotated = path.rotated(linear_angle(radians=angle), about=pivot)

    # In the rotated axes the bottom quadratic has its Y minimum at this
    # interior parameter. Its X coordinate increases throughout the span.
    u = (1 - 8 * unit.imag / (12 * unit.real)) / 2
    bottom = unit * (8 * u - 12j * u * (1 - u))
    expected = ((shift.real - 10 * unit.imag, shift.imag + bottom.imag),
                (shift.real + 8 * unit.real, shift.imag + (unit * (8 + 10j)).imag))
    assert_bounds(rotated.bounds(), expected)
    assert_bounds(rotated.offset(0).bounds(), expected)
    address = SourceAddress("spline", 2 + 7 * u)
    assert_rotated_frame(path.frame(address), rotated.frame(address), angle, pivot)
    assert rotated.contours[0].segments[0].t_range == (2., 9.)

    zero = rotated.offset(0)
    coarse = zero.sample(tolerance=.5)[0][0]
    fine = zero.sample(tolerance=.0001)[0][0]
    assert len(coarse) < len(fine)
    assert min(sample.frame.position.imag for sample in coarse) > expected[0][1] + 1e-5
    assert_bounds(zero.bounds(), expected)


def test_rotated_rational_spline_and_regular_offset_find_interior_extremum():
    radius = 4.
    quarter_circle = BezierSpan((radius, radius * (1 + 1j), radius * 1j),
                               (1., math.sqrt(.5), 1.))
    path = Path((contour(
        SourceSegment.from_curve("spline", quarter_circle, (12., 17.)),
        Line(4j, 0j), Line(0j, 4 + 0j),
    ),))
    angle = -math.pi / 6
    rotated = path.rotated(linear_angle(radians=angle))
    expected = ((0., -2.), (4., 2 * math.sqrt(3)))
    assert_bounds(rotated.bounds(), expected)
    original_offset = path.offset(.75)
    rotated_offset = original_offset.rotated(linear_angle(radians=angle))
    assert_bounds(rotated_offset.bounds(),
                  ((-.75, -2.75), (4.75, 2 * math.sqrt(3) + .75)))
    assert_bounds(rotated.offset(.75).bounds(), rotated_offset.bounds())
    address = SourceAddress("spline", 13.7)
    assert_rotated_frame(original_offset.frame(address), rotated_offset.frame(address), angle, 0j)


def test_rotated_ellipse_and_endpoint_arc_keep_their_analytic_geometry():
    ellipse = EllipticalArc(2 + 3j, 6 + 0j, 2j, .4, -math.tau)
    path = Path((contour(ellipse),))
    pivot, angle = 1 - 3j, .37
    unit = cmath.exp(1j * angle)
    center = pivot + unit * (ellipse.center - pivot)
    x_radius = math.hypot(6 * unit.real, 2 * unit.imag)
    y_radius = math.hypot(6 * unit.imag, 2 * unit.real)
    assert_bounds(path.rotated(linear_angle(radians=angle), about=pivot).bounds(),
                  ((center.real - x_radius, center.imag - y_radius),
                   (center.real + x_radius, center.imag + y_radius)))
    assert_bounds(path.offset(.6).rotated(linear_angle(radians=angle), about=pivot).bounds(),
                  ((center.real - x_radius - .6, center.imag - y_radius - .6),
                   (center.real + x_radius + .6, center.imag + y_radius + .6)))

    # A half ellipse defined by endpoints can be sensitive to a second
    # endpoint-to-center conversion after rotation.
    arc = Arc(-5 + 0j, 5 + 0j, 5 + 2j, 0., False, True)
    half = Path((contour(arc, Line(arc.end, arc.start)),))
    rotated_half = half.rotated(linear_angle(radians=angle), about=pivot)
    for t in (0., .13, .5, 1.):
        address = SourceAddress("edge0", t)
        assert_rotated_frame(half.frame(address), rotated_half.frame(address), angle, pivot)


def test_rotated_resolved_trim_excludes_an_extremum_and_keeps_knot_addresses(monkeypatch):
    from pythonopenscad_path import _offset, _topology

    bottom = SourceSegment("bottom", (
        CurveSpan(QuadraticBezier(0j, 2 - 3j, 4 - 3j), (2., 4.)),
        CurveSpan(QuadraticBezier(4 - 3j, 6 - 3j, 8 + 0j), (4., 9.)),
    ))
    path = Path((contour(bottom, Line(8 + 0j, 8 + 10j),
                         Line(8 + 10j, 10j), Line(10j, 0j)),))
    inset = path.offset(-1)
    first, _ = by_source(inset, "bottom")
    extremum = 2.04  # equivalent to u = .01 on the unsplit bottom quadratic
    assert extremum < first.t_range[0]
    angle = math.atan(12 * (1 - 2 * .01) / 8)
    pivot = 2 - 3j

    def fail(*args, **kwargs):
        pytest.fail("Rotating an existing boundary must not resolve topology again")

    monkeypatch.setattr(_offset, "offset_path", fail)
    monkeypatch.setattr(_topology, "source_region", fail)
    rotated = inset.rotated(linear_angle(radians=angle), about=pivot)
    rotated_first, _ = by_source(rotated, "bottom")
    assert rotated.rings == inset.rings
    start = rotated_first.address(first.t_range[0])
    ymin = rotated_first.frame(start.t).position.imag
    assert rotated.bounds()[0][1] == pytest.approx(ymin, abs=1e-11)
    discarded = SourceAddress("bottom", extremum)
    design = rotated.path.frame(discarded)
    assert (design.position - design.normal).imag < ymin
    with pytest.raises(BoundaryAnchorError) as failure:
        rotated.frame(discarded)
    assert failure.value.reason == "parameter_trimmed"
    for address in (start, SourceAddress("bottom", 4., "left"),
                    SourceAddress("bottom", 4., "right"), SourceAddress("bottom", 6.)):
        assert_rotated_frame(inset.frame(address), rotated.frame(address), angle, pivot)


def test_rotated_join_reaches_interior_extremum_and_keeps_its_address():
    path = Path((polygon(0j, 10 + 0j, 10 + 10j, 10j),))
    expanded = path.offset(2)
    angle, pivot = math.pi / 6, 1 + 2j
    rotated = expanded.rotated(linear_angle(radians=angle), about=pivot)
    assert rotated.rings == expanded.rings
    join = next(p for p in expanded.rings[0]
                if p.join_id and p.join_id.incoming.segment_id == "edge0")
    xmax = join.address(2 / 3)
    assert isinstance(xmax, JoinAddress)
    assert_rotated_frame(expanded.frame(xmax), rotated.frame(xmax), angle, pivot)
    assert rotated.bounds()[1][0] == pytest.approx(rotated.frame(xmax).position.real)
    assert all(rotated.frame(join.address(t)).position.real < rotated.bounds()[1][0]
               for t in join.t_range)
    assert_bounds(rotated.rotated(linear_angle(radians=-angle), about=pivot).bounds(), expanded.bounds())

    # Rotation preserves the join ID and the surviving trim after a merge.
    merged = Path((
        polygon(0j, 5 + 0j, 5 + 5j, 5j, prefix="left"),
        polygon(6 + 0j, 11 + 0j, 11 + 5j, 6 + 5j, prefix="right"),
    )).offset(1)
    trimmed_join = next(p for p in merged.rings[0] if p.join_id
                        and p.join_id.incoming.segment_id == "left0")
    rotated_merge = merged.rotated(linear_angle(radians=angle), about=pivot)
    assert rotated_merge.rings == merged.rings
    address = trimmed_join.address(trimmed_join.t_range[1])
    assert_rotated_frame(merged.frame(address), rotated_merge.frame(address), angle, pivot)
    with pytest.raises(BoundaryAnchorError, match="parameter_trimmed"):
        rotated_merge.frame(JoinAddress(trimmed_join.join_id, .5))


def test_empty_bounds_and_rotation_arguments():
    empty_path = Path(())
    empty_boundary = Path((polygon(0j, 10 + 0j, 10 + 10j, 10j),)).offset(-6)
    for shape in (empty_path, empty_boundary):
        assert shape.bounds() is None
        assert shape.rotated(linear_angle(radians=.25), about=3j).bounds() is None
        for nonfinite in (math.inf, linear_angle(radians=math.inf)):
            with pytest.raises(ValueError, match="finite"):
                shape.rotated(nonfinite)
        with pytest.raises(TypeError, match="Angle or a number in degrees"):
            shape.rotated("90")
        with pytest.raises(ValueError, match="finite"):
            shape.rotated(linear_angle(radians=.25), about=complex(0., math.nan))


@pytest.mark.parametrize("rotation", [90, linear_angle(90), linear_angle(radians=math.pi / 2)])
def test_numeric_degrees_and_linear_angles_rotate_equivalently(rotation):
    path = Path((polygon(0j, 10 + 0j, 10 + 10j, 10j),))
    outer = path.offset(2)
    inset = path.offset(-1)
    pivot = 1 + 2j
    radians = math.pi / 2
    source = SourceAddress("edge0", .42)
    join = next(piece for piece in outer.rings[0] if piece.join_id).address(.4)
    trim, = by_source(inset, "edge0")

    for shape, address in ((path, source), (outer, join),
                           (inset, trim.address(trim.t_range[0]))):
        rotated = shape.rotated(rotation, about=pivot)
        in_radians = shape.rotated(linear_angle(radians=radians), about=pivot)
        assert_bounds(rotated.bounds(), in_radians.bounds())
        assert_rotated_frame(shape.frame(address), rotated.frame(address), radians, pivot)


def test_batched_outline_check_finds_the_same_contacts():
    from itertools import pairwise
    import random

    import numpy as np
    from pythonopenscad_path._topology import _uncertain_pairs, chord_contact, edge_pairs, edges

    random.seed(4)
    precision = 1e-9
    contacts = 0
    for _ in range(300):
        rings = []
        for _ in range(random.randint(1, 3)):
            points = [complex(random.randint(0, 5), random.randint(0, 5))
                      for _ in range(random.randint(3, 9))]
            if all(a != b for a, b in pairwise([*points, points[0]])):
                rings.append([*points, points[0]])
        if not rings:
            continue
        records = [edge for i, points in enumerate(rings) for edge in edges(i, range(len(points)), points)]
        order = {(edge.group, edge.index): i for i, edge in enumerate(records)}

        def neighbors(a, b):
            return a.group == b.group and (a.index - b.index) % a.count in (1, a.count - 1)

        expected = {frozenset((order[a.group, a.index], order[b.group, b.index]))
                    for a, b in edge_pairs(records, precision)
                    if (contact := chord_contact(a, b, precision)) is not None
                    and not (neighbors(a, b) and contact in ((0., 1.), (1., 0.)))}
        found = {frozenset(pair) for pair in _uncertain_pairs(
            np.array([edge.a for edge in records]), np.array([edge.b for edge in records]),
            np.array([edge.group for edge in records]), precision)}
        assert expected <= found
        contacts += len(expected)
    assert contacts > 100
