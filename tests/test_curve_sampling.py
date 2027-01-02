import math

import numpy as np
import pytest

from pythonopenscad_path import (
    BezierSpan, Contour, CubicBezier, EllipticalArc, Line, Path, SourceAddress,
    SourceSegment,
)


def test_circle_uses_fragment_rule_and_restricts_to_arc_interval():
    arc = EllipticalArc(0j, 2, 2j, 0., math.pi / 2)
    assert len(arc.sample_parameters(fa=30)) == 4  # 12 over a turn, 3 over this quarter
    assert len(arc.sample_parameters(fs=math.pi / 2)) == 3  # 8 over a turn
    assert len(arc.sample_parameters(fa=30, fs=math.pi / 2)) == 4  # meets both
    assert len(arc.sample_parameters(fa=60, fs=math.pi / 2)) == 3
    assert len(arc.sample_parameters(fa=360)) == 3  # Five-fragment floor over a turn.


@pytest.mark.parametrize("fa, fs", [(12, 2.), (12, .5), (40, .5), (5, 4.)])
@pytest.mark.parametrize("minor", [10., 9.99, 5.])
@pytest.mark.parametrize("sweep", [math.tau, -2.])
def test_circles_and_ellipses_meet_both_limits(fa, fs, minor, sweep):
    curve = EllipticalArc(0j, 10 + 0j, minor * 1j, .3, sweep)
    parameters = curve.sample_parameters(fa=fa, fs=fs)
    fine = np.linspace(parameters[:-1], parameters[1:], 65, axis=1)
    points, tangents = curve.evaluate(fine, direction="tangent")
    lengths = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)
    dots = np.clip((tangents[:, 0] * tangents[:, -1]).sum(axis=-1), -1., 1.)
    assert lengths.max() <= fs * (1 + 1e-9)
    assert np.degrees(np.arccos(dots)).max() <= fa * (1 + 1e-9)


def test_spline_probes_interior_turn_with_matching_end_tangents():
    curve = CubicBezier(0j, 1 + 0j, 2 + 3j, 3 + 3j)
    _, endpoints = curve.evaluate((0., 1.), direction="tangent")
    np.testing.assert_array_equal(endpoints[0], endpoints[1])
    parameters = curve.sample_parameters(fa=15)
    assert len(parameters) > 3
    assert parameters[0] == 0. and parameters[-1] == 1.
    _, tangents = curve.evaluate(parameters, direction="tangent")
    dots = (tangents[:-1] * tangents[1:]).sum(axis=1)
    assert np.max(np.degrees(np.arccos(np.clip(dots, -1., 1.)))) <= 15. + 1e-10


def test_rational_piece_keeps_native_domain_and_limit_frames_at_a_trim():
    arc = BezierSpan((2 + 0j, 2 + 2j, 2j), (1., math.sqrt(.5), 1.))
    path = Path((Contour((
        SourceSegment.from_curve("rational", arc, (2., 9.)),
        SourceSegment.from_curve("left", Line(2j, 0j)),
        SourceSegment.from_curve("base", Line(0j, 2 + 0j)),
    )),))
    inset = path.offset(-.1)
    piece = next(piece for piece in inset.rings[0] if piece.source_id == "rational")
    assert 2 < piece.t_range[0] < piece.t_range[1] < 9
    samples = piece.sample(fa=13, fs=.3)
    assert len(samples) > 5
    assert (samples[0].address.t, samples[-1].address.t) == piece.traversal_range
    for sample in samples:
        assert isinstance(sample.address, SourceAddress)
        assert sample.frame == inset.frame(sample.address)
    positions = np.asarray([sample.frame.position for sample in samples])
    assert np.max(abs(np.diff(positions))) <= .3 + 1e-10


def test_circular_offset_length_uses_the_resolved_radius_and_count_wins():
    path = Path((Contour((SourceSegment.from_curve(
        "circle", EllipticalArc(0j, 2, 2j, 0., math.tau), (2., 6.),
    ),)),))
    boundary = path.offset(1)
    assert len(boundary.sample(fs=math.pi / 2)[0][0]) == 13
    samples = boundary.sample(fn=6, fa=2, fs=.01)[0][0]
    assert len(samples) == 7
    assert samples[0].address == SourceAddress("circle", 2., "right")
    assert samples[-1].address == SourceAddress("circle", 6., "left")


def test_sampling_validates_values_and_bounds_subdivision():
    line = Line(0j, 1 + 0j)
    for resolution in (-1., 0., math.inf, math.nan):
        with pytest.raises(ValueError, match="finite and positive"):
            line.sample_parameters(fs=resolution)
    with pytest.raises(ValueError, match="subdivision limit"):
        line.sample_parameters(fs=1e-12)
    assert list(line.sample_parameters(fa=15)) == [0., 1.]
    assert list(line.sample_parameters(fs=.25)) == [0., .25, .5, .75, 1.]
