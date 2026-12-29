import math

import numpy as np
import pytest

from pythonopenscad_path._curves import Arc, Close, CubicBezier, Line, Move, QuadraticBezier
from pythonopenscad_path._svg_path import parse_segments


@pytest.mark.parametrize(("curve", "midpoint", "derivative"), [
    (Line(1+2j, 5+6j), (3, 4), (4, 4)),
    (Close(1+2j, 5+6j), (3, 4), (4, 4)),
    (QuadraticBezier(0j, 2+4j, 4+0j), (2, 2), (4, 0)),
    (CubicBezier(0j, 4j, 4+4j, 4+0j), (2, 3), (6, 0)),
])
def test_polynomial_values_and_derivatives(curve, midpoint, derivative):
    positions, derivatives = curve.evaluate([[0., .5, 1.]], direction="derivative")
    assert positions.shape == derivatives.shape == (1, 3, 2)
    np.testing.assert_allclose(positions[0, 1], midpoint)
    np.testing.assert_allclose(derivatives[0, 1], derivative)
    np.testing.assert_equal(positions[0, 0], (curve.start.real, curve.start.imag))
    np.testing.assert_equal(positions[0, 2], (curve.end.real, curve.end.imag))
    assert curve.evaluate(.5).shape == (2,)


@pytest.mark.parametrize("angle", [.8, 4.9, -.8, -4.9])
def test_rotated_ellipse_against_center_geometry_and_finite_difference(angle):
    # Construct endpoint input from an independent center-based ellipse.
    center = np.array([3., -2.])
    phi = math.radians(37)
    rotation = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    axes = rotation @ np.diag([8., 3.])
    start_angle = .4

    def point(phase):
        return center + axes @ np.array([math.cos(phase), math.sin(phase)])

    start = complex(*point(start_angle))
    end = complex(*point(start_angle + angle))
    curve = Arc(start, end, 8+3j, 37, abs(angle) > math.pi, angle > 0)
    t = np.linspace(.05, .95, 19)
    phases = start_angle + t*angle
    # Include a shear, reflection and nonuniform scale in the output space.
    matrix = (-2., .5, .3, 1.2, 7., -8.)
    linear = np.array([[-2., .3], [.5, 1.2]])
    translation = matrix[-2:]
    golden_positions = np.array([point(phase) for phase in phases]) @ linear.T + translation
    golden_derivative = (angle * np.column_stack((-np.sin(phases), np.cos(phases)))
                         @ (linear @ axes).T)
    positions, derivatives = curve.evaluate(t, matrix=matrix, direction="derivative")
    np.testing.assert_allclose(positions, golden_positions, atol=1e-12)
    np.testing.assert_allclose(derivatives, golden_derivative, atol=1e-12)

    step = 1e-6
    numeric = (curve.evaluate(t+step, matrix=matrix) - curve.evaluate(t-step, matrix=matrix)) / (2*step)
    np.testing.assert_allclose(derivatives, numeric, rtol=1e-7, atol=2e-8)
    _, tangents = curve.evaluate(t, matrix=matrix, direction="tangent")
    _, normals = curve.evaluate(t, matrix=matrix, direction="normal")
    np.testing.assert_allclose(tangents, golden_derivative / np.linalg.norm(
        golden_derivative, axis=-1, keepdims=True))
    np.testing.assert_allclose(normals, np.column_stack((-tangents[:, 1], tangents[:, 0])))


@pytest.mark.parametrize(("sweep", "height", "start_tangent"), [
    (True, -10, (0, -1)),
    (False, 10, (0, 1)),
])
def test_corrected_circle_evaluates_endpoints_and_sweep(sweep, height, start_tangent):
    curve = Arc(0j, 20+0j, 2+2j, 0., False, sweep)
    positions, tangents = curve.evaluate([0., .5, 1.], direction="tangent")
    np.testing.assert_allclose(positions, [(0, 0), (10, height), (20, 0)], atol=1e-12)
    np.testing.assert_allclose(tangents[0], start_tangent, atol=1e-12)
    np.testing.assert_allclose(tangents[1], (1, 0), atol=1e-12)


def test_shallow_arc_on_an_ellipse_with_a_large_radius():
    curve = Arc(0j, 20+0j, 1e16+1e16j, 0., False, True)
    positions, tangents = curve.evaluate([0., .25, .5, .75, 1.], direction="tangent")
    np.testing.assert_allclose(positions[:, 0], [0, 5, 10, 15, 20], atol=1e-12)
    np.testing.assert_allclose(positions[:, 1], 0, atol=1e-12)
    np.testing.assert_allclose(tangents, np.tile([1, 0], (5, 1)), atol=1e-12)


def test_stationary_and_zero_radius_direction():
    zero_radius = Arc(1+2j, 5+2j, 0+3j, 10., True, False)
    position, tangent = zero_radius.evaluate(.5, direction="tangent")
    np.testing.assert_equal(position, (3, 2))
    np.testing.assert_equal(tangent, (1, 0))
    curve = Arc(1+2j, 1+2j, 5+3j, 0., False, True)
    position, normal = curve.evaluate(.5, direction="normal")
    np.testing.assert_equal(position, (1, 2))
    np.testing.assert_equal(normal, (0, 0))
    stationary = QuadraticBezier(0j, 1+0j, 0j)
    _, tangent = stationary.evaluate(.5, direction="tangent")
    np.testing.assert_equal(tangent, (0, 0))
    _, normal = zero_radius.evaluate(.5, matrix=(0., 0., 0., 1., 4., 5.), direction="normal")
    np.testing.assert_equal(normal, (0, 0))


def test_repeated_relative_smooth_and_close_commands():
    segments = parse_segments("m1 2 3 4 h5v-6 q1 2 4 0t4 0 4 0 s2 3 4 0 2-3 4 0z"
                              "l-1 2 M.5.5L1.e1-2.5")
    assert segments == (
        Move(1+2j), Line(1+2j, 4+6j), Line(4+6j, 9+6j), Line(9+6j, 9+0j),
        QuadraticBezier(9+0j, 10+2j, 13+0j),
        QuadraticBezier(13+0j, 16-2j, 17+0j),
        QuadraticBezier(17+0j, 18+2j, 21+0j),
        CubicBezier(21+0j, 21+0j, 23+3j, 25+0j),
        CubicBezier(25+0j, 27-3j, 27-3j, 29+0j),
        Close(29+0j, 1+2j), Line(1+2j, 0+4j),
        Move(.5+.5j), Line(.5+.5j, 10-2.5j),
    )


def test_compact_arc_flags_and_repetition():
    assert parse_segments("M0 0 a5 3 20 0110 0 5 3 20 10-10 0") == (
        Move(0j), Arc(0j, 10+0j, 5+3j, 20., False, True),
        Arc(10+0j, 0j, 5+3j, 20., True, False),
    )


@pytest.mark.parametrize("data", [
    "L0 0", "M0 0 L", "M0 0 L1", "M0 0 X1 2", "M0 0 H1e309", "M0 0 H1e+",
    "M0 0 A5 3 0 21 10 0", "M0 0 A5 3 0 0", "M0 0 z 1 2",
    "M,0 0", "M0,,0", "M0 0,",
])
def test_rejects_malformed_commands_without_silently_truncating(data):
    with pytest.raises(ValueError):
        parse_segments(data)
