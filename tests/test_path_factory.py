import pytest

from pythonopenscad_path import (
    Contour, Line, Path, PathFactory, PathFactoryLayer, SourceAddress, SourceSegment,
)


def rectangle(width):
    points = (0j, width + 0j, width + 2j, 2j)
    return Path((Contour(tuple(SourceSegment.from_curve(str(i), Line(a, b))
                               for i, (a, b) in enumerate(zip(points, points[1:] + points[:1])))),))


class Expanding(PathFactory):
    def samples(self):
        return iter((0., .2, 1.))

    def layer(self, r):
        return PathFactoryLayer(10 * r**2, rectangle(3 + r))

    def derivative(self, r, address):
        assert address.segment_id == "0"
        return address.t, 0., 20 * r

    def boundaries(self, r):
        return {"front-right": SourceAddress("0", 1., "left")}


def test_factory_evaluates_outline_and_derivative_between_render_samples():
    factory = Expanding()
    r = .44
    address = SourceAddress("0", .6)
    assert factory.parameters() == (0., .2, 1.)
    assert factory.layer(r).position == pytest.approx(1.936)
    assert factory.layer(r).outline.frame(address).position == pytest.approx(2.064)
    assert factory.derivative(r, address) == pytest.approx((.6, 0., 8.8))
    assert factory.boundaries(r)["front-right"] == SourceAddress("0", 1., "left")
    assert factory.corners(r) == {}


def test_factory_layer_checks_and_snapshots_contour_selectors():
    selector = SourceAddress("0", .6)
    contours = {"body": selector}
    offset = rectangle(3).offset(.2)
    layer = PathFactoryLayer(12, offset, contours)
    contours.clear()
    assert layer.contours == {"body": selector}
    assert layer.outline is offset
    with pytest.raises(TypeError, match="Path or OffsetBoundary"):
        PathFactoryLayer(12, None)
    with pytest.raises(ValueError, match="finite"):
        PathFactoryLayer(float("inf"), offset)
    with pytest.raises(ValueError, match="names and analytic addresses"):
        PathFactoryLayer(12, offset, {"": selector})
    with pytest.raises(TypeError):
        PathFactory()


@pytest.mark.parametrize("schedule", [(), (0, 0, 1), (0, .8, .2, 1), (0, float("nan"), 1)])
def test_factory_parameters_reject_invalid_schedule(schedule):
    class Invalid(Expanding):
        def samples(self):
            return schedule

    with pytest.raises(ValueError, match="strictly increase from 0 to 1"):
        Invalid().parameters()


def test_apex_is_an_explicit_finite_section():
    from pythonopenscad_path import PathFactoryApex

    class Cone(Expanding):
        def layer(self, r):
            if r == 1.:
                return PathFactoryApex(10., 2 + 3j)
            return super().layer(r)

    factory = Cone()
    assert factory.layer(1.) == PathFactoryApex(10, 2 + 3j)
    assert isinstance(factory.layer(.99), PathFactoryLayer)
    assert factory.apex_tangent(1., SourceAddress("0", .4)) is None
    for position, point in ((float("nan"), 0j), (10., complex(0., float("inf")))):
        with pytest.raises(ValueError, match="apex position and point must be finite"):
            PathFactoryApex(position, point)


def test_sampling_context_adds_to_required_parameters_and_keeps_legacy_samples():
    from pythonopenscad_path import PathFactorySamplingContext

    context = PathFactorySamplingContext(-180., "rotational", .02, fn=36, fa=5., fs=1.)
    assert Expanding().parameters(context) == (0., .2, 1.)
    assert context.extent == -180. and context.mode == "rotational"
    assert context.tolerance == .02 and context.fn == 36

    class Informed(Expanding):
        def additional_samples(self, settings):
            assert settings is context
            return (.75, .2, .5)

    assert Informed().parameters() == (0., .2, 1.)
    assert Informed().parameters(context) == (0., .2, .5, .75, 1.)


def test_sampling_hook_errors_propagate_and_additions_must_be_in_range():
    from pythonopenscad_path import PathFactorySamplingContext

    context = PathFactorySamplingContext(10., "linear", .01, scale=(1.5, .5), slices=4)

    class BadHook(Expanding):
        def additional_samples(self, settings):
            raise TypeError("failure inside factory sampling")

    class BadParameter(Expanding):
        def additional_samples(self, settings):
            return (float("nan"),)

    with pytest.raises(TypeError, match="failure inside factory sampling"):
        BadHook().parameters(context)
    with pytest.raises(ValueError, match="Additional PathFactory samples"):
        BadParameter().parameters(context)
