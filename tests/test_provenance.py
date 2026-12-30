import sys
from traceback import FrameSummary

from pythonopenscad_path import (
    Contour, Line, Path, PathFactoryLayer, SourceLocation, SourceSegment, capture_provenance,
)


def test_capture_and_preserve():
    start = sys._getframe().f_lineno
    curve = Line(0j, 2)
    edge = SourceSegment.from_curve("base", curve)
    contour = Contour((edge, SourceSegment.from_curve("right", Line(2, 2j)),
                       SourceSegment.from_curve("left", Line(2j, 0j))))
    path = Path((contour,))
    boundary = path.offset(.1)
    layer = PathFactoryLayer(1, boundary)
    for item, delta in zip((curve, edge, contour, path, boundary, layer), (1, 2, 3, 5, 6, 7)):
        assert item.provenance == SourceLocation(__file__, start + delta)
    turned = boundary.rotated(30)
    assert turned.provenance == boundary.provenance
    assert turned.path.provenance == path.provenance
    rotated = turned.path.contours[0].segments[0]
    assert rotated.provenance == edge.provenance
    assert rotated.spans[0].curve.provenance == curve.provenance


def test_adapter_and_unknown(monkeypatch):
    source = SourceLocation.from_trace(FrameSummary("user.py", 21, "model"))
    def fail(*args):
        raise AssertionError("explicit provenance must skip capture")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "_getframe", fail)
        line = Line(0j, 2, provenance=source)
        segment = SourceSegment.from_curve("a", line, provenance=source)
        unknown = SourceSegment.from_curve("a", line, provenance=None)
    assert segment.provenance is source
    assert (source.filename, source.lineno) == ("user.py", 21)
    assert unknown.provenance is None
    assert segment == unknown and hash(segment) == hash(unknown)
    assert "user.py" not in repr(segment)


def test_public_wrapper():
    def entry():
        return capture_provenance()
    assert entry() == SourceLocation(__file__, sys._getframe().f_lineno)
