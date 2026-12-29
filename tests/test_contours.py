import math
from xml.etree import ElementTree

import pytest
from pythonopenscad_path import svg_to_contours
from pythonopenscad_path._svg import _read_paths
from pythonopenscad_path._curves import Arc, Close, CubicBezier, Move, QuadraticBezier


FRAME = 'width="100mm" height="100mm" viewBox="0 0 100 100"'
OUTER = "M0 0H20V20H0Z"
INNER = "M5 5H15V15H5Z"
INNER_REVERSE = "M5 5V15H15V5Z"


def svg(tmp_path, body, viewport=FRAME):
    file = tmp_path / "test.svg"
    file.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" {viewport}>{body}</svg>',
                    encoding="utf-8")
    return file


def area(ring):
    return sum(x1 * y2 - y1 * x2
               for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1])) / 2


def bounds(contours):
    xs, ys = zip(*(point for ring in contours for point in ring))
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize(("rule", "inner", "areas"), [
    ("evenodd", INNER, [-100, 400]),
    ("evenodd", INNER_REVERSE, [-100, 400]),
    ("nonzero", INNER, [400]),
    ("nonzero", INNER_REVERSE, [-100, 400]),
])
def test_compound_winding(tmp_path, rule, inner, areas):
    path = svg(tmp_path, f'<g fill-rule="{rule}"><path d="{OUTER} {inner}"/></g>')
    assert sorted(map(area, svg_to_contours(path))) == areas


def test_path_fills_are_resolved_before_union(tmp_path):
    file = svg(tmp_path, f'''
        <path fill-rule="evenodd" d="{OUTER} {INNER}"/>
        <path d="{INNER_REVERSE}"/>
        <path fill-rule="evenodd" d="M10 0H30V20H10Z"/>
        <path d="M35 0H45V10H35"/>
    ''')
    assert sorted(map(area, svg_to_contours(file))) == [100, 600]


def test_self_intersection(tmp_path):
    file = svg(tmp_path, '<path fill-rule="evenodd" d="M0 0L20 20H0L20 0Z"/>')
    assert sorted(map(area, svg_to_contours(file))) == [100, 100]


@pytest.mark.parametrize(("definition", "expect"), [
    ("M0 0Q10 20 20 0Z", 400/3),
    ("M0 0C0 20 20 20 20 0Z", 240),
    ("M0 10 A10 10 0 0120 10 a10 10 0 01-20 0Z", 100*math.pi),
    ("M0 0 A0 10 0 0 1 20 0V10H0Z", 200),
    ("M0 0H20V20H0Zl5-5h-5Z", 412.5),
])
def test_curves_and_path_commands(tmp_path, definition, expect):
    file = svg(tmp_path, f'<path d="{definition}"/>')
    assert sum(map(area, svg_to_contours(file))) == pytest.approx(expect, abs=.35)


def test_viewport_and_transform_order(tmp_path):
    file = svg(tmp_path, '''
        <g transform="translate(10 20), rotate(90)">
          <path transform="scale(2 3)" d="M1 0H3V2H1Z"/>
        </g>
    ''', 'width="4cm" height="10mm" viewBox="-10 10 40 20" preserveAspectRatio="xMaxYMin meet"')
    assert bounds(svg_to_contours(file)) == pytest.approx((27, 2, 30, 4))
    assert sum(map(area, svg_to_contours(file))) == pytest.approx(6)


def test_reflected_curve_with_nonuniform_viewbox(tmp_path):
    file = svg(tmp_path, '''
        <path transform="matrix(-1 0 0 1 20 0)" d="M0 0Q10 20 20 0Z"/>
    ''', 'width="2in" height="25.4mm" viewBox="0 0 20 20" preserveAspectRatio="none"')
    contours = svg_to_contours(file)
    assert bounds(contours) == pytest.approx((0, 12.7, 50.8, 25.4))
    assert sum(map(area, contours)) == pytest.approx(400 / 3 * 2.54 * 1.27, rel=.002)


@pytest.mark.parametrize(("viewport", "expected"), [
    ('', (0, -25.4, 25.4, 0)),
    ('width="96" height="96px"', (0, 0, 25.4, 25.4)),
    ('viewBox="0 0 96 96"', (0, 0, 25.4, 25.4)),
    ('width="1in" viewBox="0 0 96 96"', (0, 0, 25.4, 25.4)),
    ('height="72pt" viewBox="0 0 96 96"', (0, 0, 25.4, 25.4)),
])
def test_absolute_dimensions(tmp_path, viewport, expected):
    file = svg(tmp_path, '<path d="M0 0H96V96H0Z"/>', viewport)
    assert bounds(svg_to_contours(file)) == pytest.approx(expected)


def test_visibility_and_path_identity_before_flattening(tmp_path):
    file = svg(tmp_path, '''
      <defs><path id="definition" d="M0 0H12V12Z"/></defs>
      <path id="hidden" fill="none" stroke="black" d="M0 0H12V12Z"/>
      <g visibility="hidden" transform="translate(2 3)">
        <path id="part" style="visibility:visible;fill-rule:evenodd"
              d="M0 0Q1 2 3 4 C4 3 5 2 6 0 Z M7 0 A2 2 0 0 1 11 0 Z"/>
      </g>
      <path id="second" d="M0 0H12V12Z"/>
    ''')
    part, second = _read_paths(file)
    assert [part.element_id, second.element_id] == ["part", "second"]
    assert [part.source_index, second.source_index] == [2, 3]
    assert part.fill_rule == "evenodd"
    assert part.matrix == (1, 0, 0, -1, 2, 97)
    assert [type(segment) for segment in part.segments] == [
        Move, QuadraticBezier, CubicBezier, Close, Move, Arc, Close,
    ]
    assert part.segments[1].control == 1 + 2j


@pytest.mark.parametrize(("body", "message"), [
    ('<rect width="1" height="1"/>', "<rect>"),
    ('<svg><path d="M0 0L1 0L1 1Z"/></svg>', "<svg>"),
    ('<use href="#part"/>', "<use>"),
    ('<g clip-path="url(#clip)"/>', "clip-path"),
    ('<defs><style>.part { fill: none }</style></defs>', "stylesheets"),
    ('<path id="wrong" d="M0 0x L1 0L1 1Z"/>', "wrong"),
    ('<path d="M0 0C1 2Z"/>', "Invalid path element"),
    ('<path d="M0 0L1e300 0L0 1Z"/>', "coordinates"),
    ('<path fill="url(#paint)" d="M0 0L1 0L1 1Z"/>', "fill paint"),
])
def test_reports_unsupported_or_malformed_geometry(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        svg_to_contours(svg(tmp_path, body))


def test_malformed_xml_and_external_stylesheet(tmp_path):
    file = tmp_path / "test.svg"
    file.write_text("<svg>", encoding="utf-8")
    with pytest.raises(ValueError, match="test.svg") as exc:
        svg_to_contours(file)
    assert isinstance(exc.value.__cause__, ElementTree.ParseError)
    file.write_text('<?xml-stylesheet href="style.css"?><svg/>', encoding="utf-8")
    with pytest.raises(ValueError, match="stylesheets"):
        svg_to_contours(file)
