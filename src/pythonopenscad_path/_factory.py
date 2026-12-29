"""Analytic outlines and derivatives along a variable sweep."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

from ._path import JoinAddress, OffsetBoundary, Path, SourceAddress


PathAddress = SourceAddress | JoinAddress


@dataclass(frozen=True)
class PathFactoryApex:
    """A sweep endpoint at a physical height or angle and a local XY point."""

    position: float
    point: complex

    def __post_init__(self):
        point = complex(self.point)
        if not all(map(math.isfinite, (self.position, point.real, point.imag))):
            raise ValueError("PathFactory apex position and point must be finite")
        object.__setattr__(self, "position", float(self.position))
        object.__setattr__(self, "point", point)


@dataclass(frozen=True)
class PathFactoryLayer:
    """A planar outline at physical height or angle, with optional ring selectors."""

    position: float
    outline: Path | OffsetBoundary
    contours: Mapping[str, PathAddress] = field(default_factory=dict)

    def __post_init__(self):
        if not math.isfinite(self.position):
            raise ValueError("PathFactory layer position must be finite")
        if not isinstance(self.outline, (Path, OffsetBoundary)):
            raise TypeError("PathFactory layer outline must be a Path or OffsetBoundary")
        selectors = dict(self.contours)
        if any(not isinstance(name, str) or not name or not isinstance(address, (SourceAddress, JoinAddress))
               for name, address in selectors.items()):
            raise ValueError("PathFactory contours need nonempty names and analytic addresses")
        object.__setattr__(self, "position", float(self.position))
        object.__setattr__(self, "contours", MappingProxyType(selectors))


class PathFactory(ABC):
    """Supply analytic sections along a normalized sweep parameter r in [0, 1]."""

    @abstractmethod
    def samples(self) -> Iterable[float]:
        """Yield the ordered render parameters, including 0 and 1."""

    @abstractmethod
    def layer(self, r: float) -> PathFactoryLayer | PathFactoryApex:
        """Evaluate a section at any r, or an apex at r=0 or r=1."""

    @abstractmethod
    def derivative(self, r: float, address: PathAddress) -> tuple[float, float, float] | None:
        """Return exact (dx/dr, dy/dr, dposition/dr) at a fixed address, or None.

        At an apex this is the one-sided limit at the address before collapse.
        """

    def apex_tangent(self, r: float, address: PathAddress) -> complex | None:
        """Return the limiting local XY tangent in ring traversal order, or None.

        The address belongs to the entering or leaving contour. The renderer
        can query interior source parameters to shade individual fan faces.
        """
        return None

    def boundaries(self, r: float) -> Mapping[str, PathAddress]:
        """Map stable feature names to addresses to pin between sampled layers."""
        return {}

    def parameters(self) -> tuple[float, ...]:
        """Return a validated snapshot of the factory's sampling schedule."""
        samples = tuple(float(value) for value in self.samples())
        if (len(samples) < 2 or samples[0] != 0. or samples[-1] != 1.
                or not all(map(math.isfinite, samples))
                or any(a >= b for a, b in zip(samples, samples[1:]))):
            raise ValueError("PathFactory samples must strictly increase from 0 to 1")
        return samples
