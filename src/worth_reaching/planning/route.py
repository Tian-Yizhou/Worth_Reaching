"""An ordered instruction shared by planners, executors and deletion experiments."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, eq=False)
class Route[Target]:
    """A terminal goal with zero or more intermediate targets.

    Only the order is frozen. Array payloads are shared and must be treated as
    read-only. History, remaining budget and randomness belong to the caller.
    """

    goal: Target
    intermediates: tuple[Target, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.intermediates, tuple):
            raise TypeError("intermediates must be a tuple")

    @property
    def targets(self) -> tuple[Target, ...]:
        """Targets in execution order. A direct route contains just the goal."""
        return (*self.intermediates, self.goal)

    def without(self, start: int, stop: int) -> "Route[Target]":
        """Remove the nonempty half-open span [start, stop) by position."""
        if not 0 <= start < stop <= len(self.intermediates):
            raise IndexError("expected a nonempty span of intermediate targets")
        points = self.intermediates
        return Route(self.goal, points[:start] + points[stop:])
