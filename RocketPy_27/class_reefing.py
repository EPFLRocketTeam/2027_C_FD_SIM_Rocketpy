"""Reefing inputs and calculations for the RocketPy flight model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook


def interpolate_curve(curve: Iterable[tuple[float, float]], x: float) -> float:
    """Linearly interpolate a curve and clamp outside its input range."""
    points = sorted((float(a), float(b)) for a, b in curve)
    if len(points) < 2:
        raise ValueError("The reefing Cd curve requires at least two points")
    if any(points[i][0] == points[i - 1][0] for i in range(1, len(points))):
        raise ValueError("Curve dimensionless-number values must be unique")
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            fraction = (x - x0) / (x1 - x0)
            return y0 + fraction * (y1 - y0)
    raise RuntimeError("Failed to interpolate reefing curve")


@dataclass(frozen=True)
class ReefingConfiguration:
    open_cd: float
    open_area: float
    reefing_ratio: float
    curve: tuple[tuple[float, float], ...]
    trigger_altitude: float
    reefed_area: float | None = None
    spill_hole_area: float = 0.0
    reef_lag: float = 0.0
    unreefed_lag: float = 0.0

    def __post_init__(self):
        if self.open_cd <= 0 or self.open_area <= 0:
            raise ValueError("open_cd and open_area must be positive")
        if not 0 <= self.reefing_ratio <= 1:
            raise ValueError("reefing_ratio must be between 0 and 1")
        if self.trigger_altitude < 0:
            raise ValueError("trigger_altitude cannot be negative")

    @property
    def dimensionless_number(self) -> float:
        return self.reefing_ratio

    @property
    def reefed_cd(self) -> float:
        return interpolate_curve(self.curve, self.dimensionless_number)

    @property
    def effective_open_area(self) -> float:
        return self.open_area - self.spill_hole_area

    @property
    def effective_reefed_area(self) -> float:
        area = self.reefed_area or self.open_area * self.reefing_ratio**2
        return area - self.spill_hole_area

    @property
    def open_cd_s(self) -> float:
        return self.open_cd * self.effective_open_area

    @property
    def reefed_cd_s(self) -> float:
        return self.reefed_cd * self.effective_reefed_area

    def summary(self) -> dict[str, float]:
        return {
            "dimensionless_number": self.dimensionless_number,
            "reefed_cd": self.reefed_cd,
            "reefed_area": self.effective_reefed_area,
            "reefed_cd_s": self.reefed_cd_s,
            "open_cd_s": self.open_cd_s,
        }


def _table(ws) -> dict[str, object]:
    values = {}
    for name, value in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        if isinstance(name, str) and value is not None:
            values[name.strip()] = value
    return values


def read_reefing(filepath: str | Path, sheet_name: str = "Reefing") -> ReefingConfiguration:
    """Read scalars from A:B and curve points from D:E of a workbook sheet."""
    path = Path(filepath)
    wb = load_workbook(path, data_only=True, read_only=True)
    actual = next((s for s in wb.sheetnames if s.strip().lower() == sheet_name.lower()), None)
    if actual is None:
        raise ValueError(f"Sheet {sheet_name!r} not found in {path.name}")
    ws = wb[actual]
    values = _table(ws)
    curve = [
        (float(x), float(cd))
        for x, cd in ws.iter_rows(min_row=2, min_col=4, max_col=5, values_only=True)
        if isinstance(x, (int, float)) and isinstance(cd, (int, float))
    ]
    required = {"open_cd", "open_area", "reefing_ratio", "trigger_altitude"}
    missing = required - values.keys()
    if missing or len(curve) < 2:
        raise ValueError(f"Reefing sheet incomplete: missing {sorted(missing)} or too few curve points")

    def number(key, default=0.0):
        value = values.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric")
        return float(value)

    return ReefingConfiguration(
        open_cd=number("open_cd"),
        open_area=number("open_area"),
        reefing_ratio=number("reefing_ratio"),
        curve=tuple(curve),
        trigger_altitude=number("trigger_altitude"),
        reefed_area=number("reefed_area") if "reefed_area" in values else None,
        spill_hole_area=number("spill_hole_area"),
        reef_lag=number("reef_lag"),
        unreefed_lag=number("unreefed_lag"),
    )
