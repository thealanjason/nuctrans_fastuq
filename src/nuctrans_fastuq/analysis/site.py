from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from nuctrans_fastuq.surrogate.data_io import QOI_DEFAULT


@dataclass
class Unit:
    """One stratigraphic unit: its name, top/bottom depth (metres, negative downward), and lithologies."""

    name: str
    top: float
    bottom: float
    lithologies: list[str]


@dataclass
class Site:
    """A stratigraphic column: an ordered list of Units, which one is the host rock, and where the
    repository sits within it.

    boundary_keys: {(unit name, "top" or "bottom"): rock_interface.yaml key} for every unit edge --
        a unit's top shares its key with the unit above's bottom when there is no explicit "<unit>_top"
        entry (e.g. "Host_rock"'s top is keyed "Aptian_bottom").
    boundary_ranges: {rock_interface.yaml key: (value_min, value_max)}, only for the boundaries this
        site's case treats as uncertain (``uncertain_parameters.geometry.rock_interface``).
    surrogate_qoi: this case's ``surrogate.qoi`` settings (unit/factor/signed/floor fed to the
        surrogate's training data; see ``nuctrans_fastuq.surrogate.data_io.QOI_DEFAULT``), merged over
        the defaults -- used to floor raw high-fidelity values the same way before plotting them.
    """

    name: str
    units: list[Unit]
    host_unit: str = "Host_rock"
    repository_depth: float | None = None
    analysis: dict = field(default_factory=dict)
    boundary_keys: dict = field(default_factory=dict)
    boundary_ranges: dict = field(default_factory=dict)
    surrogate_qoi: dict = field(default_factory=lambda: dict(QOI_DEFAULT))

    def unit(self, name):
        """The Unit named ``name``; raises KeyError if the site has no such unit."""
        for u in self.units:
            if u.name == name:
                return u
        raise KeyError(
            f"Unit {name!r} not in site {self.name}; units: {[u.name for u in self.units]}"
        )

    @property
    def host(self):
        """The host-rock Unit (``self.unit(self.host_unit)``)."""
        return self.unit(self.host_unit)

    def zone_range(self, zone):
        """(top, bottom) of a zone given as a unit name or a (z1, z2) tuple."""
        if isinstance(zone, str):
            u = self.unit(zone)
            return u.top, u.bottom
        return max(zone), min(zone)


def _scalar(entry):
    """The scalar value of a rock_interface.yaml entry, whichever of its three shapes it's given in."""
    return (
        entry[0]["value"]
        if isinstance(entry, list)
        else entry["value"] if isinstance(entry, dict) else float(entry)
    )


def _scalar_field(entry, field_name):
    """``entry[field_name]`` for a rock_interface.yaml entry (list- or dict-shaped); ``None`` if absent."""
    e = entry[0] if isinstance(entry, list) else entry
    return e.get(field_name) if isinstance(e, dict) else None


def _split_boundary_name(z):
    """``(unit name, "top"/"bottom")`` from a ``"<unit>_top"``/``"<unit>_bottom"`` string."""
    for suffix, which in (("_top", "top"), ("_bottom", "bottom")):
        if z.endswith(suffix):
            return z[: -len(suffix)], which
    raise ValueError(f"depth name {z!r} must end with '_top' or '_bottom'")


def resolve_depth(site, z):
    """Numeric depth for ``z``: itself if already a number, or ``site``'s unit top/bottom named by a
    ``"<unit>_top"``/``"<unit>_bottom"`` string (e.g. ``"Host_rock_bottom"``)."""
    if isinstance(z, str):
        name, which = _split_boundary_name(z)
        unit = site.unit(name)
        return unit.top if which == "top" else unit.bottom
    return float(z)


def boundary_key(site, z):
    """The rock_interface.yaml key underlying a ``"<unit>_top"``/``"<unit>_bottom"`` location ``z``
    (e.g. ``"Aptian_bottom"`` for ``"Host_rock_top"``, since the two units share that boundary); ``None``
    for a numeric ``z`` or one with no backing geometry key (e.g. a hardcoded surface top).
    """
    if not isinstance(z, str):
        return None
    name, which = _split_boundary_name(z)
    return site.boundary_keys.get((name, which))


def load_site(case_dir, case_yaml=None, host_unit="Host_rock"):
    """Load a site from a case directory (``<case>.yaml``, ``site_data/<site>.yaml``, ``geometry/rock_interface.yaml``).

    case_dir: the case directory to load from.
    case_yaml: path to the case YAML; defaults to ``case_dir/<case_dir.name>.yaml``.
    host_unit: name of the host-rock unit within the case's units.
    """
    case_dir = Path(case_dir)
    case_yaml = Path(case_yaml) if case_yaml else case_dir / f"{case_dir.name}.yaml"
    case = yaml.safe_load(case_yaml.read_text()) if case_yaml.exists() else {}
    site_name = (case.get("communication_sdh") or {}).get("site_name")
    site_file = (
        case_dir / "site_data" / f"{site_name}.yaml"
        if site_name
        else next((case_dir / "site_data").glob("*.yaml"))
    )
    site_data = yaml.safe_load(site_file.read_text())
    geometry = yaml.safe_load(
        (case_dir / "geometry" / "rock_interface.yaml").read_text()
    )

    bottoms = {
        k[: -len("_bottom")]: _scalar(v)
        for k, v in geometry.items()
        if k.endswith("_bottom")
    }
    tops = {
        k[: -len("_top")]: _scalar(v) for k, v in geometry.items() if k.endswith("_top")
    }
    order = sorted(bottoms, key=lambda n: -bottoms[n])
    units, boundary_keys, prev, prev_name = [], {}, None, None
    for n in order:
        if n in tops:
            top, boundary_keys[n, "top"] = tops[n], f"{n}_top"
        elif prev is not None:
            top, boundary_keys[n, "top"] = prev, f"{prev_name}_bottom"
        else:
            top = 0.0
        boundary_keys[n, "bottom"] = f"{n}_bottom"
        lith = (site_data.get(n) or {}).get("simplified_lithology") or []
        if not lith:
            warnings.warn(f"No simplified_lithology for unit {n} in {site_file.name}")
        units.append(Unit(n, top, bottoms[n], list(lith)))
        prev, prev_name = bottoms[n], n

    uncertain_boundaries = (
        (case.get("uncertain_parameters") or {}).get("geometry") or {}
    ).get("rock_interface") or []
    boundary_ranges = {}
    for key in uncertain_boundaries:
        lo = _scalar_field(geometry.get(key), "value_min")
        hi = _scalar_field(geometry.get(key), "value_max")
        if lo is not None and hi is not None:
            boundary_ranges[key] = (float(lo), float(hi))

    surrogate_qoi = {**QOI_DEFAULT, **((case.get("surrogate") or {}).get("qoi") or {})}

    source = (case.get("model") or {}).get("source") or {}
    repo = source.get("loc") if source.get("type") == "point" else None
    return Site(
        site_data.get("name", site_file.stem),
        units,
        host_unit,
        repo,
        case.get("analysis") or {},
        boundary_keys,
        boundary_ranges,
        surrogate_qoi,
    )
