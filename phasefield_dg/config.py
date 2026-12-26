"""YAML -> dataclass configuration.

The YAML may be flat (legacy ``config.yaml`` style) or nested by section
name; field names are unique across sections so flat keys route unambiguously.
"""
import logging
from dataclasses import dataclass, field, fields

import yaml

log = logging.getLogger(__name__)


@dataclass
class PhysicsConfig:
    model: str = "AGG"
    rho1: float = 1.0
    rho2: float = 1000.0
    eta1: float = 1e-5
    eta2: float = 1e-4
    sigma_hat: float = 0.072
    eps_ch: float = 0.0008
    M_mob: float = 2.5e-5
    lambda_ch: float = 1.0e-2
    g: float = 9.81
    initial_roughness: float = 20.0
    velocity: tuple[float, ...] = (2.0, 2.0)


@dataclass
class DiscretisationConfig:
    order: int = 2
    penalty_param: float = 10.0
    eps_p: float = 1e-8
    maxh: float = 0.05 / 25  # legacy CHNS: domain_L / 25
    domain_L: float = 0.05
    domain_width: float = 0.05
    domain_height: float = 0.1
    amr: bool = False
    amr_levels: int = 2       # finest cells are about maxh / 2**amr_levels
    amr_every: int = 5        # accepted steps between adaptations
    amr_theta: float = 1.4    # allowed change of c across a cell, relative to the phase range
    amr_buffer: float = 0.0   # extra width refined around the interfaces
    limiter: bool = False


@dataclass
class TimeSteppingConfig:
    tau: float = 1.0e-6
    tend: float = 3.0
    t_final: float = 1.0
    save_every: int = 1
    newton_tol: float = 1e-7
    newton_maxits: int = 100
    solver: str = "Newton"
    dt_init: float = 1e-4
    dt_min: float = 1e-6
    dt_max: float = 5e-3
    local_tol: float = 1e-4
    local_tol_u: float = 1e-4
    local_tol_p: float = 1e-4
    local_tol_mu: float = 1e-4
    restart: bool = False
    adaptive: bool | None = None  # None selects fixed CH or adaptive H/AGG


@dataclass
class InitialConditionConfig:
    type: str = "bubble"
    spinodal_mean: float = 0.1
    spinodal_noise: float = 0.05
    spinodal_seed: int = 42
    a1: float = 0.10
    n1: int = 2
    a2: float = 0.06
    n2: int = 4
    bubble_x: float = 0.025
    bubble_y: float = 0.011
    bubble_r: float = 0.005


@dataclass
class OutputConfig:
    vtkoutput: bool = True
    out_dir: str = "solution"
    vtk_every: int = 0


@dataclass
class RuntimeConfig:
    num_threads: int = 16


@dataclass
class Config:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    discretisation: DiscretisationConfig = field(default_factory=DiscretisationConfig)
    time_stepping: TimeSteppingConfig = field(default_factory=TimeSteppingConfig)
    initial_condition: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


_SECTIONS = {f.name: f.type for f in fields(Config)}
# field name -> (section, type)
_FIELDS = {f.name: (sec, f.type) for sec, cls in _SECTIONS.items() for f in fields(cls)}
_ALIASES = {"lamdba": "lambda_ch", "M": "M_mob"}


def _canonical(key):
    if not isinstance(key, str):
        raise ValueError(f"invalid config key {key!r}")
    if key in _ALIASES:
        new = _ALIASES[key]
    elif key.startswith("IC_"):  # CHNS: IC_TYPE, IC_SPINODAL_MEAN, IC_n1, ...
        new = key[3:].lower()
    else:
        return key
    log.debug("config: legacy key %r mapped to %r", key, new)
    return new


def _coerce(key, value, typ):
    if typ == (bool | None):
        if value is None:
            return None
        typ = bool
    if typ == tuple[float, ...]:
        if isinstance(value, list) and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
            return tuple(float(x) for x in value)
        raise ValueError(f"config key {key!r}: expected a list of numbers, got {value!r}")
    if typ is float and isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            return float(value)  # YAML reads 1e-5 (no dot) as str, and 3 as int
        except ValueError:
            pass
    elif isinstance(value, typ) and not (typ is int and isinstance(value, bool)):
        return value
    raise ValueError(f"config key {key!r}: expected {typ.__name__}, got {value!r}")


def _flatten(data):
    for key, value in data.items():
        if key in _SECTIONS and isinstance(value, dict):
            yield from value.items()
        else:
            yield key, value


def load_yaml(path, overrides=()) -> Config:
    """Load YAML, then apply flat or section.key YAML assignments in order."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    sections = {name: {} for name in _SECTIONS}
    for raw_key, value in _flatten(data):
        key = _canonical(raw_key)
        if key not in _FIELDS:
            raise ValueError(f"unknown config key {raw_key!r}")
        sec, typ = _FIELDS[key]
        if key in sections[sec]:
            raise ValueError(f"config key {key!r} given more than once")
        sections[sec][key] = _coerce(raw_key, value, typ)
    for assignment in overrides:
        raw, sep, value = assignment.partition("=")
        if not sep:
            raise ValueError(f"expected key=value, got {assignment!r}")
        section, _, name = raw.rpartition(".")
        key = _canonical(name)
        if key not in _FIELDS or (section and section != _FIELDS[key][0]):
            raise ValueError(f"unknown config key {raw!r}")
        sec, typ = _FIELDS[key]
        sections[sec][key] = _coerce(raw, yaml.safe_load(value), typ)
    ts = sections["time_stepping"]
    if "tend" in ts and "t_final" not in ts:
        ts["t_final"] = ts["tend"]
        log.info("Using legacy tend for t_final")
    elif "t_final" in ts:
        log.info("Using t_final")
    if sections["physics"].get("model", "AGG") not in ("CH", "H", "AGG"):
        raise ValueError(f"physics.model must be 'CH', 'H' or 'AGG', got {sections['physics']['model']!r}")
    return Config(**{name: cls(**sections[name]) for name, cls in _SECTIONS.items()})
