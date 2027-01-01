"""Typed configuration models for the simulation JSON file."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class GridConfig:
    shape: Tuple[int, int]
    type: str
    directory: str = ""


@dataclass
class MetricConfig:
    type: str = "calculate"
    directory: str = ""


@dataclass
class TimeConfig:
    dt: Optional[float]
    steps: Optional[int]
    duration: Optional[float]
    start: float = 0.0
    check_stability: bool = True


@dataclass
class BoundarySideConfig:
    type: str = "none"
    number_of_layers: int = 0
    alpha_max: float = 0.0
    beta_max: float = 0.0
    ref_vel: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pml": int(self.type == "cfspml"),
            "ablexp": int(self.type == "ablexp"),
            "free_surf": int(self.type == "free"),
            "num_layers": self.number_of_layers,
            "alpha_max": self.alpha_max,
            "beta_max": self.beta_max,
            "ref_vel": self.ref_vel,
        }


@dataclass
class BoundaryConfig:
    x_left: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    x_right: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    z_bottom: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    z_top: BoundarySideConfig = field(default_factory=BoundarySideConfig)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            side: getattr(self, side).to_dict()
            for side in ("x_left", "x_right", "z_bottom", "z_top")
        }


@dataclass
class ViscoelasticConfig:
    type: str
    kind: int
    Qs_freq: float = 0.0
    number_of_maxwell: int = 0
    reference_frequency: float = 0.0
    min_frequency: float = 0.0
    max_frequency: float = 0.0


@dataclass
class BinFileConfig:
    size: Tuple[int, int]
    spacing: Tuple[float, float]
    origin: Tuple[float, float]
    dim1: str
    dim2: str
    rho: str
    vp: str
    vs: str
    qp: str = ""
    qs: str = ""


@dataclass
class MediumConfig:
    type: str
    kind: int
    input: str
    directory: str = ""
    grid_file: str = ""
    layer_file: str = ""
    binfile: Optional[BinFileConfig] = None
    qp_file: str = ""
    qs_file: str = ""
    equivalent_method: str = "loc"
    homogeneous: Dict[str, float] = field(default_factory=dict)
    viscoelastic: Optional[ViscoelasticConfig] = None


@dataclass
class ReceiverLineConfig:
    name: str
    start: Tuple[int, int]
    increment: Tuple[int, int]
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start_i": self.start[0],
            "start_k": self.start[1],
            "inc_i": self.increment[0],
            "inc_k": self.increment[1],
            "count": self.count,
        }


@dataclass
class SnapshotConfig:
    name: str
    start: Tuple[int, int]
    count: Tuple[int, int]
    increment: Tuple[int, int]
    time_start: int = 0
    time_increment: int = 1
    save_velocity: bool = False
    save_stress: bool = False
    save_strain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start_i": self.start[0],
            "start_k": self.start[1],
            "count_i": self.count[0],
            "count_k": self.count[1],
            "inc_i": self.increment[0],
            "inc_k": self.increment[1],
            "time_start": self.time_start,
            "time_incre": self.time_increment,
            "save_velocity": int(self.save_velocity),
            "save_stress": int(self.save_stress),
            "save_strain": int(self.save_strain),
        }


@dataclass
class OutputConfig:
    directory: str
    grid_directory: str
    medium_directory: str
    export_grid: bool = True
    export_metric: bool = True
    export_medium: bool = True
    chunk_steps: int = 10


@dataclass
class SourceConfig:
    evtnm: str
    in_num_source: int
    stf_given: int
    stf_length: float
    stf_dt: float
    stf_nt: int
    cmp_type: int
    is_coord: int
    sources: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evtnm": self.evtnm,
            "in_num_source": self.in_num_source,
            "stf_given": self.stf_given,
            "stf_length": self.stf_length,
            "stf_dt": self.stf_dt,
            "stf_nt": self.stf_nt,
            "cmp_type": self.cmp_type,
            "is_coord": self.is_coord,
            "sources": self.sources,
        }


@dataclass
class ParallelConfig:
    process_grid: Tuple[int, int]


@dataclass
class SimulationConfig:
    grid: GridConfig
    metric: MetricConfig
    time: TimeConfig
    boundaries: BoundaryConfig
    medium: MediumConfig
    source_file: str
    station_file: str
    receiver_lines: List[ReceiverLineConfig]
    snapshots: List[SnapshotConfig]
    output: OutputConfig
    parallel: Optional[ParallelConfig] = None

    def summary(self) -> str:
        dt = f"{self.time.dt:g}" if self.time.dt is not None else "auto"
        steps = str(self.time.steps) if self.time.steps is not None else "auto"
        return (
            f"medium={self.medium.type} "
            f"grid={self.grid.shape[0]}x{self.grid.shape[1]} "
            f"dt={dt} steps={steps}"
        )
