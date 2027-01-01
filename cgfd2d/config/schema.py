"""Configuration constants, enumerations, and recognized JSON keys."""

from __future__ import annotations

from ..constants import (
    MEDIUM_ACOUSTIC_ISO,
    MEDIUM_ELASTIC_ANISO,
    MEDIUM_ELASTIC_ISO,
    MEDIUM_ELASTIC_VTI,
    MEDIUM_VISCOELASTIC_ISO,
    VISCO_GMB,
    VISCO_GRAVES,
)

GRID_TYPES = ("import",)
METRIC_TYPES = ("calculate", "import")
BOUNDARY_SIDES = ("x_left", "x_right", "z_bottom", "z_top")
BOUNDARY_TYPES = ("none", "cfspml", "ablexp", "free")

MEDIUM_KINDS = {
    "acoustic_iso": MEDIUM_ACOUSTIC_ISO,
    "elastic_iso": MEDIUM_ELASTIC_ISO,
    "elastic_vti": MEDIUM_ELASTIC_VTI,
    "elastic_aniso": MEDIUM_ELASTIC_ANISO,
    "viscoelastic_iso": MEDIUM_VISCOELASTIC_ISO,
}
MEDIUM_INPUT_METHODS = ("homogeneous", "import", "grid", "layer", "binfile")
EQUIVALENT_METHODS = ("loc", "har", "ari")
VISCO_KINDS = {
    "graves": VISCO_GRAVES,
    "gmb": VISCO_GMB,
}

TOP_LEVEL_KEYS = (
    "grid",
    "metric",
    "time",
    "boundaries",
    "medium",
    "source",
    "stations",
    "receiver_lines",
    "snapshots",
    "output",
    "parallel",
)
GRID_KEYS = ("shape", "type", "directory")
METRIC_KEYS = ("type", "directory")
TIME_KEYS = ("dt", "steps", "duration", "start", "check_stability")
BOUNDARY_KEYS = ("x_left", "x_right", "z_bottom", "z_top")
BOUNDARY_SIDE_KEYS = (
    "type",
    "number_of_layers",
    "alpha_max",
    "beta_max",
    "ref_vel",
)
HOMOGENEOUS_FIELDS = {
    "acoustic_iso": ("rho", "vp"),
    "elastic_iso": ("rho", "vp", "vs"),
    "elastic_vti": ("rho", "vp0", "vs0", "epsilon", "delta"),
    "elastic_aniso": ("rho", "c11", "c13", "c15", "c33", "c35", "c55"),
    "viscoelastic_iso": ("rho", "vp", "vs", "Qp", "Qs"),
}
HOMOGENEOUS_PROPERTY_KEYS = (
    "rho", "vp", "vs", "vp0", "vs0", "epsilon", "delta",
    "c11", "c13", "c15", "c33", "c35", "c55",
)
MEDIUM_KEYS = (
    "type",
    "input",
    "directory",
    "grid_file",
    "layer_file",
    "binfile",
    "Qp",
    "Qs",
    "equivalent_method",
    "viscoelastic",
) + HOMOGENEOUS_PROPERTY_KEYS
BINFILE_KEYS = (
    "size",
    "spacing",
    "origin",
    "dim1",
    "dim2",
    "rho",
    "Vp",
    "Vs",
    "vp",
    "vs",
    "Qp",
    "Qs",
)
VISCOELASTIC_KEYS = (
    "type",
    "Qs_freq",
    "number_of_maxwell",
    "reference_frequency",
    "min_frequency",
    "max_frequency",
)
SOURCE_KEYS = ("file",)
STATIONS_KEYS = ("file",)
RECEIVER_LINE_KEYS = ("name", "start", "increment", "count")
SNAPSHOT_KEYS = (
    "name",
    "start",
    "count",
    "increment",
    "time_start",
    "time_increment",
    "save_velocity",
    "save_stress",
    "save_strain",
)
PARALLEL_KEYS = ("process_grid",)
OUTPUT_KEYS = (
    "directory",
    "grid_directory",
    "medium_directory",
    "export_grid",
    "export_metric",
    "export_medium",
    "chunk_steps",
)
