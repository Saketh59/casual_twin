"""Dataset research, validation, acquisition, and preprocessing modules for CausalTwin."""

from .acquisition import (
    AcquisitionError,
    acquire_ai4i_2020,
    acquire_hydraulic_447,
    acquire_tep_classic,
)
from .loaders import (
    assign_hydraulic_condition_blocks,
    load_ai4i_2020,
    load_hydraulic_447,
    load_hydraulic_cycle_1hz,
    load_tep_classic,
)
from .preprocessing import (
    DataIntegrityError,
    DataQualityReport,
    DatasetBundle,
    inspect_dataframe,
    load_processed_bundle,
    persist_processed_bundle,
)
from .registry import DatasetRegistry, DatasetValidationError

__all__ = [
    "AcquisitionError",
    "DataIntegrityError",
    "DataQualityReport",
    "DatasetBundle",
    "DatasetRegistry",
    "DatasetValidationError",
    "acquire_ai4i_2020",
    "acquire_hydraulic_447",
    "acquire_tep_classic",
    "assign_hydraulic_condition_blocks",
    "inspect_dataframe",
    "load_ai4i_2020",
    "load_hydraulic_447",
    "load_hydraulic_cycle_1hz",
    "load_processed_bundle",
    "load_tep_classic",
    "persist_processed_bundle",
]
