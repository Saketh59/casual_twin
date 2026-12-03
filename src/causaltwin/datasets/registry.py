"""Module 1: Dataset Research, Verification, and Compatibility Matrix.

Loads and validates the structured dataset verification registry so every
downstream CausalTwin module can inspect data origin (real physical telemetry
vs. synthetic/simulation benchmark), provenance, known limitations, and
whether a specific analytical feature is scientifically supported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "configs" / "dataset_registry.json"


class DatasetValidationError(ValueError):
    """Raised when the dataset registry fails scientific completeness checks."""


@dataclass(frozen=True)
class FeatureCompatibility:
    """Compatibility assessment for one dataset and one CausalTwin feature."""

    dataset_id: str
    feature: str
    status: str
    reason: str

    @property
    def is_available(self) -> bool:
        """Return True only when the feature is Supported or Partially supported."""
        return self.status in {"Supported", "Partially supported"}


class DatasetRegistry:
    """Validated registry of documented datasets and feature compatibility."""

    def __init__(self, registry_path: Path | str | None = None) -> None:
        self.registry_path = Path(registry_path) if registry_path else DEFAULT_REGISTRY_PATH
        self._data = self._load_and_validate(self.registry_path)

    @staticmethod
    def _load_and_validate(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise DatasetValidationError(f"Dataset registry file not found: {path}")

        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        allowed_origins = set(data.get("allowed_origin_types", []))
        allowed_statuses = set(data.get("allowed_compatibility_statuses", []))
        required_fields = list(data.get("required_verification_fields", []))
        required_features = list(data.get("required_features", []))
        datasets = data.get("datasets", {})

        if not allowed_origins or not allowed_statuses or not required_fields or not required_features:
            raise DatasetValidationError("Registry schema metadata is incomplete.")
        if not datasets:
            raise DatasetValidationError("No datasets defined in registry.")

        for dataset_id, entry in datasets.items():
            DatasetRegistry._validate_dataset_entry(
                dataset_id=dataset_id,
                entry=entry,
                allowed_origins=allowed_origins,
                required_fields=required_fields,
                required_features=required_features,
                allowed_statuses=allowed_statuses,
            )

        return data

    @staticmethod
    def _validate_dataset_entry(
        dataset_id: str,
        entry: dict[str, Any],
        allowed_origins: set[str],
        required_fields: list[str],
        required_features: list[str],
        allowed_statuses: set[str],
    ) -> None:
        origin_type = entry.get("data_origin_type")
        if origin_type not in allowed_origins:
            raise DatasetValidationError(
                f"Dataset '{dataset_id}' has invalid or missing data_origin_type '{origin_type}'."
            )

        verification = entry.get("verification", {})
        missing_fields = [
            field for field in required_fields if not verification.get(field)
        ]
        if missing_fields:
            raise DatasetValidationError(
                f"Dataset '{dataset_id}' is missing required verification fields: {missing_fields}"
            )

        matrix = entry.get("compatibility_matrix", {})
        for feature in required_features:
            if feature not in matrix:
                raise DatasetValidationError(
                    f"Dataset '{dataset_id}' is missing compatibility entry for '{feature}'."
                )
            cell = matrix[feature]
            status = cell.get("status")
            reason = cell.get("reason", "").strip()
            if status not in allowed_statuses:
                raise DatasetValidationError(
                    f"Invalid status '{status}' for {dataset_id}.{feature}."
                )
            if not reason:
                raise DatasetValidationError(
                    f"Missing explanation reason for {dataset_id}.{feature}."
                )

    def list_dataset_ids(self) -> list[str]:
        """Return all registered dataset identifiers."""
        return list(self._data["datasets"].keys())

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Return full verified metadata for a registered dataset."""
        datasets = self._data["datasets"]
        if dataset_id not in datasets:
            raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {list(datasets)}")
        return datasets[dataset_id]

    def get_origin_type(self, dataset_id: str) -> str:
        """Return data_origin_type (real_physical_sensor_telemetry / benchmark)."""
        return str(self.get_dataset(dataset_id)["data_origin_type"])

    def is_real_physical_data(self, dataset_id: str) -> bool:
        """Return True only for genuine physical hardware sensor telemetry."""
        return self.get_origin_type(dataset_id) == "real_physical_sensor_telemetry"

    def get_compatibility(self, dataset_id: str, feature: str) -> FeatureCompatibility:
        """Return compatibility status and justification for a dataset-feature pair."""
        dataset = self.get_dataset(dataset_id)
        matrix = dataset["compatibility_matrix"]
        if feature not in matrix:
            raise KeyError(f"Unknown feature '{feature}'.")
        cell = matrix[feature]
        return FeatureCompatibility(
            dataset_id=dataset_id,
            feature=feature,
            status=cell["status"],
            reason=cell["reason"],
        )

    def format_compatibility_table(self) -> str:
        """Render a clean text table summarizing dataset-to-feature compatibility."""
        dataset_ids = self.list_dataset_ids()
        features = self._data["required_features"]
        header = f"{'Feature':<38} | " + " | ".join(f"{did:<35}" for did in dataset_ids)
        sep = "-" * len(header)
        lines = [header, sep]
        for feature in features:
            row_cells = [
                f"{self.get_compatibility(did, feature).status:<35}"
                for did in dataset_ids
            ]
            lines.append(f"{feature:<38} | " + " | ".join(row_cells))
        return "\n".join(lines)


if __name__ == "__main__":
    registry = DatasetRegistry()
    print(f"Verified {len(registry.list_dataset_ids())} datasets: {registry.list_dataset_ids()}")
    for did in registry.list_dataset_ids():
        print(f"  - {did}: origin={registry.get_origin_type(did)}")
    print()
    print(registry.format_compatibility_table())
