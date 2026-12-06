"""Module 13a: Training-Only Feature-Scaled Gaussian Noise Augmentation.

Generates reproducible noisy training copies strictly from training data
(using feature standard deviations computed exclusively on X_train), leaving
labels unchanged, never mutating original data, and never augmenting
validation or final test splits during training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NoiseAugmentationConfig:
    """Configuration for a reproducible noise-augmentation training strategy."""

    strategy_name: str
    sigmas: tuple[float, ...]
    copies_per_sigma: int = 1
    augmentation_strength: float = 1.0
    include_clean_original: bool = True
    preserve_temporal_order: bool = False
    random_seed: int = 42


def get_default_augmentation_configs(
    dataset_id: str,
    seed: int = 42,
) -> list[NoiseAugmentationConfig]:
    """Return candidate augmentation strategies for validation selection."""
    preserve_order = dataset_id == "tep_benchmark"
    return [
        NoiseAugmentationConfig(
            strategy_name="clean_only",
            sigmas=(),
            copies_per_sigma=0,
            augmentation_strength=0.0,
            include_clean_original=True,
            preserve_temporal_order=preserve_order,
            random_seed=seed,
        ),
        NoiseAugmentationConfig(
            strategy_name="clean_plus_moderate",
            sigmas=(0.15, 0.25),
            copies_per_sigma=1,
            augmentation_strength=1.0,
            include_clean_original=True,
            preserve_temporal_order=preserve_order,
            random_seed=seed,
        ),
        NoiseAugmentationConfig(
            strategy_name="clean_plus_multi_sigma",
            sigmas=(0.10, 0.25, 0.50),
            copies_per_sigma=1,
            augmentation_strength=1.0,
            include_clean_original=True,
            preserve_temporal_order=preserve_order,
            random_seed=seed,
        ),
        NoiseAugmentationConfig(
            strategy_name="heavy_multi_sigma",
            sigmas=(0.15, 0.35, 0.65, 1.0),
            copies_per_sigma=1,
            augmentation_strength=1.0,
            include_clean_original=True,
            preserve_temporal_order=preserve_order,
            random_seed=seed,
        ),
    ]


def compute_training_feature_stds(
    X_train: pd.DataFrame,
    numeric_columns: list[str],
) -> np.ndarray:
    """Compute per-feature standard deviation strictly from X_train."""
    if X_train.empty:
        raise ValueError("Cannot compute feature stds on an empty training DataFrame.")
    stds = X_train[numeric_columns].std(ddof=1).to_numpy(dtype=np.float64)
    return np.where(np.isfinite(stds) & (stds > 0.0), stds, 1e-6)


def augment_training_data(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    config: NoiseAugmentationConfig,
    numeric_columns: list[str],
    group_labels: np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return augmented (X, y, feature_stds) without modifying X_train or y_train.

    For ordered datasets (e.g. TEP trajectories identified by group_labels),
    each noisy copy preserves within-trajectory row ordering rather than
    shuffling rows across trajectories.
    """
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train length mismatch.")

    feature_stds = compute_training_feature_stds(X_train, numeric_columns)
    rng = np.random.default_rng(config.random_seed)

    x_parts: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []

    if config.include_clean_original:
        x_parts.append(X_train.copy(deep=True))
        y_parts.append(y_train.copy())

    for sigma in config.sigmas:
        effective_sigma = float(sigma) * float(config.augmentation_strength)
        if effective_sigma <= 0.0:
            continue
        for _ in range(max(1, config.copies_per_sigma)):
            noisy_df = X_train.copy(deep=True)
            if config.preserve_temporal_order and group_labels is not None:
                # Generate Gaussian perturbations along each contiguous trajectory in order
                base_vals = noisy_df[numeric_columns].to_numpy(dtype=np.float64)
                out_vals = base_vals.copy()
                for grp in pd.unique(group_labels):
                    mask = group_labels == grp
                    idx = np.flatnonzero(mask)
                    noise = rng.normal(
                        loc=0.0,
                        scale=effective_sigma * feature_stds,
                        size=(len(idx), len(numeric_columns)),
                    )
                    out_vals[idx] = base_vals[idx] + noise
                noisy_df[numeric_columns] = out_vals
            else:
                noise = rng.normal(
                    loc=0.0,
                    scale=effective_sigma * feature_stds,
                    size=(len(noisy_df), len(numeric_columns)),
                )
                noisy_df[numeric_columns] = (
                    noisy_df[numeric_columns].to_numpy(dtype=np.float64) + noise
                )
            x_parts.append(noisy_df)
            y_parts.append(y_train.copy())

    if not x_parts:
        raise ValueError("Augmentation config produced zero training rows.")

    X_aug = pd.concat(x_parts, axis=0, ignore_index=True)
    y_aug = np.concatenate(y_parts, axis=0)
    return X_aug, y_aug, feature_stds
