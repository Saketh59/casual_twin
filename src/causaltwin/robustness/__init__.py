"""Module 13: Noise Resilience and Model Robustness Enhancement."""

from .engine import (
    NoiseRobustnessResult,
    RobustnessComparisonRow,
    RobustnessExperimentReport,
    build_train_validation_split,
    run_robustness_experiment,
)
from .noise_augmentation import (
    NoiseAugmentationConfig,
    augment_training_data,
    compute_training_feature_stds,
    get_default_augmentation_configs,
)
from .stress_scenarios import (
    SensorFaultStressResult,
    evaluate_preprocessing_variants,
    evaluate_sensor_fault_scenarios,
)

__all__ = [
    "NoiseAugmentationConfig",
    "NoiseRobustnessResult",
    "RobustnessComparisonRow",
    "RobustnessExperimentReport",
    "SensorFaultStressResult",
    "augment_training_data",
    "build_train_validation_split",
    "compute_training_feature_stds",
    "evaluate_preprocessing_variants",
    "evaluate_sensor_fault_scenarios",
    "get_default_augmentation_configs",
    "run_robustness_experiment",
]
