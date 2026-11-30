import os
import json
import yaml
import torch
import random
import hashlib
import logging
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset
from typing import Optional, Dict, List
from dataclasses import dataclass, fields
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from audiomentations import Compose, AddGaussianNoise, TimeStretch, PitchShift, Shift, Gain, PolarityInversion

logger = logging.getLogger(__name__)

VALID_DATASETS = {"emovo", "emozionalmente", "both"}
VALID_AUG_MODES = {"pre_generated", "on_the_fly"}
VALID_AUG_TYPES = {"All", "Gaussian", "Pitch", "Gain", "Time Shift", "Time Stretch", "Polarity Inversion"}
VALID_METRICS = {"accuracy", "f1_macro", "f1_weighted"}

# wav2vec2's conv feature encoder needs at least ~400 samples (25 ms @ 16 kHz)
MIN_SAMPLES = 400


def set_seed(seed: int = 42):
    """Set seed for reproducibility (python, numpy, torch CPU + all GPUs, cuDNN)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainingConfig:
    """Configuration for Wav2Vec2 fine-tuning training loaded from YAML."""

    # Data configuration
    dataset_choice: str
    use_augmentation: bool
    augmentation_type: str
    augmentation_mode: str
    force_recreate_augmented: bool

    # Model configuration
    model_name: str

    # Audio processing (max_length is in SAMPLES, not seconds)
    sampling_rate: int
    max_length: int

    # Training parameters
    batch_size: int
    learning_rate: float
    num_epochs: int
    warmup_ratio: float
    weight_decay: float
    gradient_accumulation_steps: int
    lr_scheduler_type: str

    # Early stopping
    use_early_stopping: bool
    early_stopping_patience: int
    metric_for_best_model: str

    # Data splitting
    test_size: float
    val_size: float

    # Reproducibility
    seed: int

    # Emotion mapping
    emotion_mapping: Dict[str, str]

    def validate(self) -> None:
        errors: List[str] = []

        if self.dataset_choice not in VALID_DATASETS:
            errors.append(f"dataset_choice must be one of {sorted(VALID_DATASETS)} (got '{self.dataset_choice}')")
        if self.use_augmentation:
            if self.augmentation_mode not in VALID_AUG_MODES:
                errors.append(f"augmentation_mode must be one of {sorted(VALID_AUG_MODES)} (got '{self.augmentation_mode}')")
            if self.augmentation_type not in VALID_AUG_TYPES:
                errors.append(f"augmentation_type must be one of {sorted(VALID_AUG_TYPES)} (got '{self.augmentation_type}')")
        if self.metric_for_best_model not in VALID_METRICS:
            errors.append(f"metric_for_best_model must be one of {sorted(VALID_METRICS)} (got '{self.metric_for_best_model}')")

        for name in ("sampling_rate", "max_length", "batch_size", "num_epochs",
                     "gradient_accumulation_steps", "early_stopping_patience"):
            if getattr(self, name) <= 0:
                errors.append(f"{name} must be positive (got {getattr(self, name)})")
        if self.learning_rate <= 0:
            errors.append(f"learning_rate must be positive (got {self.learning_rate})")
        if self.weight_decay < 0:
            errors.append(f"weight_decay must be non-negative (got {self.weight_decay})")
        if not (0 <= self.warmup_ratio < 1):
            errors.append(f"warmup_ratio must be in [0, 1) (got {self.warmup_ratio})")
        for name in ("test_size", "val_size"):
            if not (0 < getattr(self, name) < 1):
                errors.append(f"{name} must be in (0, 1) (got {getattr(self, name)})")

        if errors:
            raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))

    @classmethod
    def load_from_yaml(cls, yaml_path: str, experiment_name: Optional[str] = None) -> 'TrainingConfig':
        """Load configuration from YAML file with optional experiment preset.

        Args:
            yaml_path: Path to YAML config file
            experiment_name: Optional experiment preset name (e.g., 'both_full_aug')

        Returns:
            Validated TrainingConfig instance
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"YAML config file not found: {yaml_path}")

        try:
            with open(yaml_path, 'r', encoding='utf-8') as file:
                yaml_config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML syntax in {yaml_path}: {e}") from e

        if not isinstance(yaml_config, dict):
            raise ValueError(f"YAML config {yaml_path} is empty or not a mapping")

        flat = {}
        for name in ('data', 'model', 'audio', 'training', 'early_stopping', 'data_split', 'reproducibility'):
            flat.update(yaml_config.get(name) or {})
        flat['emotion_mapping'] = yaml_config.get('emotion_mapping') or {}

        valid_fields = {f.name for f in fields(cls)}

        if experiment_name:
            experiments = yaml_config.get('experiments') or {}
            if experiment_name not in experiments:
                raise ValueError(
                    f"Experiment '{experiment_name}' not found. Available: {', '.join(experiments) or 'none'}")
            preset = experiments[experiment_name] or {}
            unknown = set(preset) - valid_fields
            if unknown:
                raise ValueError(f"Unknown keys in experiment '{experiment_name}': {sorted(unknown)}")
            logger.info("Applying experiment preset: %s", experiment_name)
            flat.update(preset)

        missing = valid_fields - set(flat)
        if missing:
            raise ValueError(f"Missing required keys in YAML config: {sorted(missing)}")

        flat['learning_rate'] = float(flat['learning_rate'])  # "1e-5" (no sign) parses as a string in YAML
        config = cls(**{k: flat[k] for k in valid_fields})
        config.validate()

        source = str(yaml_path) + (f" (experiment: {experiment_name})" if experiment_name else "")
        logger.info("Configuration loaded from: %s", source)
        return config


class AugmentationManager:
    """Manages augmentation pipelines."""

    def __init__(self, config: TrainingConfig):
        self.config = config

    def get_augmentation_pipeline(self):
        """Create augmentation pipeline based on configuration."""
        if not self.config.use_augmentation:
            return None

        aug_type = self.config.augmentation_type

        if aug_type == 'Gaussian':
            return Compose([AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.7)])
        elif aug_type == 'Gain':
            return Compose([Gain(min_gain_db=-6, max_gain_db=6, p=0.7)])
        elif aug_type == 'Pitch':
            return Compose([PitchShift(min_semitones=-4, max_semitones=4, p=0.8)])
        elif aug_type == 'Time Shift':
            return Compose([Shift(min_shift=-0.1, max_shift=0.1, p=0.6)])
        elif aug_type == 'Time Stretch':
            return Compose([TimeStretch(min_rate=0.85, max_rate=1.15, p=0.8)])
        elif aug_type == 'Polarity Inversion':
            return Compose([PolarityInversion(p=0.3)])
        elif aug_type == 'All':
            return Compose([
                AddGaussianNoise(min_amplitude=0.001, max_amplitude=0.015, p=0.6),
                TimeStretch(min_rate=0.8, max_rate=1.2, p=0.6),
                PitchShift(min_semitones=-5, max_semitones=5, p=0.6),
                Shift(min_shift=-0.15, max_shift=0.15, p=0.4),
                Gain(min_gain_db=-9, max_gain_db=9, p=0.5),
                PolarityInversion(p=0.2),
            ])
        raise ValueError(f"Invalid augmentation type: {aug_type}")


class AugmentedDatasetCreator:
    """Creates / loads physically augmented copies of the training set."""

    def __init__(self, config: TrainingConfig, experiment_name: str, output_dir: str):
        self.config = config
        self.experiment_name = experiment_name
        self.aug_dir = Path(output_dir) / f"augmented_{experiment_name}"
        self.csv_path = self.aug_dir / f"train_augmented_{experiment_name}.csv"
        self.metadata_path = self.aug_dir / f"augmentation_metadata_{experiment_name}.json"

    def _fingerprint(self, train_df: pd.DataFrame) -> str:
        """Hash of everything that determines the cached content.

        Lets us detect a stale cache (different split, seed, aug type or sampling rate)
        instead of silently training on augmented files from another run.
        """
        h = hashlib.sha1()
        for p in sorted(train_df['path'].astype(str)):
            h.update(p.encode('utf-8'))
        h.update(f"|{self.config.augmentation_type}|{self.config.seed}|{self.config.sampling_rate}".encode())
        return h.hexdigest()

    def create_augmented_dataset(self, train_df: pd.DataFrame, augmentation_pipeline) -> pd.DataFrame:
        """Create physically augmented files and return the new dataframe."""
        if not self.config.use_augmentation or augmentation_pipeline is None:
            logger.info("No augmentation requested, using original dataset")
            return train_df.copy()

        logger.info("Creating augmented dataset in: %s", self.aug_dir)
        self.aug_dir.mkdir(parents=True, exist_ok=True)

        augmented_entries = [
            {
                'path': row['path'],
                'emotion': row['emotion'],
                'emotion_id': row['emotion_id'],
                'source': row.get('source'),
                'augmentation_type': 'original',
                'original_path': row['path'],
            }
            for row in train_df.to_dict('records')
        ]
        failed_augmentations = []
        type_slug = self.config.augmentation_type.lower().replace(' ', '_')

        for row in tqdm(train_df.to_dict('records'), desc="Creating augmented files"):
            original_path = row['path']
            try:
                speech, sr = librosa.load(original_path, sr=self.config.sampling_rate, mono=True)
                augmented = np.asarray(augmentation_pipeline(samples=speech, sample_rate=sr), dtype=np.float32)

                # The hash prevents collisions: EMOVO and emozionalmente may share file basenames
                path_hash = hashlib.md5(str(original_path).encode('utf-8')).hexdigest()[:8]
                stem = Path(original_path).stem
                aug_path = self.aug_dir / f"{stem}_{path_hash}_aug_{type_slug}.wav"
                sf.write(str(aug_path), augmented, self.config.sampling_rate)

                augmented_entries.append({
                    'path': str(aug_path),
                    'emotion': row['emotion'],
                    'emotion_id': row['emotion_id'],
                    'source': row.get('source'),
                    'augmentation_type': self.config.augmentation_type,
                    'original_path': original_path,
                })
            except Exception as e:
                logger.warning("Augmentation error for %s: %s", original_path, e)
                failed_augmentations.append({'original_path': original_path, 'error': str(e)})

        augmented_df = pd.DataFrame(augmented_entries)
        augmented_df.to_csv(self.csv_path, index=False, encoding='utf-8')

        if failed_augmentations:
            error_log_path = self.aug_dir / f"augmentation_errors_{self.experiment_name}.json"
            with open(error_log_path, 'w', encoding='utf-8') as f:
                json.dump(failed_augmentations, f, indent=2)
            logger.warning("%d files not processed. Log: %s", len(failed_augmentations), error_log_path)

        n_augmented = len(augmented_df) - len(train_df)
        metadata = {
            'experiment_name': self.experiment_name,
            'augmentation_type': self.config.augmentation_type,
            'original_train_size': len(train_df),
            'augmented_train_size': len(augmented_df),
            'augmented_files_created': n_augmented,
            'failed_augmentations': len(failed_augmentations),
            'timestamp': pd.Timestamp.now().isoformat(),
            'seed': self.config.seed,
            'sampling_rate': self.config.sampling_rate,
            'fingerprint': self._fingerprint(train_df),
        }
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)

        logger.info("Augmented dataset created: %d original + %d augmented = %d total",
                    len(train_df), n_augmented, len(augmented_df))
        logger.info("CSV: %s | Metadata: %s", self.csv_path, self.metadata_path)
        return augmented_df

    def load_existing_augmented_dataset(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Load a previously created augmented dataset, if it is still valid for this train split.

        Raises FileNotFoundError when the cache is missing, stale or incomplete, so the
        caller can fall back to recreating it.
        """
        if not self.csv_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(f"Augmented dataset not found in: {self.aug_dir}")

        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        if metadata.get('fingerprint') != self._fingerprint(train_df):
            raise FileNotFoundError(
                "Cached augmented dataset is stale (split, seed, augmentation type or sampling rate changed)")

        logger.info("Loading existing augmented dataset: %s", self.csv_path)
        df = pd.read_csv(self.csv_path, encoding='utf-8')

        missing = ~df['path'].apply(os.path.exists)
        if missing.any():
            raise FileNotFoundError(f"{int(missing.sum())} augmented files missing")
        return df


class SpeechEmotionDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, processor, config: TrainingConfig,
                 is_train: bool = False, augmentation_pipeline=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.feature_extractor = getattr(processor, "feature_extractor", processor)
        self.config = config
        self.is_train = is_train
        self.augmentation_pipeline = augmentation_pipeline

        logger.info("Dataset created: %d samples%s", len(self.dataframe),
                    " (on-the-fly augmentation active)" if is_train and augmentation_pipeline else "")

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        audio_file, label = row['path'], int(row['emotion_id'])

        # Fail loudly: silently substituting a zero tensor labelled as class 0 would
        # poison the data and skew metrics without any visible sign.
        try:
            speech, sr = librosa.load(audio_file, sr=self.config.sampling_rate, mono=True)
        except Exception as e:
            raise RuntimeError(f"Could not load audio file '{audio_file}': {e}") from e

        if self.is_train and self.augmentation_pipeline is not None:
            try:
                speech = self.augmentation_pipeline(samples=speech, sample_rate=sr)
            except Exception as e:
                logger.warning("Augmentation error on %s (using original audio): %s", audio_file, e)

        speech = np.asarray(speech, dtype=np.float32)[: self.config.max_length]
        if len(speech) < MIN_SAMPLES:
            speech = np.pad(speech, (0, MIN_SAMPLES - len(speech)))

        # Normalisation only; padding is done per batch by the collator
        inputs = self.feature_extractor(speech, sampling_rate=self.config.sampling_rate,
                                        return_attention_mask=False)
        return {
            "input_values": np.asarray(inputs["input_values"][0], dtype=np.float32),
            "labels": label,
        }


class AudioDataCollator:
    """Pads input_values to the longest in the batch and builds the attention mask
    only if the model's feature extractor expects one (e.g. not for group-norm base models)."""

    def __init__(self, processor):
        self.feature_extractor = getattr(processor, "feature_extractor", processor)

    def __call__(self, features):
        batch = self.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features],
            padding="longest",
            return_tensors="pt",
        )
        batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        return batch


def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)

    metrics = {'accuracy': accuracy_score(labels, preds)}
    for avg in ['macro', 'weighted']:
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average=avg, zero_division=0
        )
        metrics[f'precision_{avg}'] = precision
        metrics[f'recall_{avg}'] = recall
        metrics[f'f1_{avg}'] = f1
    return metrics