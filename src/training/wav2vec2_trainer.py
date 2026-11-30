import os
import re
import sys
import json
import torch
import shutil
import logging
import argparse
import warnings
import traceback
import numpy as np
from pathlib import Path
from dataclasses import asdict
from transformers import (
    Wav2Vec2Processor, Wav2Vec2ForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

from src.dataset.loader import DatasetLoader, DatasetConfig
from src.training.utils import (
    TrainingConfig, AugmentationManager, AugmentedDatasetCreator,
    SpeechEmotionDataset, AudioDataCollator, compute_metrics, set_seed
)

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["WANDB_MODE"] = "disabled"
logger = logging.getLogger("wav2vec2_trainer")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")


def _prepare_dataframe(df):
    """Drop rows with missing audio and make sure stratified splitting is possible."""
    missing = ~df['path'].apply(os.path.exists)
    if missing.any():
        logger.warning("%d/%d audio files do not exist and will be dropped (first: %s)",
                       int(missing.sum()), len(df), df.loc[missing, 'path'].iloc[0])
        df = df[~missing].reset_index(drop=True)
    if df.empty:
        raise ValueError("No usable audio files found in the dataset.")

    counts = df['emotion'].value_counts()
    too_small = counts[counts < 3]
    if not too_small.empty:
        raise ValueError(
            f"Classes with fewer than 3 samples cannot be split in train/val/test: {too_small.to_dict()}")
    return df


def _build_train_dataset(config, train_df, processor, augmentation_pipeline, experiment_name, output_path):
    """Return (train_dataset, final_train_df) according to the configured augmentation mode."""
    if config.use_augmentation and config.augmentation_mode == 'pre_generated':
        logger.info("PRE-GENERATED mode: creating/loading physical augmented files")
        creator = AugmentedDatasetCreator(config, experiment_name, str(output_path))

        if config.force_recreate_augmented:
            logger.info("Forcing recreation of augmented dataset...")
            final_train_df = creator.create_augmented_dataset(train_df, augmentation_pipeline)
        else:
            try:
                final_train_df = creator.load_existing_augmented_dataset(train_df)
                logger.info("Existing augmented dataset loaded")
            except FileNotFoundError as e:
                logger.info("%s -> creating it now", e)
                final_train_df = creator.create_augmented_dataset(train_df, augmentation_pipeline)

        # Files are already augmented on disk: no on-the-fly augmentation
        dataset = SpeechEmotionDataset(final_train_df, processor, config, is_train=False)

    elif config.use_augmentation and config.augmentation_mode == 'on_the_fly':
        logger.info("ON-THE-FLY mode: augmentation during training")
        final_train_df = train_df.copy()
        final_train_df['augmentation_type'] = 'on_the_fly'
        dataset = SpeechEmotionDataset(final_train_df, processor, config, is_train=True,
                                       augmentation_pipeline=augmentation_pipeline)
    else:
        logger.info("No augmentation applied")
        final_train_df = train_df.copy()
        final_train_df['augmentation_type'] = 'original'
        dataset = SpeechEmotionDataset(final_train_df, processor, config, is_train=False)

    return dataset, final_train_df


def train_wav2vec2_model(
    config: TrainingConfig,
    data_dir: str,
    output_dir: str,
    experiment_name: str = "wav2vec2_training"
):
    config.validate()
    set_seed(config.seed)
    logger.info("Seed set to: %s", config.seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_config = DatasetConfig(
        dataset_choice=config.dataset_choice,
        emotion_mapping=config.emotion_mapping,
        output_file=None
    )
    df = DatasetLoader(dataset_config, data_dir).create_unified_dataset()
    df = _prepare_dataframe(df)

    final_dataset_path = output_path / "final_dataset.csv"
    df.to_csv(final_dataset_path, index=False, encoding="utf-8")
    logger.info("Dataset saved: %s", final_dataset_path)

    unique_emotions = sorted(df['emotion'].unique())
    label_mapping = {emotion: idx for idx, emotion in enumerate(unique_emotions)}
    inverse_label_mapping = {idx: emotion for emotion, idx in label_mapping.items()}
    all_label_ids = sorted(inverse_label_mapping)
    label_names = [inverse_label_mapping[i] for i in all_label_ids]
    logger.info("Label mapping: %s", label_mapping)

    df['emotion_id'] = df['emotion'].map(label_mapping)

    train_val_df, test_df = train_test_split(
        df, test_size=config.test_size, random_state=config.seed, stratify=df['emotion_id']
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=config.val_size, random_state=config.seed, stratify=train_val_df['emotion_id']
    )

    train_df.to_csv(output_path / "train_dataset.csv", index=False)
    val_df.to_csv(output_path / "val_dataset.csv", index=False)
    test_df.to_csv(output_path / "test_dataset.csv", index=False)
    logger.info("Split sizes -> train: %d | val: %d | test: %d", len(train_df), len(val_df), len(test_df))

    # ---- Augmentation ----
    augmentation_pipeline = AugmentationManager(config).get_augmentation_pipeline()
    if augmentation_pipeline:
        logger.info("Augmentation configured: type=%s, mode=%s", config.augmentation_type, config.augmentation_mode)
    else:
        logger.info("Augmentation disabled")

    # ---- Model ----
    logger.info("Loading model: %s", config.model_name)
    processor = Wav2Vec2Processor.from_pretrained(config.model_name)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label_mapping),
        # Stored in the saved config so inference code can recover class names
        label2id=label_mapping,
        id2label=inverse_label_mapping,
    )
    model.freeze_feature_encoder()
    logger.info("Model loaded with %d classes", len(label_mapping))

    train_dataset, final_train_df = _build_train_dataset(
        config, train_df, processor, augmentation_pipeline, experiment_name, output_path)
    val_dataset = SpeechEmotionDataset(val_df, processor, config, is_train=False)
    test_dataset = SpeechEmotionDataset(test_df, processor, config, is_train=False)

    logger.info("Final train size: %d", len(final_train_df))
    if config.use_augmentation and config.augmentation_mode == 'pre_generated':
        n_orig = int((final_train_df['augmentation_type'] == 'original').sum())
        logger.info("   Original: %d | Augmented: %d", n_orig, len(final_train_df) - n_orig)

    training_output_dir = output_path / experiment_name
    training_args = TrainingArguments(
        output_dir=str(training_output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=True, # accuracy / F1
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        weight_decay=config.weight_decay,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_epochs,
        save_total_limit=2,
        report_to="none",
        logging_steps=50,
        seed=config.seed,
        fp16=torch.cuda.is_available(),
    )

    callbacks = []
    if config.use_early_stopping:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=config.early_stopping_patience))

    logger.info("TRAINING CONFIGURATION: experiment=%s | out=%s | bs=%s | lr=%s | epochs=%s | warmup=%s | "
                "wd=%s | metric=%s | early_stopping=%s | fp16=%s",
                experiment_name, training_output_dir, config.batch_size, config.learning_rate,
                config.num_epochs, config.warmup_ratio, config.weight_decay, config.metric_for_best_model,
                config.use_early_stopping, training_args.fp16)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=AudioDataCollator(processor),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    logger.info("=" * 50)
    logger.info("STARTING TRAINING...")
    training_result = trainer.train()
    logger.info("TRAINING COMPLETED. Final training loss: %.4f", training_result.training_loss)

    logger.info("VALIDATION EVALUATION")
    val_results = trainer.evaluate()
    for key, value in val_results.items():
        if key.startswith('eval_') and isinstance(value, float):
            logger.info("   %s: %.4f", key[len('eval_'):], value)

    logger.info("TEST EVALUATION")
    test_results = trainer.predict(test_dataset)
    for key, value in test_results.metrics.items():
        if key.startswith('test_') and isinstance(value, float):
            logger.info("   %s: %.4f", key[len('test_'):], value)

    predictions = np.argmax(test_results.predictions, axis=1)
    true_labels = test_results.label_ids

    # labels= must be the integer ids (true_labels/predictions are ints)
    report = classification_report(
        true_labels, predictions, labels=all_label_ids, target_names=label_names,
        digits=4, zero_division=0
    )
    logger.info("CLASSIFICATION REPORT:\n%s", report)

    cm = confusion_matrix(true_labels, predictions, labels=all_label_ids)
    class_totals = cm.sum(axis=1)
    per_class_accuracy = np.divide(cm.diagonal(), class_totals,
                                   out=np.zeros(len(class_totals), dtype=float), where=class_totals > 0)
    logger.info("PER-CLASS ACCURACY:")
    for i, acc in zip(all_label_ids, per_class_accuracy):
        logger.info("   %s: %.4f", inverse_label_mapping[i], acc)

    report_path = output_path / f"classification_report_{experiment_name}.txt"
    report_path.write_text(report, encoding='utf-8')
    np.savetxt(output_path / f"confusion_matrix_{experiment_name}.csv", cm, fmt="%d", delimiter=",",
               header=",".join(label_names), comments="")
    logger.info("Classification report saved: %s", report_path)

    final_model_dir = output_path / f"final_{experiment_name}"
    final_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))

    config_dict = {
        'experiment_name': experiment_name,
        'config': asdict(config),
        'label_mapping': label_mapping,
        'inverse_label_mapping': inverse_label_mapping,
        'dataset_sizes': {'train': len(final_train_df), 'val': len(val_df), 'test': len(test_df)},
        'per_class_accuracy': {inverse_label_mapping[i]: float(a) for i, a in zip(all_label_ids, per_class_accuracy)},
        'final_metrics': {k: float(v) for k, v in test_results.metrics.items() if isinstance(v, (int, float))},
    }
    with open(final_model_dir / 'experiment_config.json', 'w', encoding='utf-8') as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)
    logger.info("Model + experiment_config.json saved to: %s", final_model_dir)

    archive_path = shutil.make_archive(str(final_model_dir), 'zip', final_model_dir)
    logger.info("Model archive created: %s", archive_path)

    if config.use_augmentation and config.augmentation_mode == 'pre_generated':
        aug_dir = output_path / f"augmented_{experiment_name}"
        if aug_dir.exists():
            logger.info("Augmented files available in %s (not archived, may be very large)", aug_dir)

    accuracy = test_results.metrics['test_accuracy']
    f1_macro = test_results.metrics['test_f1_macro']
    logger.info("=" * 60)
    logger.info("EXPERIMENT SUMMARY | %s | dataset=%s | augmentation=%s | model=%s",
                experiment_name, config.dataset_choice.upper(),
                f"{config.augmentation_type} ({config.augmentation_mode})" if config.use_augmentation else "Disabled",
                config.model_name.split('/')[-1])
    logger.info("FINAL RESULTS | accuracy=%.4f | f1_macro=%.4f", accuracy, f1_macro)
    logger.info("=" * 60)

    return {
        'model': model,
        'processor': processor,
        'config': config_dict,
        'test_results': test_results.metrics,
        'model_path': str(final_model_dir)
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Wav2Vec2 Fine-tuning Trainer - Italian Speech Emotion Recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        Examples:
        python -m src.training.wav2vec2_trainer --data-dir data/ --output-dir output/ --experiment both_full_aug
        python -m src.training.wav2vec2_trainer --data-dir data/ --output-dir output/            # YAML defaults
        python -m src.training.wav2vec2_trainer --data-dir data/ --output-dir output/ -c my_config.yaml -e both_pitch
        """
    )
    parser.add_argument("--data-dir", required=True, help="Directory with EMOVO/ and/or emozionalmente_dataset/")
    parser.add_argument("--output-dir", required=True, help="Output directory for results and models")
    parser.add_argument("--config", "-c", default="configs/train_config.yaml", help="YAML config path")
    parser.add_argument("--experiment", "-e", default=None,
                        help="Experiment preset name defined under 'experiments:' in the YAML")
    parser.add_argument("--experiment-name", default=None,
                        help="Output name (default: the --experiment name, or 'wav2vec2_training')")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    args = parser.parse_args()
    if args.experiment_name is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", args.experiment_name):
        parser.error("--experiment-name may only contain letters, digits, '_', '-' and '.'")
    return args


def main():
    args = parse_args()
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        sys.exit(1)

    try:
        config = TrainingConfig.load_from_yaml(args.config, experiment_name=args.experiment)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Error loading configuration: %s", e)
        sys.exit(1)
        
    experiment_name = args.experiment_name or args.experiment or "wav2vec2_training"

    required_dirs = {"emovo": ["EMOVO"], "emozionalmente": ["emozionalmente_dataset"],
                     "both": ["EMOVO", "emozionalmente_dataset"]}[config.dataset_choice]
    for name in required_dirs:
        if not (data_dir / name).is_dir():
            logger.error("%s directory not found: %s", name, data_dir / name)
            sys.exit(1)

    logger.info("Experiment: %s | dataset=%s | augmentation=%s", experiment_name, config.dataset_choice,
                f"{config.augmentation_type} ({config.augmentation_mode})" if config.use_augmentation else "Disabled")

    try:
        results = train_wav2vec2_model(config=config, data_dir=args.data_dir,
                                       output_dir=args.output_dir, experiment_name=experiment_name)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.error("Training failed: %s", e)
        traceback.print_exc()
        sys.exit(1)

    logger.info("Training completed. Model saved to: %s", results['model_path'])
    logger.info("Test accuracy: %.4f | Test F1-macro: %.4f",
                results['test_results']['test_accuracy'], results['test_results']['test_f1_macro'])


if __name__ == "__main__":
    main()