# Standard library imports
import os
import tempfile
import traceback

# Third-party library imports
import yaml
import pandas as pd
from accelerate.logging import get_logger

# First-party imports
from logger import configure_logger

logger = get_logger(__name__, log_level="INFO")


class CometLogger:
    """Handles all Comet ML logging for TextToVideoModel"""

    def __init__(self, config_dict: dict, disable_comet: bool, output_dir: str):
        """
        Args:
            config_dict: Training configuration dict (without 'self' key)
            disable_comet: Whether to disable Comet logging
            output_dir: Output directory for saving assets
        """
        self.output_dir = output_dir
        self.experiment = configure_logger(
            logged_params=config_dict,
            model_name="train",
            disable_logging=disable_comet,
        )

        # Log YAML config to Comet immediately
        self.log_yaml(config_dict)

    @property
    def disabled(self):
        return self.experiment.disabled

    def add_dataset_tags(self, dataset_types):
        """Add dataset type tags to Comet experiment"""
        if self.experiment.disabled:
            return
        try:
            dataset_tag = None
            if "single_video" in dataset_types:
                dataset_tag = "single"
            elif "json" in dataset_types or "folder" in dataset_types:
                dataset_tag = "few"
            elif "image" in dataset_types:
                dataset_tag = "image"
            elif "motions" in dataset_types:
                dataset_tag = "motions"

            if dataset_tag:
                self.experiment.add_tag(dataset_tag)
                logger.info(f"Added dataset tag '{dataset_tag}' to Comet experiment")
        except Exception as e:
            logger.warning(f"Failed to add dataset tag to Comet: {e}")

    def log_metrics(self, metrics_dict: dict, step: int):
        """Log metrics to Comet"""
        if self.experiment.disabled:
            return
        for key, value in metrics_dict.items():
            self.experiment.log_metric(key, value, step=step)

    def log_video(self, video_file_path: str, video_name: str, step: int, metadata=None):
        """Log video to Comet using exported video file"""
        if self.experiment.disabled:
            return
        try:
            metadata = metadata or {}
            self.experiment.log_video(
                video_file_path,
                name=video_name,
                step=step,
                metadata=metadata if len(metadata) > 0 else {"prompt": video_name},
            )
            self.experiment.flush()
            logger.info(
                f"Logged video {video_name} to Comet (video panel) at step {step}"
            )
        except Exception as e:
            logger.warning(f"Failed to log video to Comet: {e}")

    def log_yaml(self, config_dict: dict):
        """Log YAML config to Comet"""
        if self.experiment.disabled:
            return
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".yaml", delete=False
            ) as f:
                yaml.dump(
                    config_dict, f, default_flow_style=False, allow_unicode=True
                )
                temp_yaml_path = f.name

            self.experiment.log_asset(temp_yaml_path, file_name="training_config.yaml")
            os.unlink(temp_yaml_path)
            logger.info("Logged training config YAML to Comet")
        except Exception as e:
            logger.warning(f"Failed to log YAML config to Comet: {e}")

    def log_similarity_weights(self, similarity_weights, verb_dictionary, target_verb):
        """Log similarity weights as a table to Comet"""
        if self.experiment.disabled:
            return
        try:
            data_dict = {}
            data_dict["Target Verb"] = list(target_verb)

            for verb in verb_dictionary:
                data_dict[verb] = []
                for target in target_verb:
                    weights = similarity_weights.get(target, {})
                    weight = weights.get(verb, 0.0)
                    data_dict[verb].append(weight)

            df = pd.DataFrame(data_dict)

            csv_path = os.path.join(self.output_dir, "train_similarity_weights.csv")
            df.to_csv(csv_path, index=False, float_format="%.4f")
            self.experiment.log_asset(csv_path, file_name="train_similarity_weights.csv")
            self.experiment.flush()

            logger.info(
                f"Logged similarity weights table to Comet (DataFrame shape: {df.shape})"
            )
        except Exception as e:
            logger.warning(f"Failed to log similarity weights to Comet: {e}")
            logger.warning(f"Error traceback: {traceback.format_exc()}")

    def end(self):
        """End the Comet experiment"""
        if not self.experiment.disabled:
            self.experiment.end()
