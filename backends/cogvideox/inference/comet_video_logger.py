import atexit
import logging
import os
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class CometVideoLogger:
    def __init__(self) -> None:
        self.experiment = None
        experiment_key = os.environ.get("COMET_EXPERIMENT_KEY")
        if not experiment_key:
            return

        try:
            from comet_ml import ExistingExperiment
        except ImportError:
            logger.warning("Comet video upload disabled: comet_ml is not installed.")
            return

        from zsac_common.logging import initialize_experiment

        self.experiment = initialize_experiment(ExistingExperiment, {"previous_experiment": experiment_key})
        atexit.register(self.close)

    def log_video(self, video_path: str | Path, metadata: dict[str, Any], index: int) -> None:
        if self.experiment is None:
            return

        path = Path(video_path)
        if not path.is_file():
            logger.warning("Comet video upload skipped because file is missing: %s", path)
            return

        target_action = str(metadata.get("target_action") or "video").replace(" ", "_")
        seed = metadata.get("seed", "na")
        name = f"inference/{index:04d}_{target_action}_seed_{seed}.mp4"
        try:
            self.experiment.log_video(str(path), name=name, metadata=metadata)
        except TypeError:
            self.experiment.log_video(str(path), name=name)
        self.experiment.flush()
        logger.info("Uploaded generated video to Comet: %s", path)

    def close(self) -> None:
        if self.experiment is None:
            return
        experiment = self.experiment
        self.experiment = None
        experiment.end()
