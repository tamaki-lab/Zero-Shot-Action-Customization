from datetime import datetime
from comet_ml import Experiment


def configure_logger(
    logged_params: dict,
    model_name: str,
    disable_logging: bool,
) -> Experiment:
    """comet logger factory

    Args:
        logged_params (dict): hyperparameters to be logged in comet.
            Typically "vars(args)" for logging all parameters in "args".
        model_name (str): modelname to be added as a tag of comet experiment
        disable_logging (bool): disable comet Experiment object

    Returns:
        comet_ml.Experiment: logger
    """

    # Use ./.comet.config and ~/.comet.config
    # to specify API key, workspace and project name.
    # DO NOT put API key in the code!
    from zsac_common.logging import initialize_experiment

    return initialize_experiment(
        Experiment, {"disabled": disable_logging},
        name_factory=lambda: datetime.now().strftime("%Y-%m-%d_%H:%M:%S:%f"),
        tags=[model_name], parameters_factory=lambda: logged_params,
    )
