"""Common Comet initialization without changing backend metric recording."""
import configparser
import os
from pathlib import Path


def read_connection_config(default_path):
    """Overlay explicit central fields on native defaults; credentials stay with SDK."""
    paths = [Path(default_path)]
    override = os.environ.get('COMET_CONFIG')
    if override:
        path = Path(override).expanduser()
        paths.append(path / '.comet.config' if path.is_dir() else path)
    result = {}
    for path in paths:
        if not path.exists():
            continue
        parser = configparser.ConfigParser()
        parser.read(path)
        if not parser.has_section('comet'):
            continue
        for key in ('project_name', 'workspace'):
            value = parser.get('comet', key, fallback='').strip()
            if value:
                result[key] = value
    return result


# Set to "off" by the launcher when Comet logging is switched off (see launcher.py).
COMET_SWITCH = 'ZSAC_COMET'


def comet_switched_off():
    return os.environ.get(COMET_SWITCH, '').strip().lower() == 'off'


def initialize_experiment(factory, connection, *, name_factory=None, tags=(), parameters_factory=None):
    """Keep constructor -> name -> tags -> parameters ordering from native loggers."""
    if comet_switched_off():
        # A disabled Comet experiment accepts every call and sends nothing.
        connection = {**connection, 'disabled': True}
    experiment = factory(**connection)
    if name_factory is not None:
        experiment.set_name(name_factory())
    for tag in tags:
        experiment.add_tag(tag)
    if parameters_factory is not None:
        experiment.log_parameters(parameters_factory())
    return experiment
