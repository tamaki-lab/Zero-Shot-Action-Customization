"""Resolve commands, environments and working directories for native runners."""

import configparser
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent

BACKENDS = {
    'zeroscope': ROOT / 'backends/zeroscope',
    'cogvideox': ROOT / 'backends/cogvideox',
}

COMET_MODES = ('auto', 'on', 'off')


def comet_api_key_found(env, cwd):
    """Look for a Comet API key where the Comet SDK looks for one."""
    if env.get('COMET_API_KEY', '').strip():
        return True

    paths = []
    if env.get('COMET_CONFIG'):
        path = Path(env['COMET_CONFIG']).expanduser()
        paths.append(path / '.comet.config' if path.is_dir() else path)
    paths += [cwd / '.comet.config', Path.home() / '.comet.config']

    for path in paths:
        parser = configparser.ConfigParser()
        try:
            parser.read(path)
        except (OSError, configparser.Error):
            continue
        if parser.get('comet', 'api_key', fallback='').strip():
            return True
    return False


def apply_comet_mode(runtime, env, cwd):
    """auto: log only when an API key is found; on: leave it to the config; off: never log."""
    mode = str(runtime.get('comet', 'auto')).lower()
    if mode not in COMET_MODES:
        raise ValueError(f'runtime "comet" must be one of {COMET_MODES}, not {mode!r}')

    if mode == 'off' or (mode == 'auto' and not comet_api_key_found(env, cwd)):
        env['ZSAC_COMET'] = 'off'
        if mode == 'auto':
            print('Comet: no API key found, so nothing is sent to Comet. '
                  'Set "comet" in the runtime JSON to change this.', file=sys.stderr)


def make_launch(args, native_args):
    cwd = BACKENDS[args.model]

    runtime = {}
    runtime_path = args.runtime or ROOT / 'config/runtime.local.json'
    if args.runtime is None and not runtime_path.exists():
        runtime_path = ROOT / 'runtime.local.json'  # Compatibility with existing local setup.
    runtime_path = runtime_path.expanduser()

    if runtime_path.exists():
        runtime = json.loads(runtime_path.read_text())
    elif args.runtime:
        raise FileNotFoundError(runtime_path)

    model_settings = runtime.get(args.model, {})
    python_executable = str(
        Path(model_settings.get('python', sys.executable)).expanduser().absolute()
    )

    env = os.environ.copy()
    env.update({str(k): str(v) for k, v in model_settings.get('env', {}).items()})

    comet_config = runtime.get('comet_config')

    if comet_config is not None:
        comet_path = Path(comet_config).expanduser()

        if not comet_path.is_absolute():
            comet_path = runtime_path.resolve().parent / comet_path

        if not comet_path.is_file():
            raise FileNotFoundError(comet_path)

        env['COMET_CONFIG'] = str(comet_path.absolute())

    apply_comet_mode(runtime, env, cwd)

    config = args.config.expanduser().absolute() if args.config else None

    if config is not None and not config.is_file():
        raise FileNotFoundError(config)

    if args.action in ('train', 'generate') and config is None:
        raise ValueError('Select a config with --config')

    if args.action != 'evaluate' and args.evaluator:
        raise ValueError('--evaluator is only valid for evaluate')

    if args.action == 'train':
        if args.model == 'zeroscope':
            target = ['-m', 'train.train']
        else:
            target = ['experiments/run_train_config.py']

        command = [python_executable, *target, '--config', str(config)]

    elif args.action == 'generate':
        if args.model == 'zeroscope':
            command = [python_executable, '-m', 'infer.infer', '--config', str(config)]
        else:
            command = [
                python_executable,
                'experiments/run_infer_eval_config.py',
                str(config),
                '--skip-eval',
            ]

    elif (
        args.action == 'evaluate'
        and config is not None
        and args.model == 'cogvideox'
    ):
        if args.evaluator:
            raise ValueError('Config-driven evaluation selects metrics from its config')

        command = [
            python_executable,
            'experiments/run_infer_eval_config.py',
            str(config),
            '--skip-generate',
        ]

    else:
        if config is not None:
            raise ValueError('This evaluator takes native arguments after --, not --config')

        evaluator = args.evaluator or 'action-binding'
        scripts = {'action-binding': 'eval/t2v_compbench_action_binding.py'}

        if args.model == 'cogvideox':
            scripts.update(
                viclip='eval/viclip_text_alignment.py',
                v2vbench='eval/v2vbench_summary.py',
            )

        if args.model == 'zeroscope' and evaluator in ('viclip', 'v2vbench'):
            command = [python_executable, str(ROOT / 'adapters/zeroscope_evaluate.py')]
            if evaluator == 'viclip':
                command += ['--metrics', 'viclip_text_alignment']
        else:
            if evaluator not in scripts or not (cwd / scripts[evaluator]).is_file():
                raise ValueError(f'No standalone {evaluator} runner for {args.model}')
            command = [python_executable, scripts[evaluator]]

        evaluation_python = model_settings.get('evaluation_python')
        if evaluation_python:
            command[0] = str(Path(evaluation_python).expanduser().absolute())

    command.extend(native_args)
    return command, cwd, env
