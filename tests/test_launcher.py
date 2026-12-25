import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import main as entrypoint
import launcher
from args import parse_args


COG_TRAIN = str(launcher.ROOT / 'config/cogvideox/exp2/train.yaml')
COG_GENERATE = str(launcher.ROOT / 'config/cogvideox/exp2/generate_basic.yaml')


class LauncherTest(unittest.TestCase):
    def test_paper_configs_resolve_without_loading_models(self):
        configs = sorted((launcher.ROOT / 'config').glob('*/exp*/*.yaml'))
        self.assertTrue(configs)
        for config in configs:
            model = config.relative_to(launcher.ROOT / 'config').parts[0]
            action = 'train' if config.stem.startswith('train') else 'generate'
            with self.subTest(config=str(config.relative_to(launcher.ROOT))):
                with patch('subprocess.run') as run, contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(entrypoint.main([action, '--model', model,
                                               '--config', str(config), '--dry-run']), 0)
                run.assert_not_called()
                record = json.loads(out.getvalue())
                self.assertTrue(Path(record['cwd']).is_dir())
                self.assertIn(str(config), record['command'])

    def test_native_arguments_cwd_and_exit_status_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / 'config with spaces.yaml'
            config.write_text('prompt: example\n')
            with patch('subprocess.run', return_value=argparse.Namespace(returncode=7)) as run:
                result = entrypoint.main(['generate', '--model', 'zeroscope',
                                    '--config', str(config), '--', '--disable_comet', '--disable_validation'])
            self.assertEqual(result, 7)
            command = run.call_args.args[0]
            self.assertEqual(command[1:], ['-m', 'infer.infer', '--config', str(config),
                                          '--disable_comet', '--disable_validation'])
            self.assertEqual(run.call_args.kwargs['cwd'], launcher.BACKENDS['zeroscope'])
            self.assertFalse(run.call_args.kwargs['check'])

    def test_cog_generation_uses_original_config_wrapper(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            entrypoint.main(['generate', '--model', 'cogvideox', '--config', COG_GENERATE, '--dry-run'])
        command = json.loads(out.getvalue())['command']
        self.assertEqual(command[1], 'experiments/run_infer_eval_config.py')
        self.assertEqual(command[-1], '--skip-eval')

    def test_config_evaluation_uses_original_wrapper(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / 'resolved.yaml'
            cfg.write_text('output_dir: outputs/existing\n')
            with contextlib.redirect_stdout(io.StringIO()) as out:
                entrypoint.main(['evaluate', '--model', 'cogvideox', '--config', str(cfg), '--dry-run'])
            command = json.loads(out.getvalue())['command']
            self.assertEqual(command[1:], ['experiments/run_infer_eval_config.py', str(cfg), '--skip-generate'])

    def test_standalone_evaluation_uses_evaluation_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = Path(tmp) / 'runtime.json'
            runtime.write_text(json.dumps({'cogvideox': {'python': '/model/python', 'evaluation_python': '/eval/python'}}))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                entrypoint.main(['evaluate', '--model', 'cogvideox', '--evaluator', 'viclip', '--runtime', str(runtime), '--dry-run'])
            self.assertEqual(json.loads(out.getvalue())['command'][0], '/eval/python')

    def test_signal_exit_is_reported_as_shell_status(self):
        with patch('subprocess.run', return_value=argparse.Namespace(returncode=-15)):
            self.assertEqual(entrypoint.main(['train', '--model', 'cogvideox', '--config', COG_TRAIN]), 143)

    def test_zero_evaluation_keeps_backend_working_directory(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            entrypoint.main(['evaluate', '--model', 'zeroscope', '--evaluator', 'viclip', '--dry-run'])
        launch = json.loads(out.getvalue())
        self.assertEqual(launch['cwd'], str(launcher.BACKENDS['zeroscope']))
        self.assertEqual(launch['command'][1:],
                         [str(launcher.ROOT / 'adapters/zeroscope_evaluate.py'), '--metrics', 'viclip_text_alignment'])

    def test_central_comet_path_is_relative_to_runtime_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            connection = folder / 'comet.local.config'
            connection.write_text('[comet]\nproject_name=fixture\n')
            runtime = folder / 'runtime.json'
            runtime.write_text(json.dumps({'comet_config': connection.name, 'cogvideox': {'python':'/model/python'}}))
            with patch('subprocess.run', return_value=argparse.Namespace(returncode=0)) as run:
                entrypoint.main(['train', '--model', 'cogvideox', '--config', COG_TRAIN, '--runtime', str(runtime)])
            self.assertEqual(run.call_args.kwargs['env']['COMET_CONFIG'], str(connection))

    def test_legacy_runtime_link_keeps_central_config_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); folder = root / 'config'; folder.mkdir()
            connection = folder / 'comet.local.config'; connection.write_text('[comet]\nproject_name=fixture\n')
            runtime = folder / 'runtime.json'; runtime.write_text(json.dumps({'comet_config':connection.name}))
            link = root / 'runtime.json'; link.symlink_to(runtime)
            with patch('subprocess.run', return_value=argparse.Namespace(returncode=0)) as run:
                entrypoint.main(['train', '--model', 'cogvideox', '--config', COG_TRAIN, '--runtime', str(link)])
            self.assertEqual(run.call_args.kwargs['env']['COMET_CONFIG'], str(connection))

    def test_explicit_missing_runtime_fails_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch('subprocess.run') as run, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    entrypoint.main(['train', '--model', 'cogvideox', '--config', COG_TRAIN,
                               '--runtime', str(Path(tmp) / 'missing.json')])
            run.assert_not_called()

    def test_separate_environments_are_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime=Path(tmp)/'runtime.json'
            runtime.write_text(json.dumps({'cogvideox':{'python':'/custom/cog/bin/python'},
                                          'zeroscope':{'python':'/custom/zero/bin/python'}}))
            zeroscope_config = str(launcher.ROOT / 'config/zeroscope/exp2/train.yaml')
            for model, selection, expected in [
                    ("cogvideox", ['--config', COG_TRAIN], '/custom/cog/bin/python'),
                    ('zeroscope', ['--config', zeroscope_config], '/custom/zero/bin/python')]:
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    entrypoint.main(['train', '--model', model, *selection,
                                     '--runtime', str(runtime), '--dry-run'])
                self.assertEqual(json.loads(out.getvalue())['command'][0], expected)


class ArgumentParsingTest(unittest.TestCase):
    def test_forwarded_options_do_not_change_common_options(self):
        forwarded = ["--model", "native-model", "--prompt", "two words", "--"]
        _, args, native_args = parse_args([
            "generate", "--model", "zeroscope", "--", *forwarded,
        ])

        self.assertEqual(args.model, "zeroscope")
        self.assertEqual(native_args, forwarded)

    def test_native_options_require_separator(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                parse_args(["generate", "--model", "zeroscope", "--native-option"])

        self.assertEqual(caught.exception.code, 2)


class CometModeTest(unittest.TestCase):
    def mode(self, runtime, env=None, config_text=None):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(Path, 'home', return_value=Path(tmp) / 'home'), \
                contextlib.redirect_stderr(io.StringIO()):
            env = dict(env or {})
            if config_text is not None:
                (Path(tmp) / '.comet.config').write_text(config_text)
            launcher.apply_comet_mode(runtime, env, Path(tmp))
            return env.get('ZSAC_COMET')

    def test_auto_without_api_key_switches_comet_off(self):
        self.assertEqual(self.mode({}), 'off')

    def test_auto_with_api_key_leaves_comet_to_the_config(self):
        self.assertIsNone(self.mode({}, env={'COMET_API_KEY': 'key'}))
        self.assertIsNone(self.mode({'comet': 'auto'}, config_text='[comet]\napi_key = key\n'))

    def test_project_name_alone_is_not_an_api_key(self):
        self.assertEqual(self.mode({}, config_text='[comet]\nproject_name = zsac\n'), 'off')

    def test_explicit_modes(self):
        self.assertEqual(self.mode({'comet': 'off'}, env={'COMET_API_KEY': 'key'}), 'off')
        self.assertIsNone(self.mode({'comet': 'on'}))
        with self.assertRaises(ValueError):
            self.mode({'comet': 'sometimes'})


if __name__ == '__main__':
    unittest.main()
