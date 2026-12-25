import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'run_infer_eval_config', ROOT / 'backends/cogvideox/experiments/run_infer_eval_config.py'
)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class CheckpointFolderTest(unittest.TestCase):
    def prepare(self, config, checkpoint_folder):
        with tempfile.TemporaryDirectory() as tmp:
            config = {**config, 'output_dir': str(Path(tmp) / 'out/{run_id}')}
            resolved, _ = runner.prepare_run_config(
                config, Path(tmp) / 'c.yaml', run_group=None, run_id='r',
                checkpoint_folder=checkpoint_folder,
            )
            return resolved

    def test_lora_paths_use_the_given_training_folder(self):
        config = yaml.safe_load((ROOT / 'config/cogvideox/exp2/generate_basic.yaml').read_text())
        resolved = self.prepare(config, '/runs/exp2/')
        self.assertEqual(resolved['lora_paths']['running'], '/runs/exp2/checkpoint-1000/motion_loras/running')

    def test_config_value_is_the_default(self):
        config = yaml.safe_load((ROOT / 'config/cogvideox/exp2/generate_zero_shot.yaml').read_text())
        resolved = self.prepare(config, None)
        self.assertTrue(resolved['lora_paths']['walking'].startswith('outputs/train/exp2/'))

    def test_missing_training_folder_is_an_error(self):
        config = {'lora_paths': {'running': '{checkpoint_folder}/checkpoint-1000/motion_loras/running'}}
        with self.assertRaises(ValueError):
            self.prepare(config, None)


if __name__ == '__main__':
    unittest.main()
