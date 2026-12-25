import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('zero_evaluate', Path(__file__).resolve().parents[1] / 'adapters/zeroscope_evaluate.py')
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class ZeroEvaluationTest(unittest.TestCase):
    def test_passes_records_to_original_evaluator_and_writer(self):
        native = SimpleNamespace(EVALUATION_METRICS=['native_default'],
                                 run_v2v_eval_subprocess=Mock(return_value={'native_default': 0.125}),
                                 write_inference_metric_csvs=Mock())
        with tempfile.TemporaryDirectory() as tmp:
            records = Path(tmp) / 'records.json'
            records.write_text(json.dumps([{'video_path': 'relative/video.mp4', 'prompt': 'original prompt', 'seed': 42}]))
            output = Path(tmp) / 'evaluation'
            with patch.object(adapter.importlib, 'import_module', return_value=native):
                adapter.main(['--records-file', str(records), '--output-path', str(output), '--device', 'cpu'])
            native.run_v2v_eval_subprocess.assert_called_once_with(
                edit_video=Path('relative/video.mp4'), edit_prompt='original prompt',
                eval_device='cpu', metrics=['native_default'])
            result = json.loads((output / 'evaluation.json').read_text())
            self.assertEqual(result[0]['metrics'], {'native_default': 0.125})
            native.write_inference_metric_csvs.assert_called_once()

    def test_closes_original_logger_on_evaluation_failure(self):
        native = SimpleNamespace(EVALUATION_METRICS=['native_default'],
                                 run_v2v_eval_subprocess=Mock(side_effect=RuntimeError('native failure')))
        logger = Mock()
        factory = Mock(return_value=logger)
        with tempfile.TemporaryDirectory() as tmp:
            records = Path(tmp) / 'records.jsonl'
            records.write_text(json.dumps({'video_path': 'video.mp4', 'prompt': 'prompt'}) + '\n')
            imports = {'infer.infer': native, 'logger': SimpleNamespace(configure_logger=factory)}
            with patch.object(adapter.importlib, 'import_module', side_effect=imports.__getitem__):
                with self.assertRaisesRegex(RuntimeError, 'native failure'):
                    adapter.main(['--records-file', str(records), '--output-path', tmp, '--comet'])
            logger.end.assert_called_once()


if __name__ == '__main__':
    unittest.main()
