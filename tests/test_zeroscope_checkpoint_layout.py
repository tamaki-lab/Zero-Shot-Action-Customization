import json
from pathlib import Path
import sys
import tempfile
import unittest


ZEROSCOPE = Path(__file__).resolve().parents[1] / 'backends/zeroscope'

try:
    sys.path.insert(0, str(ZEROSCOPE))
    from infer.infer import check_single_temporal_lora, load_verb_mapping
except ImportError as error:  # the ZeroScope environment is not installed
    raise unittest.SkipTest(f'ZeroScope inference dependencies are missing: {error}')
finally:
    sys.path.remove(str(ZEROSCOPE))


MAPPING = {'dataset_type': 'motion', 'verb_dictionary': ['running']}


def make_run(root, mapping_in_run_folder, mapping_in_checkpoint):
    lora = root / 'checkpoint-1000/temporal/lora'
    lora.mkdir(parents=True)
    (lora / '1000_running.pt').write_bytes(b'')
    if mapping_in_run_folder:
        (root / 'verb_mapping.json').write_text(json.dumps(MAPPING))
    if mapping_in_checkpoint:
        (root / 'checkpoint-1000/verb_mapping.json').write_text(json.dumps(MAPPING))
    return lora


class CheckpointLayoutTest(unittest.TestCase):
    def test_reads_the_mapping_from_the_run_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            make_run(Path(directory), True, False)
            self.assertEqual(load_verb_mapping(directory, 1000), MAPPING)

    def test_reads_the_mapping_from_the_checkpoint_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            make_run(Path(directory), False, True)
            self.assertEqual(load_verb_mapping(directory, 1000), MAPPING)

    def test_per_action_checkpoint_without_mapping_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            lora = make_run(Path(directory), False, False)
            self.assertIsNone(load_verb_mapping(directory, 1000))
            with self.assertRaises(FileNotFoundError):
                check_single_temporal_lora(str(lora), directory, 1000)

    def test_single_lora_checkpoint_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            lora = Path(directory) / 'checkpoint-1000/temporal/lora'
            lora.mkdir(parents=True)
            (lora / '1000_unet.pt').write_bytes(b'')
            check_single_temporal_lora(str(lora), directory, 1000)


if __name__ == '__main__':
    unittest.main()
