import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from zsac_common.data import stage_selection, HTTPSRedirects
from zsac_common.logging import initialize_experiment, read_connection_config


class LoggingSetupTest(unittest.TestCase):
    def test_native_call_order_and_values(self):
        calls = []
        class Experiment:
            def __init__(self, **kwargs): calls.append(('construct', kwargs))
            def set_name(self, value): calls.append(('name', value))
            def add_tag(self, value): calls.append(('tag', value))
            def log_parameters(self, value): calls.append(('parameters', value))
        def params():
            calls.append(('read_parameters', None))
            return {'learning_rate': 0.0005}
        initialize_experiment(Experiment, {'disabled': True}, name_factory=lambda:'fixed',
                              tags=['model', 'experiment'], parameters_factory=params)
        self.assertEqual(calls, [('construct', {'disabled': True}), ('name', 'fixed'),
                                ('tag', 'model'), ('tag', 'experiment'), ('read_parameters', None),
                                ('parameters', {'learning_rate':0.0005})])

    def test_switched_off_comet_creates_a_disabled_experiment(self):
        calls = []
        with patch.dict(os.environ, {'ZSAC_COMET': 'off'}):
            initialize_experiment(lambda **kw: calls.append(kw) or SimpleNamespace(), {'project_name': 'zsac'})
        self.assertEqual(calls, [{'project_name': 'zsac', 'disabled': True}])

    def test_existing_experiment_is_not_renamed_or_relogged(self):
        calls=[]
        initialize_experiment(lambda **kw:calls.append(kw), {'previous_experiment':'fixture'})
        self.assertEqual(calls,[{'previous_experiment':'fixture'}])

    def test_central_connection_reads_only_nonsecret_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            default=Path(tmp)/'backend.config';default.write_text('[comet]\nproject_name=old\n')
            central=Path(tmp)/'central.config';central.write_text('[comet]\nproject_name=shared\nworkspace=lab\napi_key=fixture-not-a-real-key\n')
            with patch.dict(os.environ, {'COMET_CONFIG':str(central)}):
                self.assertEqual(read_connection_config(default), {'project_name':'shared','workspace':'lab'})
            central.write_text('[comet]\nproject_name=central-only\n')
            with patch.dict(os.environ, {'COMET_CONFIG':str(central)}):
                self.assertEqual(read_connection_config(default), {'project_name':'central-only'})
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(read_connection_config(default), {'project_name':'old'})


class DataPreparationTest(unittest.TestCase):
    def setup_selection(self, tmp, data=b'original-video-bytes'):
        base=Path(tmp);raw=base/'raw'/'unchanged-name.mp4';raw.parent.mkdir();raw.write_bytes(data)
        cfg=base/'selection.json';cfg.write_text(json.dumps({'samples':[{'action':'running','source':'raw/unchanged-name.mp4','sha256':hashlib.sha256(data).hexdigest()}]}))
        return cfg,raw,base/'prepared'

    def test_bytes_names_and_repeated_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            stage_selection(cfg,out)
            target=out/'running'/raw.name
            self.assertEqual(raw.read_bytes(),target.read_bytes())
            self.assertEqual(stage_selection(cfg,out)['status'],'prepared')

    def test_dry_run_has_no_output_or_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            with patch('zsac_common.data.open_https') as download:
                self.assertEqual(stage_selection(cfg,out,dry_run=True)['status'],'planned')
                download.assert_not_called()
            self.assertFalse(out.exists())

    def test_bad_checksum_never_publishes_a_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            raw.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):
                stage_selection(cfg,out)
            self.assertFalse((out/'running'/raw.name).exists())

    def test_existing_different_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            target=out/'running'/raw.name;target.parent.mkdir(parents=True);target.write_bytes(b'existing')
            with self.assertRaisesRegex(ValueError,'checksum'):
                stage_selection(cfg,out)
            self.assertEqual(target.read_bytes(),b'existing')

    def test_https_download_keeps_expected_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            content=json.loads(cfg.read_text());content['samples'][0]['source']='https://example.invalid/unchanged-name.mp4';cfg.write_text(json.dumps(content))
            with patch('zsac_common.data.open_https',return_value=io.BytesIO(raw.read_bytes())):
                stage_selection(cfg,out)
            self.assertEqual((out/'running'/raw.name).read_bytes(),raw.read_bytes())

    def test_unlisted_files_and_duplicate_targets_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            out.mkdir();(out/'unexpected.mp4').write_bytes(b'extra')
            with self.assertRaisesRegex(ValueError,'outside'):
                stage_selection(cfg,out)
            content=json.loads(cfg.read_text());content['samples']*=2;cfg.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                stage_selection(cfg,out,dry_run=True)

    def test_symlink_escape_and_signed_url_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            out.mkdir();outside=Path(tmp)/'outside';outside.mkdir()
            (out/'running').symlink_to(outside,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'symlink'):
                stage_selection(cfg,out)
            self.assertFalse((outside/raw.name).exists())
            content=json.loads(cfg.read_text());content['samples'][0]['source']='https://example.invalid/clip.mp4?signature=fixture';cfg.write_text(json.dumps(content))
            result=stage_selection(cfg,out,dry_run=True)
            self.assertEqual(result['samples'][0]['source'],'https://example.invalid/clip.mp4')
            self.assertTrue(result['samples'][0]['source_query_omitted'])

    def test_unselected_symlink_directory_cannot_add_training_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            out.mkdir();extra=Path(tmp)/'other';extra.mkdir();(extra/'extra.mp4').write_bytes(b'extra')
            (out/'walking').symlink_to(extra,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'symlink'):
                stage_selection(cfg,out)
            self.assertFalse((out/'selection.json').exists())

    def test_file_mode_and_loader_counts_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            content=json.loads(cfg.read_text())
            renamed=raw.with_suffix('.MP4');raw.rename(renamed)
            content['samples'][0]['source']=str(renamed);cfg.write_text(json.dumps(content))
            result=stage_selection(cfg,out,file_mode=0o644)
            self.assertEqual((out/'running'/renamed.name).stat().st_mode & 0o777,0o644)
            self.assertEqual(result['counts_by_action'],{'running':1})
            self.assertEqual(result['zeroscope_eligible_counts_by_action'],{})
            self.assertTrue(result['warnings'])

    def test_non_https_redirect_is_rejected_before_following(self):
        with self.assertRaisesRegex(ValueError, 'redirect'):
            HTTPSRedirects().redirect_request(None, None, 302, 'redirect', {}, 'http://example.invalid/video.mp4')

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg,raw,out=self.setup_selection(tmp)
            content=json.loads(cfg.read_text());content['samples'][0]['action']='../escape';cfg.write_text(json.dumps(content))
            with self.assertRaises(ValueError):stage_selection(cfg,out)
            self.assertFalse(out.exists())


if __name__ == '__main__':unittest.main()


class ActionBindingScaleTest(unittest.TestCase):
    def test_maps_the_1_to_4_score_to_0_to_1(self):
        from zsac_common.metrics import normalize_action_binding_score

        self.assertEqual(normalize_action_binding_score(1.0), 0.0)
        self.assertEqual(normalize_action_binding_score(4.0), 1.0)
        self.assertAlmostEqual(normalize_action_binding_score(2.5), 0.5)
        self.assertIsNone(normalize_action_binding_score(None))
