import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


zeroscope = load('summarize_metrics', 'backends/zeroscope/eval/summarize_metrics.py')
cogvideox = load('summarize_cogvideox_action_results', 'backends/cogvideox/experiments/summarize_cogvideox_action_results.py')

VIDEOS = [('running_1', 4), ('running_2', 1), ('running_3', 2)]


def write_action_binding(root, grid_folder, score_name):
    grid = root / 't2v_compbench' / grid_folder
    grid.mkdir(parents=True)
    ordered = sorted(VIDEOS)
    (grid / 'video_mapping.json').write_text(json.dumps(
        [{'index': f'{i:04d}.png', 'original_name': name} for i, (name, _) in enumerate(ordered, 1)]
    ))
    scores = root / 't2v_compbench/action_binding'
    scores.mkdir(parents=True, exist_ok=True)
    with (scores / score_name).open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['name', 'prompt', 'Score'])
        for i, (_, score) in enumerate(ordered, 1):
            writer.writerow([f'{i:04d}.png', 'A man is running.', score])
        writer.writerow(['score: ', 0.5])


class ZeroScopeSummaryTest(unittest.TestCase):
    def test_uses_the_paper_scale_and_sample_std(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_action_binding(root, 'grid/checkpoint_1000/model', 'model_action_binding_score.csv')
            with (root / 'inference_metrics.csv').open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['video_path', 'viclip_text_alignment'])
                writer.writerows([['a.mp4', 0.1], ['b.mp4', 0.3]])

            rows = {row['metric']: row for row in zeroscope.summarize(root)}
            # Scores 4, 1 and 2 map to 1, 0 and 1/3; the overall row is left out.
            self.assertEqual(rows['action_binding']['count'], 3)
            self.assertAlmostEqual(rows['action_binding']['mean'], 4 / 9)
            self.assertAlmostEqual(rows['action_binding']['std'], (7 / 27) ** 0.5)
            self.assertAlmostEqual(rows['viclip_text_alignment']['mean'], 0.2)
            self.assertAlmostEqual(rows['viclip_text_alignment']['std'], 0.02 ** 0.5)
            self.assertTrue((root / 'metrics_summary.csv').is_file())


class CogVideoXSummaryTest(unittest.TestCase):
    def test_matches_rows_to_videos(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_action_binding(root, 'action_binding_grid/model', 'model_action_binding_score.csv')
            names = {name for name, _ in VIDEOS}
            summary = cogvideox.summarize_action_binding(root, names)
            self.assertEqual(summary.count, 3)
            self.assertAlmostEqual(summary.mean, 4 / 9)
            with self.assertRaises(ValueError):
                cogvideox.summarize_action_binding(root, names - {'running_1'})


if __name__ == '__main__':
    unittest.main()
