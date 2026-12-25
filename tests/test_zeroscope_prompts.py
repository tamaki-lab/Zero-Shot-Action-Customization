from pathlib import Path
import sys
import unittest


ZEROSCOPE = Path(__file__).resolve().parents[1] / 'backends/zeroscope'

try:
    sys.path.insert(0, str(ZEROSCOPE))
    from train.utils.dataset import motion_prompt
except ImportError as error:  # the ZeroScope environment is not installed
    raise unittest.SkipTest(f'ZeroScope training dependencies are missing: {error}')
finally:
    sys.path.remove(str(ZEROSCOPE))


class MotionPromptTest(unittest.TestCase):
    def test_paper_templates(self):
        self.assertEqual(motion_prompt('running', compositional=False), 'A man is running in the stadium.')
        self.assertEqual(motion_prompt('standing up', compositional=False), 'A man is standing up in the stadium.')
        self.assertEqual(motion_prompt('High jump', compositional=True), 'A man is doing High jump in the stadium.')

    def test_folder_underscores_become_spaces(self):
        self.assertEqual(motion_prompt('high_jump', compositional=True), 'A man is doing high jump in the stadium.')


if __name__ == '__main__':
    unittest.main()
