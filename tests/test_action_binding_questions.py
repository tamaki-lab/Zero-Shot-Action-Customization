import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ZEROSCOPE = Path(__file__).resolve().parents[1] / 'backends/zeroscope'

spec = importlib.util.spec_from_file_location(
    'action_binding_questions',
    ZEROSCOPE / 'common/action_binding_questions.py',
)
questions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(questions)


REFERENCE_PATH = ZEROSCOPE / 'thirdparty/T2V-CompBench/meta_data/action_binding_test.json'


class ActionBindingQuestionsTest(unittest.TestCase):
    @unittest.skipUnless(REFERENCE_PATH.exists(), 'T2V-CompBench submodule is not checked out')
    def test_reproduces_the_experiment_1_question_file(self):
        reference_path = REFERENCE_PATH
        reference = json.loads(reference_path.read_text())

        for entry in reference:
            with self.subTest(name=entry['name']):
                generated = questions.build_question(entry['name'], entry['prompt'] + '.')
                self.assertEqual(generated, entry)

    def test_longer_names_are_matched_first(self):
        built = questions.build_questions([
            ('running', 'A man is running in the stadium.'),
            ('Running_turn', 'A man is doing running turn in the stadium.'),
            ('running', 'A man is running in the stadium.'),
        ])

        self.assertEqual([entry['name'] for entry in built], ['running_turn', 'running'])

    def test_same_name_with_different_prompts_is_rejected(self):
        with self.assertRaises(ValueError):
            questions.build_questions([
                ('jumping', 'A man is jumping in the stadium.'),
                ('jumping', 'A man is jumping in the park.'),
            ])

    def test_prompt_without_subject_is_rejected(self):
        with self.assertRaises(ValueError):
            questions.build_question('jumping', 'Jumping in the stadium.')

    def test_written_file_is_readable_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = questions.write_questions(
                [('skip', 'A man is doing skip in the stadium.')],
                Path(directory) / 'nested/questions.json',
            )
            self.assertEqual(json.loads(path.read_text())[0]['phrase_0'],
                             ['a man?', 'a man is doing skip?'])


if __name__ == '__main__':
    unittest.main()
