"""Build the T2V-CompBench action-binding question file from generated videos.

T2V-CompBench matches each video to a question entry whose ``name`` appears in
the video file name, then asks the evaluator whether ``phrase_0`` (the subject
and the subject doing the action) is depicted. Building the entries from the
prompts that were actually generated keeps every action of an experiment
covered, instead of relying on a fixed list of actions.

Example for the prompt "A man is doing high jump in the stadium.":

    {
        "name": "high_jump",
        "prompt": "A man is doing high jump in the stadium",
        "phrase_0": ["a man?", "a man is doing high jump?"],
        "phrase_1": ["the stadium?", "in the stadium?"],
    }
"""

import json
from pathlib import Path


def build_question(name, prompt):
    """Return one question entry for a generated prompt."""
    sentence = prompt.strip().rstrip(".").strip()
    action_part, location = _split_location(sentence)

    if " is " not in action_part:
        raise ValueError(
            f"Cannot find the subject of {prompt!r}; expected '<subject> is <action>'"
        )

    subject = action_part.split(" is ", 1)[0]
    entry = {
        "name": name.lower(),
        "prompt": sentence,
        "phrase_0": [_lower_first(subject) + "?", _lower_first(action_part) + "?"],
    }

    if location is not None:
        entry["phrase_1"] = [location + "?", "in " + location + "?"]

    return entry


def build_questions(named_prompts):
    """Return question entries for (name, prompt) pairs, one per name.

    Longer names come first because T2V-CompBench takes the first name that is
    contained in the video file name ("running" is also in "running_turn").
    """
    prompts_by_name = {}

    for name, prompt in named_prompts:
        name = name.lower()
        previous = prompts_by_name.setdefault(name, prompt)

        if previous != prompt:
            raise ValueError(
                f"Videos named {name!r} have different prompts: {previous!r} and {prompt!r}"
            )

    names = sorted(prompts_by_name, key=lambda name: (-len(name), name))
    return [build_question(name, prompts_by_name[name]) for name in names]


def write_questions(named_prompts, path):
    """Write the question file and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    questions = build_questions(named_prompts)
    path.write_text(json.dumps(questions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return path


def _split_location(sentence):
    """Split "<action> in <location>" into the action and the location."""
    marker = " in "

    if marker not in sentence:
        return sentence, None

    action_part, location = sentence.rsplit(marker, 1)
    return action_part, location


def _lower_first(text):
    return text[:1].lower() + text[1:]
