"""Metric conventions shared by the backends."""

ACTION_BINDING_MIN_SCORE = 1.0
ACTION_BINDING_MAX_SCORE = 4.0


def normalize_action_binding_score(score):
    """Map a T2V-CompBench Action Binding score from 1-4 to 0-1, as in the paper.

    Returns None for None, so a missing score stays missing.
    """
    if score is None:
        return None
    normalized = (float(score) - ACTION_BINDING_MIN_SCORE) / (
        ACTION_BINDING_MAX_SCORE - ACTION_BINDING_MIN_SCORE
    )
    return max(0.0, min(1.0, normalized))
