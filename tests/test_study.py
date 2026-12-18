from minisearch.overnight import reward


def test_conditional():
    for em in [0, 1]:
        row = dict(reward=em, searches=3)
        assert reward(row, "conditional") == (0.94 if em else 0)
        assert reward(row, "cost") == em - 0.06


def test_four_samples_cost_signal():
    from minisearch.grpo import advantages

    for scores, want in [
        ([0] * 4, [0.0, 0.0, 0.0, 0.0]),
        ([0, 1, 0, 1], [0.0, 0.98, 0.0, 0.94]),
        ([1] * 4, [1.0, 0.98, 0.96, 0.94]),
    ]:
        actual = [
            reward(dict(reward=score, searches=i), "conditional")
            for i, score in enumerate(scores)
        ]
        assert actual == want
        assert bool(advantages(actual).any()) == bool(any(scores))


def test_pairing_rejects_mismatched_ids():
    import pytest
    from minisearch.analysis import paired

    with pytest.raises(AssertionError):
        paired([dict(task=dict(task_id="1"))], [dict(task=dict(task_id="2"))])


def test_budgeted_rollout_tracks_ids():
    from minisearch.verify_study import divergence

    a = [dict(text="x"), dict(text="y")]
    assert divergence(a, a, "text") is None
    assert divergence(a, a[:1], "text") == 1
    assert divergence(a, [dict(text="q")], "text") == 0
