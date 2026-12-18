from minisearch.ir_advanced import first, fusion, metric


def test_first_executed_query():
    assert first({"events": []}) is None
    assert (
        first(
            {
                "events": [
                    dict(action="search", value="empty", hits=[]),
                    dict(action="search", value="second", hits=[]),
                ]
            }
        )
        == "empty"
    )


def test_rrf_missing_duplicate_ties():
    assert fusion([2, 2, 3], [1, 3]) == [3, 1, 2]
    assert fusion([], []) == []
    assert fusion(range(25)) == list(range(20))


def test_cutoff():
    assert metric([], {1, 2}, 2) == [0, 0, 0, 0, 0, 0, 0]
    assert metric([3, 1, 2], {1, 2}, 2) == [1, 0.5, 0.5, 0, 0.5, 1, 2]
    assert metric([1], {1}, 2)[1] == 0.5
