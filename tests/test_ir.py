from minisearch.ir import corpus, metrics, rank, retrieve


def test_ids():
    docs, ids = corpus([dict(task_id="a", docs=["X: one","Y"]),
                        dict(task_id="b", docs=["X: two","X: one"])])
    assert len(docs) == 3 and ids == {"a":[0,1],"b":[2,0]}


def test_order_and_empty():
    assert rank([0,-1,1,1], [3,2,1,0]) == [2,3]
    assert metrics([], {2}) == dict(hit=0, recall=0, full=0)
    assert metrics([1,2,3], {2,3})["recall"] == 0.5


def test_restrict_before_cutoff(tmp_path):
    tasks = [dict(task_id="a", question="cat", docs=["cat long long long","fox","dog","owl"]),
             dict(task_id="b", question="none", docs=["cat","cat cat","ape","fish"])]
    _, rows, _ = retrieve(tasks,tmp_path,2)
    assert rows[0]["B"] == [0] and 0 not in rows[0]["C"][:2]
    assert not rows[1]["C"]
