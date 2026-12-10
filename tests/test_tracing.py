from dossier.tracing import Tracer, load_trace


def test_events_are_sequenced_and_filterable():
    tracer = Tracer()
    tracer.emit("a", x=1)
    tracer.emit("b")
    tracer.emit("a", x=2)
    assert [e.seq for e in tracer.events] == [1, 2, 3]
    assert [e.data["x"] for e in tracer.of_type("a")] == [1, 2]


def test_events_are_written_incrementally_and_reloadable(tmp_path):
    path = tmp_path / "t" / "trace.jsonl"
    tracer = Tracer(path)
    tracer.emit("run_start", question="q")
    # Readable before close: a crash must not lose the trail.
    assert load_trace(path)[0]["question"] == "q"
    tracer.close()


def test_torn_last_line_is_ignored(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text('{"seq": 1, "type": "a"}\n{"seq": 2, "ty')
    assert len(load_trace(path)) == 1


def test_listeners_receive_events():
    seen = []
    tracer = Tracer(listeners=[lambda e: seen.append(e.type)])
    tracer.emit("x")
    assert seen == ["x"]


def test_concurrent_emits_keep_unique_ordered_sequence_numbers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    tracer = Tracer(tmp_path / "trace.jsonl")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: tracer.emit("tick", i=i), range(400)))
    tracer.close()
    seqs = [e["seq"] for e in load_trace(tmp_path / "trace.jsonl")]
    assert seqs == list(range(1, 401))
