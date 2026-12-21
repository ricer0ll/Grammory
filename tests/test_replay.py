import pytest

from tools.llmcases import CASES, NotRecorded, Recorder, Replayer, load, save
from grammory.grammar import FACTS_GRAMMAR

RECORDINGS = load()


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_replay(case):
    """Runs every case against the recorded kobold responses. Cases with no recording (none made
    yet, or the prompt changed since) are skipped: record them with tools/promptcheck.py --record."""
    if not RECORDINGS:
        pytest.skip("no recordings yet; run python -m tools.promptcheck --record against a live kobold")
    try:
        got, problem = case.run(Replayer(RECORDINGS))
    except NotRecorded:
        pytest.skip("not recorded, or the prompt changed since recording")
    assert not problem, f"got {got}: {problem}"


def test_replayer_matches_recorder(tmp_path, monkeypatch):
    def live_generate(self, system, prompt, grammar, max_length=None):
        return '{"facts": ["bob is from Texas"]}'

    monkeypatch.setattr("grammory.kobold.KoboldClient.generate", live_generate)
    recorder = Recorder("http://unused")
    recorder.current_case = "x"
    assert recorder.generate("sys", "prompt", FACTS_GRAMMAR) == '{"facts": ["bob is from Texas"]}'

    path = tmp_path / "recordings.json"
    save(recorder.recordings, path)
    loaded = load(path)
    assert [r.case for r in loaded] == ["x"]

    replayer = Replayer(loaded)
    assert replayer.generate("sys", "prompt", FACTS_GRAMMAR) == '{"facts": ["bob is from Texas"]}'
    with pytest.raises(NotRecorded):
        replayer.generate("sys", "other prompt", FACTS_GRAMMAR)
    assert load(tmp_path / "missing.json") == []
