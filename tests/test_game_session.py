import json
from types import SimpleNamespace

import pytest

from paxini_grip.blind_classifier import EvaluationSessionTracker
from paxini_grip.game_session import GameSession, GloveZero


@pytest.fixture
def game(tmp_path):
    return GameSession(tmp_path, ["fresh_soft_bun", "water_bottle"], EvaluationSessionTracker())


def play(game):
    assert game.act("start" if not game.round else "next") == "start"
    assert not game.accepts(0, True)
    assert not game.accepts(.2, False)
    assert game.accepts(.5, False)


def reveal(game):
    play(game)
    pred = SimpleNamespace(predicted_class=game.classes[0], confidence=.8, is_ood=False)
    game.reveal(pred, "exp", 3, 6., False, False)
    assert not game.accepts(1, True)


def test_gate_and_switch(game):
    assert not game.accepts(0, True)
    play(game)
    game.act("pause")
    assert not game.accepts(2, True)
    game.act("resume")
    assert not game.accepts(3, True)
    assert not game.accepts(4, False, True)
    assert game.phase == "paused"
    assert game.act("dev") == "switch"
    assert game.dev
    assert game.act("game") == "switch"
    assert game.phase == "ready"
    assert game.records[0]["status"] == "incomplete"
    assert not game.tracker.records


def test_feedback_and_stop(game):
    reveal(game)
    game.act("yes")
    game.act("yes")
    reveal(game)
    game.act("no")
    game.act("pick_1")
    assert len(game.records) == 1
    game.act("submit")
    reveal(game)
    game.act("skip")
    assert game.act("stop") == "quit"
    saved = json.loads(game.path.read_text())
    assert saved["stopped"]
    assert [r["status"] for r in saved["rounds"]] == ["scored", "scored", "skipped"]
    assert [r["correct"] for r in game.tracker.records] == [True, False]


def test_failed_save(game, monkeypatch):
    reveal(game)
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError("disk full")
        patch.setattr(game, "_write", fail)
        assert game.act("yes") == "error"
        assert not game.tracker.records
        assert game.phase == "result"
    game.act("yes")
    assert len(game.tracker.records) == 1


def test_zero_and_retry(game):
    play(game)
    game.touch_count = 2
    game.act("zero")
    assert not game.accepts(4, True)
    game.act("cancel")
    assert game.phase == "arming" and game.touch_count == 2


def test_zero_offset_and_movement():
    zero = GloveZero()
    def sample(z):
        return ((0., 0., z), [(1, 2, 4)] * 85)
    for i in range(21):
        result = zero.sample(i/20, {"Thumb": sample(2.6)})
    assert result == "OK"
    force, points = zero.apply("Thumb", *sample(2.6))
    assert force[2] == 0 and points[0] == [0, 0, 0]
    for i in range(21):
        result = zero.sample(i/20, {"Thumb": sample(1. + i/10)})
    assert "moved" in result
    assert zero.apply("Thumb", *sample(3.6))[0][2] == pytest.approx(1.)
