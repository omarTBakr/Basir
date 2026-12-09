"""The detector benchmark's scoring (docs/37): matching, false alarms, recall at a false-alarm budget, AP50."""

from __future__ import annotations

from pathlib import Path

import pytest

from basir.bench.detectors import nms
from basir.bench.scoring import Box, LabelledFrame, LabelSet, load_labels, pick_frames, save_labels, score


def labels() -> LabelSet:
    return LabelSet(
        ["cup", "book"],
        ["bicycle"],
        [
            LabelledFrame("a/1", Path("a/1.png"), [Box("cup", (0, 0, 10, 10)), Box("book", (20, 20, 40, 40))]),
            LabelledFrame("a/2", Path("a/2.png"), [Box("cup", (50, 50, 60, 60))]),
        ],
    )


def test_a_box_counts_once_for_the_right_word_and_absent_words_are_false_alarms() -> None:
    preds = {
        "a/1": [
            Box("cup", (1, 1, 10, 10), 0.9),  # hit
            Box("cup", (0, 0, 9, 9), 0.8),  # a second box on the same cup: a false alarm
            Box("book", (0, 0, 10, 10), 0.7),  # the wrong place: a false alarm
            Box("bicycle", (0, 0, 5, 5), 0.6),  # an absent word: a false alarm
            Box("lamp", (0, 0, 5, 5), 0.99),  # not labelled: ignored
        ],
        "a/2": [Box("cup", (50, 50, 60, 60), 0.5)],
    }
    s = score(labels(), preds)
    assert s.positives == 3 and s.hits == [True, False, False, False, True] and s.absent_alarms == [0.6]
    assert s.at(0.85) == (pytest.approx(1 / 3), 0.0)
    assert s.at(0.0) == (pytest.approx(2 / 3), 1.5)  # 3 false alarms over 2 frames
    assert s.recall_at_alarms(0.5) == (pytest.approx(1 / 3), 0.8)  # 1 alarm in 2 frames, at cut 0.8
    assert 0 < s.ap50() < 1


def test_a_perfect_detector_scores_one() -> None:
    perfect = {f.key: [Box(b.label, b.xyxy, 0.9) for b in f.boxes] for f in labels().frames}
    s = score(labels(), perfect)
    assert s.ap50() == pytest.approx(1.0) and s.recall_at_alarms(0.0)[0] == 1.0


def test_duplicates_of_one_word_are_suppressed_but_other_words_kept() -> None:
    boxes = [Box("cup", (0, 0, 10, 10), 0.9), Box("cup", (1, 1, 10, 10), 0.5), Box("mug", (0, 0, 10, 10), 0.4)]
    assert [b.score for b in nms(boxes)] == [0.9, 0.4]


def test_frames_are_spread_over_the_sequence_and_labels_round_trip(tmp_path: Path) -> None:
    paths = [tmp_path / f"{i}.png" for i in range(10)]  # unreadable: equal sharpness, the first of each stretch
    assert pick_frames(paths, 3) == [paths[0], paths[3], paths[6]]
    ls = labels()
    ls.frames = [LabelledFrame(f.key, tmp_path / f.path, f.boxes) for f in ls.frames]
    save_labels(tmp_path / "boxes.yaml", ls, tmp_path)
    back = load_labels(tmp_path / "boxes.yaml", tmp_path)
    assert back.words == ls.words and back.absent == ls.absent and back.frames[0].boxes == ls.frames[0].boxes


def test_best_f1_picks_the_cut_off_that_balances_hits_and_alarms() -> None:
    preds = {
        "a/1": [Box("cup", (0, 0, 10, 10), 0.9), Box("book", (20, 20, 40, 40), 0.8), Box("cup", (30, 0, 39, 9), 0.3)],
        "a/2": [Box("cup", (0, 0, 5, 5), 0.6)],
    }
    f1, cut = score(labels(), preds).best_f1()
    assert cut == 0.8 and f1 == pytest.approx(2 * 2 / (2 + 3))  # 2 hits kept, 3 labelled objects
