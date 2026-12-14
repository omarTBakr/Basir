"""Guided test walks (docs/40): scripts, marks and questions in the recording, scoring, the phone controls."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
import yaml

from basir.api.ask import question_record
from basir.ask.monitor import AskMonitor
from basir.guidance.walk_score import draft_labels, report_markdown, score_walk
from basir.ingest.recorder import SessionRecorder
from basir.ingest.walks import WALKS_DIR, Walk, clean_mark, find_walk, load_walks

PHONE = Path(__file__).resolve().parents[1] / "basir" / "api" / "phone"


def _until(ws: object, kind: str) -> dict:
    for _ in range(50):
        message = json.loads(ws.receive_text())  # type: ignore[attr-defined]
        if message.get("type") == kind or (kind == "error" and "error" in message):
            return message
    raise AssertionError(f"no {kind}")


# --- scripts ---------------------------------------------------------------------------------


def test_the_default_room_walk_loads() -> None:
    walk = find_walk("room_walk")
    assert walk is not None and walk.title_ar
    kinds = [s.kind for s in walk.steps]
    assert kinds[0] == "calibrate" and "ask" in kinds and "turn" in kinds and kinds[-1] == "follow"
    assert all(s.question_en and s.question_ar for s in walk.steps if s.kind == "ask")
    assert [w.name for w in load_walks()] == sorted(p.stem for p in WALKS_DIR.glob("*.yaml"))


def test_broken_walks_are_refused() -> None:
    step = {"id": "a", "kind": "ask", "say_en": "Ask", "say_ar": "اسأل", "object": "cup"}
    with pytest.raises(ValidationError, match="question_en"):
        Walk(name="w", title_en="W", title_ar="و", steps=[step])
    good = step | {"question_en": "Where is the cup?", "question_ar": "وين الكوباية؟"}
    with pytest.raises(ValidationError, match="unique"):
        Walk(name="w", title_en="W", title_ar="و", steps=[good, good])
    with pytest.raises(ValidationError, match="needs an object"):
        Walk(name="w", title_en="W", title_ar="و", steps=[{**good, "kind": "follow", "object": None}])


def test_marks_keep_only_known_fields() -> None:
    assert clean_mark({"step": "pan", "kind": "pan", "walk": "room_walk", "index": 1, "evil": "x"}) == {
        "step": "pan",
        "kind": "pan",
        "walk": "room_walk",
        "index": 1,
    }
    assert clean_mark({"step": "../x", "kind": "pan"}) is None
    assert clean_mark({"step": "pan", "kind": "dance"}) is None
    assert len(clean_mark({"step": "a", "kind": "ask", "question": "q" * 999})["question"]) == 200  # type: ignore[index]


# --- the recording ---------------------------------------------------------------------------


def test_marks_questions_and_the_walk_go_into_the_recording(tmp_path: Path) -> None:
    recorder = SessionRecorder(tmp_path, "realme-c75", walk="room_walk")
    recorder.mark({"step": "pan", "kind": "pan"})
    recorder.question({"question": "وين الكرسي؟", "tools": []})
    status = recorder.close()
    assert status["walk"] == "room_walk"
    marks = (recorder.root / "marks.jsonl").read_text(encoding="utf-8").splitlines()
    questions = (recorder.root / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(marks[0])["step"] == "pan" and "t_wall" in json.loads(marks[0])
    assert json.loads(questions[0])["question"] == "وين الكرسي؟"
    assert json.loads((recorder.root / "session.json").read_text())["walk"] == "room_walk"


def test_resuming_a_walk_recording_keeps_the_walk(tmp_path: Path) -> None:
    first = SessionRecorder(tmp_path, "realme-c75", walk="room_walk")
    first.close()
    again = SessionRecorder(tmp_path, "realme-c75", session_id=first.session_id)  # the phone reconnected
    assert again.resumed and again.close()["walk"] == "room_walk"


def test_walks_and_marks_over_the_stream(client: TestClient) -> None:
    with client.websocket_connect("/ws/stream/walk-a") as ws:
        ws.send_text(json.dumps({"type": "walks"}))
        walks = _until(ws, "walks")["walks"]
        assert "room_walk" in [w["name"] for w in walks]
        ws.send_text(json.dumps({"type": "mark", "step": "pan", "kind": "pan"}))
        assert _until(ws, "marked") == {"type": "marked", "step": "pan", "recording": False}
        ws.send_text(json.dumps({"type": "record", "on": True, "walk": "../etc"}))
        assert "unknown walk" in _until(ws, "recording")["error"]
        ws.send_text(json.dumps({"type": "record", "on": True, "walk": "room_walk"}))
        started = _until(ws, "recording")
        assert started["on"] and started["walk"] == "room_walk"
        ws.send_text(json.dumps({"type": "mark", "step": "pan", "kind": "pan", "index": 1}))
        assert _until(ws, "marked")["recording"] is True
        ws.send_text(json.dumps({"type": "mark", "kind": "pan"}))
        assert "step" in _until(ws, "error")["error"]
        ws.send_text(json.dumps({"type": "record", "on": False}))
        folder = Path(_until(ws, "recording")["folder"])
    marks = [json.loads(x) for x in (folder / "marks.jsonl").read_text().splitlines()]
    assert [m["step"] for m in marks] == ["pan"] and marks[0]["index"] == 1


def test_a_finished_turn_reaches_the_recording_without_pictures() -> None:
    monitor = AskMonitor()
    conversation = monitor.open("realme-c75", "phone")
    got: list[dict] = []
    conversation.on_turn_finished = lambda turn: got.append(question_record(turn))
    conversation.record("turn_start", text="Where is the chair?", lang="en", source="voice")
    sighting = {"directions": "2 m ahead", "position": [1.0, 0.0, 2.0], "rough": False, "image": "big", "box": [1, 2]}
    result = {"phrase": "chair", "phrase_en": "chair", "status": "found", "sightings": [sighting]}
    conversation.record("tool", name="find_object", arguments={"phrase": "chair"}, result=result)
    conversation.record("turn_end", answer="It is 2 m ahead.")
    assert len(got) == 1
    record = got[0]
    assert record["question"] == "Where is the chair?" and record["status"] == "done"
    best = record["tools"][0]["result"]["best"]
    assert best["directions"] == "2 m ahead" and "image" not in best
    assert "sightings" not in record["tools"][0]["result"]


def test_a_broken_recording_hook_never_breaks_the_conversation() -> None:
    conversation = AskMonitor().open("realme-c75", "phone")

    def boom(turn: object) -> None:
        raise OSError("drive gone")

    conversation.on_turn_finished = boom
    conversation.record("turn_start", text="hi", lang="en")
    conversation.record("turn_end", answer="hello")
    assert conversation.detail()["turn_list"][0]["status"] == "done"


# --- scoring ---------------------------------------------------------------------------------


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _found(question: str, phrase: str, status: str = "found", at: float = 0.0) -> dict:
    best = {"directions": "1 m to your right", "position": [1, 0, 0], "rough": False}
    return {
        "started_at": at,
        "question": question,
        "total_s": 2.0,
        "tools": [
            {"name": "find_object", "result": {"phrase": phrase, "phrase_en": phrase, "status": status, "best": best}}
        ],
    }


def _recorded_walk(root: Path) -> Walk:
    walk = find_walk("room_walk")
    assert walk is not None
    t = 1000.0
    marks = [{"t_wall": t, "step": "calibrate", "kind": "calibrate"}]
    for i, step in enumerate(walk.steps[1:], start=1):
        marks.append({"t_wall": t + 10 * i, "step": step.id, "kind": step.kind})
    marks.append({"t_wall": t + 10 * len(walk.steps), "step": "end", "kind": "end"})
    _write(root / "marks.jsonl", marks)
    at = {s.id: t + 10 * i + 1 for i, s in enumerate(walk.steps)}
    _write(
        root / "questions.jsonl",
        [
            _found("Where is my water bottle?", "water bottle", at=at["ask_bottle"]),
            _found("Where is the chair?", "chair", status="not_found", at=at["ask_chair"]),
            _found("Where is the laptop?", "laptop", at=at["ask_laptop"]),
            _found("Where is my water bottle?", "bottle", at=at["ask_bottle_again"]),
            _found("Where is my water bottle?", "water bottle", at=at["follow_bottle"]),
        ],
    )
    f = at["follow_bottle"]
    check = {"error_deg": 3.0, "arrow_ok": True, "wrong_side": False, "source": "camera"}
    _write(
        root / "guide.jsonl",
        [
            {"type": "guide", "phrase": "water bottle", "wall": f + 0.5, "arrow": "forward"},
            {"type": "guide_check", "phrase": "water bottle", "wall": f + 1.0, "check": check},
            {"type": "guide_check", "phrase": "water bottle", "wall": f + 2.0, "check": check | {"error_deg": 6.0}},
            {"type": "guide_found", "phrase": "water bottle", "wall": f + 4.0},
            {"type": "guide_done", "phrase": "water bottle", "wall": f + 5.0},
        ],
    )
    return walk


def test_a_recorded_walk_is_scored_step_by_step(tmp_path: Path) -> None:
    walk = _recorded_walk(tmp_path)
    scored = score_walk(tmp_path, walk)
    rows = {r["step"]: r for r in scored["steps"]}
    assert all(r["reached"] for r in rows.values())
    assert rows["ask_bottle"]["found"] and rows["ask_bottle"]["answer_s"] == 2.0
    assert rows["ask_chair"]["right_object"] and not rows["ask_chair"]["found"]
    assert rows["ask_bottle_again"]["found"]  # "bottle" is the water bottle
    assert rows["follow_bottle"]["found"] and rows["follow_bottle"]["seconds_to_found"] == 3.5
    o = scored["overall"]
    assert (o["ask_steps"], o["ask_found"], o["follow_found"]) == (4, 3, 1)
    assert o["heading"]["checks"] == 2 and o["heading_gate"] is True  # median 4.5°, 95 % 5.85°
    labels = draft_labels(scored)
    assert [x["step"] for x in labels] == ["ask_bottle", "ask_chair", "ask_laptop", "ask_bottle_again"]
    assert all(x["correct"] is None for x in labels)
    assert "| ask_chair | ask | chair | yes | no |" in report_markdown(scored)


def test_steps_not_reached_and_a_cut_short_line(tmp_path: Path) -> None:
    walk = find_walk("room_walk")
    assert walk is not None
    first = {"t_wall": 1.0, "step": "calibrate", "kind": "calibrate"}
    (tmp_path / "marks.jsonl").write_text(json.dumps(first) + "\n{bro")
    scored = score_walk(tmp_path, walk)
    assert scored["overall"]["reached"] == 1 and scored["overall"]["heading_gate"] is None
    assert "no camera checks" in report_markdown(scored)


def test_score_walk_script_writes_a_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.score_walk import main

    root = tmp_path / "phone_realme-c75_20261212-101500"
    root.mkdir()
    _recorded_walk(root)
    (root / "session.json").write_text(json.dumps({"walk": "room_walk"}))
    out = tmp_path / "report"
    assert main([str(root), "--out", str(out)]) == 0
    assert "Ask steps found: 3 / 4" in (out / "report.md").read_text()
    assert len(yaml.safe_load((out / "labels.yaml").read_text())) == 4
    assert json.loads((out / "scored.json").read_text())["walk"] == "room_walk"
    assert "PASS" in capsys.readouterr().out


def test_latest_walk_picks_the_newest_recording_with_marks(tmp_path: Path) -> None:
    from scripts.score_walk import latest_walk

    for stamp, marked in (("20261212-090000", True), ("20261212-100000", True), ("20261212-110000", False)):
        folder = tmp_path / f"phone_realme-c75_{stamp}"
        folder.mkdir()
        (folder / "marks.jsonl").write_text('{"step": "pan"}\n' if marked else "")
    assert latest_walk(tmp_path, "realme-c75").name.endswith("100000")  # type: ignore[union-attr]
    assert latest_walk(tmp_path, "nobody") is None


# --- the phone page --------------------------------------------------------------------------


def test_the_phone_page_has_the_walk_card_and_cue_settings() -> None:
    html = (PHONE / "index.html").read_text()
    for el in ("walk-card", "walk-next", "walk-stop", "walk-pick", "walk-start", "cue-sound", "cue-vibe", "cue-try"):
        assert f'id="{el}"' in html
    assert '<script type="module" src="/phone/walk.js"></script>' in html
    walk = (PHONE / "walk.js").read_text()
    assert 'type: "mark"' in walk and 'type: "walks"' in walk and "walk: chosen.name" in walk
    assert "basir-walk-speaking" in walk and "innerHTML" not in walk
    ask = (PHONE / "ask.js").read_text()
    assert "cues.update(shown, heading.distance_m)" in ask and "cues.mute(next)" in ask and "cues.found()" in ask
    assert "micMuted || walkSpeaking" in ask  # a spoken step is never taken for a question
    phone = (PHONE / "phone.js").read_text()
    assert "window.BasirStream" in phone and "basir-stream-message" in phone
    strings = (PHONE / "strings.js").read_text()
    for key in ("cue-help", "walk-done", "walk-stream"):  # both languages
        assert strings.count(f'"{key}":') == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_cues_turn_the_angle_into_pitch_side_and_buzz() -> None:
    script = f"""
import {{ cueFor, PATTERNS }} from {json.dumps((PHONE / "cues.js").as_uri())};
const out = {{}};
for (const d of [0, 8, -8, 30, -30, 90, -90, 150, -170, 200, 370]) out[d] = cueFor(d, 2);
out.near = cueFor(90, 0.3); out.far = cueFor(90, 10);
console.log(JSON.stringify({{ out, PATTERNS }}));
"""
    run = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    data = json.loads(run.stdout)
    out, patterns = data["out"], data["PATTERNS"]
    assert out["0"]["onTrack"] and out["8"]["onTrack"] and out["-8"]["onTrack"] and out["0"]["vibe"] == "track"
    assert out["30"]["vibe"] == "right" and out["-30"]["vibe"] == "left"
    assert out["150"]["vibe"] == "behind" and out["-170"]["vibe"] == "behind"
    assert out["90"]["pan"] == pytest.approx(1) and out["-90"]["pan"] == pytest.approx(-1)
    assert out["30"]["freq"] > out["90"]["freq"] > out["150"]["freq"]  # higher = more ahead
    assert out["200"]["deg"] == pytest.approx(-160) and out["370"]["deg"] == pytest.approx(10)
    assert out["near"]["every"] < out["far"]["every"]  # faster pulses when close
    assert out["150"]["vibeEvery"] < out["30"]["vibeEvery"]  # buzz more often the further off
    assert patterns["right"] != patterns["left"] and len(patterns["behind"]) == 5
