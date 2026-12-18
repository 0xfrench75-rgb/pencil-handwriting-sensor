"""The report step must work on a fresh clone, before anyone has done the manual blind read."""
import base64
import json

import build_report

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
KEYS = ["main", "sensor_at_tip", "no_roll_alignment", "train_users_5", "no_roll_alignment_users_5",
        "no_pen_channel", "noise_x3", "noise_x10", "train_users_2", "train_users_10"]


def fake_outputs(folder):
    (folder / "results.gen.json").write_text(json.dumps({k: {"acc": 0.9} for k in KEYS}))
    key = [{"panel": i + 1, "letter": "A", "writer": 0, "err": e} for i, e in enumerate([0.1, 0.2, 0.3, 0.5])]
    (folder / "vision_key.gen.json").write_text(json.dumps(key))
    for name in ("fig_physics.png", "fig_accuracy.png", "fig_confusion.png", "vision_blind.png"):
        (folder / name).write_bytes(PNG)


def test_report_builds_without_a_blind_read(tmp_path, monkeypatch):
    fake_outputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    build_report.main(".")
    html = (tmp_path / "report.html").read_text()
    assert "0.25×" in html  # median of the key's errors, not a hard-coded number
    assert "not recorded yet" in html


def test_report_uses_the_blind_read_when_present(tmp_path, monkeypatch):
    fake_outputs(tmp_path)
    (tmp_path / "vision_result.gen.json").write_text(json.dumps({"correct": 40, "total": 52, "wrong": ["#3 B/P"]}))
    monkeypatch.chdir(tmp_path)
    build_report.main(".")
    html = (tmp_path / "report.html").read_text()
    assert "40/52" in html and "#3 B/P" in html


def test_example_blind_read_file_has_the_fields_the_report_reads():
    import os

    path = os.path.join(os.path.dirname(build_report.__file__), "vision_result.example.json")
    with open(path) as f:
        v = json.load(f)
    assert {"correct", "total", "wrong"} <= set(v)
