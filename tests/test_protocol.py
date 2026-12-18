"""Packet format, sequence counting and axis remapping, checked without hardware."""
import json
import math

import pytest

import pencilproto as pp


def test_packet_round_trip_matches_firmware_units():
    pkt = pp.encode_packet(7, (8197, -8197, 0), (5714, 0, -5714), pen=True, still=False, button=True, mic_steps=19)
    assert len(pkt) == 16 and pkt[0] == 0xA5 and pkt[1] == 7
    s = pp.decode_packet(pkt)
    assert s.seq == 7
    assert s.acc[0] == pytest.approx(8197 * 0.122e-3 * 9.80665)  # about 1 g
    assert s.acc[0] == pytest.approx(9.80665, rel=1e-3)
    assert s.acc[1] == pytest.approx(-s.acc[0])
    assert s.gyr[0] == pytest.approx(math.radians(100), rel=1e-3)  # 5714 counts = 100 dps
    assert (s.pen, s.still, s.button) == (1, 0, 1)
    assert s.mic_db == 9.5


def test_take_packets_skips_junk_and_keeps_partial_tail():
    a = pp.encode_packet(1, (1, 2, 3), (4, 5, 6))
    b = pp.encode_packet(2, (7, 8, 9), (10, 11, 12))
    buf = bytearray(b"\x00\x13" + a + b[:5])
    out = pp.take_packets(buf)
    assert [s.seq for s in out] == [1]
    assert bytes(buf) == b[:5]
    buf.extend(b[5:])
    assert [s.seq for s in pp.take_packets(buf)] == [2]
    assert not buf


def test_seq_tracker_counts_losses_across_the_wrap():
    t = pp.SeqTracker()
    seen = [t.update(s) for s in (253, 254, 255, 0, 3, 4)]
    assert seen == [(0, 0), (1, 0), (2, 0), (3, 0), (6, 2), (7, 0)]
    assert t.lost == 2


def test_seq_tracker_long_gap_within_one_wrap():
    t = pp.SeqTracker()
    t.update(10)
    assert t.update(9) == (255, 254)  # 254 missing samples, not a negative jump


@pytest.mark.parametrize(
    "reading",
    [(0, 0, 9.8), (0, 0, -9.8), (9.8, 0, 0), (-9.8, 0.2, 0.1), (0.3, 9.7, -0.4), (0, -9.8, 0)],
)
def test_axis_map_puts_gravity_on_plus_z(reading):
    m = pp.axis_map_from_still(reading)
    assert pp.det3(m) == 1  # a rotation, not a mirror
    x, y, z = pp.apply_axis_map(m, reading)
    assert z == pytest.approx(max(abs(v) for v in reading))
    assert z > 0


def test_axis_map_rejects_a_tilted_pencil():
    with pytest.raises(ValueError):
        pp.axis_map_from_still((6.9, 6.9, 0))


def test_axis_map_file_round_trip(tmp_path):
    m = pp.axis_map_from_still((0, -9.8, 0))
    f = tmp_path / "axes.json"
    pp.save_axis_map(f, m, (0, -9.8, 0))
    assert pp.load_axis_map(f) == m
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}))
    with pytest.raises(ValueError):
        pp.load_axis_map(bad)


def test_recorder_rows_and_gap_rows_line_up():
    record = pytest.importorskip("record")
    s = pp.decode_packet(pp.encode_packet(5, (0, 0, 8197), (0, 0, 0)))
    row = record.sample_row(12, s, 1000.0, "A", pp.IDENTITY)
    assert len(row) == len(record.HEADER)
    assert row[0] == "0.12" and row[2] == 5 and row[-1] == "A"
    gaps = record.gap_rows(10, 2, "A")
    assert [g[0] for g in gaps] == ["0.10", "0.11"]
    assert all(len(g) == len(record.HEADER) and g[-1] == "A" and g[3] == "" for g in gaps)
