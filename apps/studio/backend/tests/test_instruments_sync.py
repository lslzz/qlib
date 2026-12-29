import numpy as np

from app.services.production.instruments_sync import sync_instrument_ends

CAL = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]


def _provider(tmp_path, closes, lists):
    root = tmp_path / "cn"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n".join(CAL) + "\n")
    (root / "instruments").mkdir()
    for name, rows in lists.items():
        (root / "instruments" / name).write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in rows))
    for c, v in closes.items():
        d = root / "features" / c.lower()
        d.mkdir(parents=True)
        np.array([0.0, *v], dtype="<f4").tofile(d / "close.day.bin")
    return {"paths": {"provider_uri": str(root), "state_dir": str(tmp_path / "state")}}, root


def _ends(root, name):
    return {ln.split()[0]: ln.split()[2] for ln in (root / "instruments" / name).read_text().splitlines()}


def test_removed_index_members_stay_removed(tmp_path):
    full = [1.0] * 5
    cfg, root = _provider(tmp_path, {"SH600000": full, "SH600001": full, "SH600002": [1, 1, 1, 1, np.nan]}, {
        "csi300.txt": [("SH600000", CAL[0], CAL[3]), ("SH600001", CAL[0], CAL[1]), ("SH600002", CAL[0], CAL[3])],
        "csi500.txt": [("SH600000", CAL[0], CAL[4]), ("SH600001", CAL[0], CAL[2])],
    })
    out = sync_instrument_ends(cfg)
    assert _ends(root, "csi300.txt") == {"SH600000": CAL[4], "SH600001": CAL[1], "SH600002": CAL[4]}
    assert _ends(root, "csi500.txt")["SH600001"] == CAL[2]
    assert out["membership_carried_forward_from"] == {"csi300.txt": CAL[3]}


def test_index_needs_later_trading_evidence(tmp_path):
    cfg, root = _provider(tmp_path, {"SH600000": [1, 1, 1, 1, np.nan]},
                          {"csi300.txt": [("SH600000", CAL[0], CAL[3])]})
    out = sync_instrument_ends(cfg)
    assert _ends(root, "csi300.txt")["SH600000"] == CAL[3]
    assert out["unchanged_without_new_close"] == {"csi300.txt": 1}


def test_all_list_follows_observed_close(tmp_path):
    cfg, root = _provider(tmp_path, {"SH600000": [1, 1, 1, 1, np.nan]},
                          {"all.txt": [("SH600000", CAL[0], CAL[2])]})
    sync_instrument_ends(cfg)
    assert _ends(root, "all.txt")["SH600000"] == CAL[3]
