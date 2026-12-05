"""The arbiter's band from the ledger (agent_space/ledger/fit_band.py,
BAND_PROPOSAL.md): written by the daily batch; valid while cost.MODEL_FINGERPRINT
equals `fingerprint`."""

CALIBRATION = {
    "audit_fraction": 0.05,
    "date": "2026-12-05",
    "families": {
        "argmax_value_online_softmax_reduce": {"band": 0.1729, "n": 3},
        "online_softmax_reduce": {"band": 0.3135, "n": 5},
        "pointwise": {"band": 0.5135, "n": 17},
        "sum_chain": {"band": 0.3407, "n": 9},
        "sum_one": {"band": 0.2368, "n": 25},
        "var_mean": {"band": 0.7152, "n": 14},
    },
    "fingerprint": "1caeadd6641b",
    "global": 0.4068,
    "ledgers": ["out_12306918dce6"],
    "min_family_n": 20,
    "n_rows": 73,
    "n_wrong": 14,
    "quantile": 0.6,
    "tree": "12306918dce6",
}
