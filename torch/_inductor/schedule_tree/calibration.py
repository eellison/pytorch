"""The arbiter's band from the ledger (agent_space/ledger/fit_band.py,
BAND_PROPOSAL.md): written by the daily batch; valid while cost.MODEL_FINGERPRINT
equals `fingerprint`."""

CALIBRATION = {
    "audit_fraction": 0.05,
    "date": "2026-12-05",
    "families": {
        "argmax_value_online_softmax_reduce": {"band": 0.1937, "n": 3},
        "online_softmax_reduce": {"band": 0.3046, "n": 5},
        "pointwise": {"band": 0.5572, "n": 15},
        "sum_chain": {"band": 0.3347, "n": 12},
        "sum_one": {"band": 0.2446, "n": 28},
        "var_mean": {"band": 0.6748, "n": 14},
    },
    "fingerprint": "707c641546e2",
    "global": 0.3792,
    "ledgers": ["out_6cf2bd19eeed"],
    "min_family_n": 20,
    "n_rows": 77,
    "n_wrong": 11,
    "quantile": 0.6,
    "tree": "6cf2bd19eeed",
}
