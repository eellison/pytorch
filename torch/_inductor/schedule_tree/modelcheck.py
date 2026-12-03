"""The cost model's inputs against the compiled kernel (plan 3o): for every
tree kernel of a compiled module, the winning autotune config, its launch
grid, registers and spills, beside the model's inputs for that candidate
(ShadowRecord.model: config, programs, allocated tile, warps, step bytes).
A mismatch is a wrong input of the decision, named.

    facts = compiled_facts(module, records)      # kernel name -> facts
    mismatches = compare(records, facts)         # [] when the model agrees
"""

from __future__ import annotations

import math
from typing import Any

from ..runtime.triton_heuristics import CachingAutotuner, GridExpr


def compiled_facts(module: Any, records: list[Any]) -> dict[str, dict[str, Any]]:
    """kernel name -> the winning launcher's config (blocks, warps, stages),
    its registers, spills and shared memory, and the launch grid at the
    record's extents (GridExpr on the autotuner's inductor_meta). The module
    must have run once (the autotuner picked its launcher)."""
    by_name = {r.kernel_name: r for r in records if r.kernel_name}
    out: dict[str, dict[str, Any]] = {}
    for name, obj in vars(module).items():
        if not isinstance(obj, CachingAutotuner) or name not in by_name:
            continue
        if not obj.launchers:
            out[name] = {"error": "not launched"}
            continue
        launcher = obj.launchers[0]
        cfg = launcher.config
        rec = by_name[name]
        numels = {}
        for d in rec.dims:
            prefix = d["name"]
            if not prefix.startswith("r"):
                numels[f"{prefix}numel"] = int(d["extent"])
        try:
            grid = GridExpr.from_meta(obj.inductor_meta, cfg).eval_slow(numels)
            programs = math.prod(int(g) for g in grid)
        except Exception as e:  # a grid the record's extents cannot evaluate
            grid, programs = None, None
            numels["error"] = repr(e)
        out[name] = {
            "config": {
                **{k: int(v) for k, v in cfg.kwargs.items()},
                "num_warps": int(cfg.num_warps),
            },
            "num_stages": int(cfg.num_stages),
            "grid": grid,
            "programs": programs,
            "n_regs": getattr(launcher, "n_regs", None),
            "n_spills": getattr(launcher, "n_spills", None),
            "shared": getattr(launcher, "shared", None),
            "numels": numels,
        }
    return out


def _same_config(model: dict[str, Any], compiled: dict[str, Any]) -> bool:
    """The model's candidate names the compiled config: every block the
    compiled config has, at its value, and the warps (num_stages is not a
    model input)."""
    for k, v in compiled.items():
        if k == "num_warps":
            if int(model.get("num_warps", 0)) != int(v):
                return False
        elif k.endswith("BLOCK") and int(model.get(k, -1)) != int(v):
            return False
    return True


def compare(records: list[Any], facts: dict[str, dict[str, Any]]) -> list[str]:
    """The mismatches between the model's inputs and the compiled kernels, as
    text: the winning config absent from the model's candidate list; the
    model's programs for that candidate against the launch grid; its warps
    against the config's; a spilling kernel the model's state guard passed
    (state under the register file) or a clean kernel it failed."""
    out = []
    for rec in records:
        f = facts.get(rec.kernel_name)
        if f is None or not rec.model:
            continue
        if "error" in f:
            out.append(f"{rec.kernel_name}: {f['error']}")
            continue
        cfg = f["config"]
        match = [m for m in rec.model if _same_config(m["config"], cfg)]
        if not match:
            out.append(
                f"{rec.kernel_name}: the winning config {cfg} is not among the model's"
                f" {[m['config'] for m in rec.model]}"
            )
            continue
        m = match[0]
        if f["programs"] is not None and m["programs"] != f["programs"]:
            out.append(
                f"{rec.kernel_name}: programs {m['programs']} (model) != {f['programs']}"
                f" (launch grid {f['grid']} at {f['numels']}) under {cfg}"
            )
        if m["realized_warps"] and m["realized_warps"] != cfg["num_warps"]:
            out.append(
                f"{rec.kernel_name}: warps {m['realized_warps']} (model) != {cfg['num_warps']}"
            )
        spills = f["n_spills"] or 0
        from . import cost

        regfile = cost.device_constants(
            __import__("torch").device("cuda")
        ).regfile_bytes
        if spills and m["state_bytes"] <= regfile:
            out.append(
                f"{rec.kernel_name}: {spills} spills, the model's state {m['state_bytes'] // 1024} KB"
                f" under the register file"
            )
    return out


__all__ = ["compare", "compiled_facts"]
