"""How much does the ML sleeve's Sharpe move when prices barely change?

Multiplies every close by 1 + noise with a standard deviation of 1e-6, far below a
cent, and reruns the walk-forward. The spread across seeds is how much of the
headline number is numerical luck. Aborts on synthetic data.

Usage:  python scripts/ml_sensitivity.py [number_of_seeds]     (about 2 minutes each)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from quant_system.config import default_config
from quant_system.data.loader import load_price_data
from quant_system.data.universe import universe, FACTOR_ETFS
from quant_system.research import research_universe, sleeve_makers
from quant_system.backtest.walk_forward import walk_forward
from quant_system.regime.detector import detect_regime
from quant_system.performance.analytics import compute_metrics

NOISE = 1e-6


def ml_sharpe(seed: int) -> float:
    """Seed 0 is the unperturbed run."""
    cfg = default_config()
    pdat = load_price_data(research_universe(), cfg.start, cfg.end,
                           cache_dir=cfg.cache_dir, allow_synthetic_fallback=False)
    if seed:
        rng = np.random.default_rng(seed)
        pdat.close = pdat.close * (1 + NOISE * rng.normal(size=pdat.close.shape))
    regime = detect_regime(pdat, cfg.regime, seed=cfg.random_seed,
                           benchmark=FACTOR_ETFS["market"])
    make = sleeve_makers(cfg, regime.causal_labels)["ml"]
    wf = walk_forward(pdat.subset(universe("largecaps")), make,
                      cfg.walk_forward, cfg.cost, verbose=False)
    return compute_metrics(wf.returns)["sharpe"]


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    print(f"unperturbed Sharpe {ml_sharpe(0):+.2f}", flush=True)
    values = []
    for seed in range(1, n + 1):
        values.append(ml_sharpe(seed))
        print(f"seed {seed:2d}     Sharpe {values[-1]:+.2f}", flush=True)
    print(f"range {min(values):+.2f} to {max(values):+.2f}, median {np.median(values):+.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
