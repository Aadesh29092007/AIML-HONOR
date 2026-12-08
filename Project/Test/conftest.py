import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages" / "sla_audit" / "src"))
warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def small_world():
    """A tiny simulated world shared by the tests (2 days, small hubs)."""
    import pandas as pd

    from lastmile.config import SimConfig
    from lastmile.feeds import make_traffic_feed, make_weather_feed
    from lastmile.simulator import FleetSimulator
    from lastmile.wrangling import build_model_frame

    cfg = SimConfig(n_days=3, orders_per_hub_per_day=60, riders_per_hub=6, seed=7)
    traffic, weather = make_traffic_feed(cfg), make_weather_feed(cfg)
    sim = FleetSimulator(cfg, traffic, weather)
    deliveries, pings = sim.run()
    hubs = pd.DataFrame({"hub_id": [h.hub_id for h in sim.hubs], "n_riders": [len(h.riders) for h in sim.hubs]})
    mf = build_model_frame(deliveries, traffic, weather, hubs, cfg)
    return {"cfg": cfg, "traffic": traffic, "weather": weather, "sim": sim,
            "deliveries": deliveries, "pings": pings, "mf": mf}
