"""Small real downloads. Run with ``pytest -m network``."""
import pandas as pd
import pytest

import pyrocb

pytestmark = pytest.mark.network
BOX = (-122.0, 40.0, -119.0, 42.0)


@pytest.mark.parametrize("name", ["gfs", "rrfs"])
def test_model_to_pft(name):
    pytest.importorskip("cfgrib")
    run = pd.Timestamp.now("UTC").tz_localize(None).floor("6h") - pd.Timedelta("24h")
    ds = pyrocb.open_client(name).fetch(run, 0, bbox=BOX, coarsen=4 if name == "rrfs" else 1)
    assert pyrocb.pft_grid(ds, elevation=1200.0, workers=1).pft.notnull().any()


def test_nam_historical_fields():
    pytest.importorskip("cfgrib")
    ds = pyrocb.open_client("gfs_historical").fetch(pd.Timestamp("2014-07-14 18:00"), 0, bbox=BOX)
    assert ds.sizes["level"] >= 20
