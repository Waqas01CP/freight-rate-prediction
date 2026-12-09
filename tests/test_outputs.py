"""The submitted files: checked against the rules score.py applies, plus a few more."""

import pandas as pd
import pytest

from freight_rates import config

pytestmark = pytest.mark.skipif(not config.PREDICTIONS_CSV.exists(), reason="run run_pipeline.py first")


def test_validation_predictions_cover_every_load_once_and_are_positive():
    pred = pd.read_csv(config.PREDICTIONS_CSV)
    template = pd.read_csv(config.TEMPLATE_CSV)
    assert list(pred.columns) == ["load_id", "predicted_rate"]
    assert pred["load_id"].tolist() == template["load_id"].tolist()
    assert len(pred) == 12_000
    assert pred["predicted_rate"].notna().all()
    assert (pred["predicted_rate"] > 0).all()


def test_december_file_keeps_its_columns_and_fixed_inputs():
    dec = pd.read_csv(config.DECEMBER_CSV)
    assert list(dec.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert len(dec) == 31
    assert (dec["pickup"] == "Lexington").all() and (dec["delivery"] == "Fort Wayne").all()
    assert (dec["distance"] == 360).all() and (dec["weight"] == 32000).all()
    assert (dec["predicted_rate"] > 0).all()
