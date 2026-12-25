import pandas as pd
import pytest

from src import config, data, monitor


def sample():
    row = {c: "No" for c in config.CATEGORICAL}
    row.update(customerID="A1", tenure=0, MonthlyCharges=50.0,
               TotalCharges=" ", SeniorCitizen=0, Churn="Yes")
    return pd.DataFrame([row])


def test_clean_fixes_blank_total_charges():
    out = data.clean(sample())
    assert out.loc[0, "TotalCharges"] == 0
    assert out.loc[0, "Churn"] == 1


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        data.validate(sample().drop(columns="tenure"))


def test_validate_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        data.validate(pd.concat([sample(), sample()]))


def test_psi_detects_change():
    old = pd.Series(range(1000))
    assert monitor.psi(old, old) < 0.01
    assert monitor.psi(old, old + 500) > config.DRIFT_LIMIT

