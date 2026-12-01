import numpy as np
import pytest

from src.data import dataset_class
from src.data.appliances import AppliancesDataset


@pytest.mark.parametrize(("fold", "bounds"), [
    (0, (0, 91, 111, 131)),
    (1, (20, 111, 131, 152)),
    (2, (40, 131, 152, 172)),
])
def test_appliances_periods_and_scoring_rows(fold, bounds):
    reader = dataset_class("appliances_backtest")
    row_ids = np.random.default_rng(42).permutation(203)
    # A missing ten-minute reading interrupts the first test block.
    dates = np.datetime64("2016-01-01") + (row_ids + (row_ids >= 120)) * np.timedelta64(10, "m")
    start, val, test, stop = bounds
    periods = reader.period_indices(dates, fold)
    for name, first, last in (("train", start, val), ("val", val, test), ("test", test, stop)):
        np.testing.assert_array_equal(row_ids[periods[name]], np.arange(first, last))

    eligible = [row for row in range(test + 5, stop) if not row - 5 < 120 <= row]
    data = reader._from_arrays(row_ids[:, None], row_ids, dates, fold)
    np.testing.assert_allclose(data.inverse_target(data.test.tensors[1]), eligible, atol=1e-5)
    assert data._target_mean == np.arange(start, val).mean()
    assert data.test.tensors[0].ndim == 2
    assert reader.input_protocol != AppliancesDataset.input_protocol
