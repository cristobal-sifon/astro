import numpy as np
import pytest
from matplotlib.figure import Figure

from astro.catalog import SourceCatalog


@pytest.mark.parametrize(
    "mask, indices",
    [
        (None, [0, 1, 2]),
        (np.array([True, False, True]), [0, 2]),
        (np.array([False, False, False]), []),
    ],
)
def test_plot_selects_matching_ellipses_and_names(mask, indices):
    catalog = SourceCatalog(
        {
            "name": ["A", "B", "C"],
            "X_IMAGE": [10, 20, 30],
            "Y_IMAGE": [40, 50, 60],
            "A_IMAGE": [2, 2, 2],
            "B_IMAGE": [1, 1, 1],
            "THETA_IMAGE": [0, 0, 0],
        }
    )
    ax = Figure().subplots()
    assert catalog.plot(ax=ax, frame="image", names="name", mask=mask) is ax

    paths = ax.collections[0].get_paths()
    assert len(paths) == len(ax.texts) == len(indices)
    for i, path, label in zip(indices, paths, ax.texts):
        xy = (catalog["X_IMAGE"][i], catalog["Y_IMAGE"][i])
        bounds = path.get_extents()
        np.testing.assert_allclose((bounds.min + bounds.max) / 2, xy)
        assert label.xy == xy
        assert label.get_text() == catalog["name"][i]
    assert len(catalog) == 3
