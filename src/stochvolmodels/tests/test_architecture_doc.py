"""Keep the architecture guide consistent with the executable import policy."""

from pathlib import Path

import pytest

from stochvolmodels import architecture as policy

PACKAGE = Path(policy.__file__).resolve().parent
pytestmark = [
    pytest.mark.repository_only,
    pytest.mark.skipif(PACKAGE.parent.name != "src", reason="guide is absent from the wheel"),
]


def _names(cell):
    """Read comma-separated code spans, with an em dash denoting an empty cell."""
    return set() if cell == "—" else {name.strip().strip("`") for name in cell.split(",")}


def test_architecture_tables_match_policy():
    """Compare every layer, dependency and facade permission in both directions."""
    guide = PACKAGE.parents[1] / "docs" / "architecture.md"
    layers = {}
    facade = {}
    for line in guide.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        key, *cells = (cell.strip() for cell in line.strip("|").split("|"))
        name = key.strip("`")
        if len(cells) == 1:
            assert name not in facade
            facade[name] = cells[0].strip("`")
        else:
            assert name not in layers
            responsibility, internal, external = cells
            assert responsibility
            layers[name] = (_names(internal), _names(external))
    assert layers == {
        layer: (set(policy.ALLOWED_EDGES[layer]), set(policy.EXTERNAL_ALLOWANCES[layer]))
        for layer in policy.LAYERS
    }
    assert facade == policy.FACADE_EXCEPTIONS
