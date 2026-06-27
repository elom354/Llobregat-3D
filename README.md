# Llobregat 3D lithology uncertainty workflow

This repository contains a reproducible Python workflow for a borehole-based
3D lithology case study in the Llobregat River Delta. The pipeline downloads the
public borehole table from `dcabezas98/stratigraphic-3D-modelling`, standardizes
the lithology labels, trains anisotropic distance-weighted KNN models, estimates
ensemble uncertainty, computes an Evidence-Aware Virtual Drilling Index (EVI),
and exports quantitative metrics, static figures, and interactive HTML views.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m geolith.pipeline --seed 42
pytest -q
```

Outputs are written to `outputs/`, including:

- `outputs/data_manifest.json`
- `outputs/data_quality_report.json`
- `outputs/metrics/metrics_long.csv`
- `outputs/figures/*.png`
- `outputs/interactive/3d_lithology_model.html`
- `outputs/interactive/uncertainty_explorer.html`
- `outputs/interactive/virtual_drilling_candidates.html`

The reported experiments use only real observations. Synthetic observations appear only in unit tests.
