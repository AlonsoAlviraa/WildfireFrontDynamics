# WildfireFrontDynamics Research Brief & LaTeX Sources

This directory contains the public technical brief and reproducible vector figure sources for **WildfireFrontDynamics** (December 15, 2026).

## Artifacts

| File | Description | Link |
|---|---|---|
| **Compiled PDF (Release Asset)** | Official 12-page public technical brief (`v2026.12.15-research-brief`) | [`wfd_breakthrough_2026_dec15_public.pdf`](https://github.com/AlonsoAlviraa/WildfireFrontDynamics/releases/download/v2026.12.15-research-brief/wfd_breakthrough_2026_dec15_public.pdf) |
| **Compiled PDF (Repo Copy)** | Local copy matching the GitHub Release digest | [`wfd_breakthrough_2026_dec15_public.pdf`](wfd_breakthrough_2026_dec15_public.pdf) |
| **LaTeX Source** | Complete single-source manuscript | [`wfd_breakthrough_2026_dec15_public.tex`](wfd_breakthrough_2026_dec15_public.tex) |
| **Bibliography** | BibTeX references (`@article`, `@inproceedings`, `@misc`) | [`wfd_breakthrough_2026.bib`](wfd_breakthrough_2026.bib) |
| **Vector Figures** | Reproducible 1-page PDF figures generated strictly from checked-in artifacts | [`figures/`](figures/) |

> Web-ready 220-DPI PNG exports of all figures are maintained in [`../assets/figures/`](../assets/figures/), and full tabular benchmark receipts live in [`../BENCHMARKS.md`](../BENCHMARKS.md).

## Regenerating Figures & Building the PDF

All four progression, hourly GOFER/ELMFIRE, operational CLM, and dual scorecard vector figures under [`figures/`](figures/) are loaded programmatically from repository JSON/CSV receipts via [`scripts/generate_paper_figures.py`](../../scripts/generate_paper_figures.py) to prevent metric drift, while `fig_wsts_12fold_dec15.pdf` is generated directly from `outputs/track2_12fold_e1/CAMPAIGN_12FOLD_SUMMARY.json`:

```bash
python scripts/generate_paper_figures.py
```

To compile [`wfd_breakthrough_2026_dec15_public.tex`](wfd_breakthrough_2026_dec15_public.tex) cleanly using [Tectonic](https://tectonic-typesetting.github.io/) (or `pdflatex` + `bibtex`):

```bash
cd docs/paper
tectonic -X compile wfd_breakthrough_2026_dec15_public.tex
```

## Citation

```bibtex
@techreport{alvira2026wildfirefrontdynamics,
  author      = {Alvira Ballano, Alonso},
  title       = {WildfireFrontDynamics Technical Brief (15 Dec 2026)},
  year        = {2026},
  month       = {December},
  url         = {https://github.com/AlonsoAlviraa/WildfireFrontDynamics/releases/download/v2026.12.15-research-brief/wfd_breakthrough_2026_dec15_public.pdf}
}
```
