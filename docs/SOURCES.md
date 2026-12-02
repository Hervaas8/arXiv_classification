# Source provenance

This checkout was prepared from two archives and the final author-supplied PDF. Original files
were left unchanged. Their byte-level SHA-256 values are recorded below.

| Archive | SHA-256 |
| --- | --- |
| `codigo_transformers.zip` | `75e5547f85377dbb8b2dcb04bc6c4036100f6b91151a58c8effccf003a2422b2` |
| `memoria_arxiv_latex.zip` | `88ee56bc5e4044e90d6996962175bfcab0bc27a61dab1c088ffb1d8340403931` |
| `LC_Memoria.pdf` | `aa5c5e70113e519f3510c7282ddae297a6d86d67f42736237c531cbdb6329f70` |

## Organization and maintenance changes

- The code archive's `arxiv_transformers/` wrapper was removed, preserving the
  relative layout of `src/`, `configs/`, `notebooks/` and `experiments.py`.
- The final joint report is in `docs/LC_Memoria.pdf`. The earlier LaTeX source,
  figures and aggregates are in `docs/report/`; they do not exactly reproduce
  the final PDF. The earlier draft PDF was omitted to avoid version confusion.
- Historical build logs, audit inventories and the server-dependent collector
  were omitted. The validator was replaced with an offline source/PDF checker.
- Two aggregate metadata files use `archived-runs/` in place of personal server
  prefixes. Numeric results are unchanged. Those paths identify historical
  artifacts and are not files distributed in this checkout.
- Training runners now choose a platform-neutral temporary storage directory
  when `ARXIV_LOCAL_ROOT` is absent, without depending on the Unix `USER`
  environment variable. Model configurations and training algorithms are
  unchanged.
- Added project documentation, dependency lists, Git exclusions, structural
  checks, CPU prediction/export tests and a continuous-integration workflow.

No datasets, model weights, newly trained models or invented evaluation results
are included. The final PDF and earlier editable-source versions are documented separately.
