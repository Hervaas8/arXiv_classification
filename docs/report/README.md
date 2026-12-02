# Memoria del estudio de Transformers

Proyecto LaTeX en español de una versión anterior del trabajo de clasificación multietiqueta de artículos de arXiv. Incluye la contribución de Transformers, resultados agregados y figuras vectoriales recibidas en `memoria_arxiv_latex.zip`.

## Estado del documento

La **[memoria final conjunta](../LC_Memoria.pdf)** es el documento principal. Los autores son Alejandro Hervás Castillo (Transformers) y Álvaro Prado Expósito (modelos clásicos).

Este LaTeX es anterior al PDF final: conserva campos de autor pendientes y un apartado clásico reservado. Se conserva como fuente editable de la contribución de Transformers; **no permite reconstruir exactamente el PDF final**. El LaTeX final no se ha suministrado. El PDF intermedio del ZIP se ha omitido para evitar confundir ambas versiones.

Las puntuaciones de test son resultados comunicados por los autores. Los datos agregados permiten revisar las tablas y regenerar las figuras, pero no recalcular las métricas de test sin sus etiquetas.

## Compilar

Importar **el contenido de esta carpeta** en Overleaf, seleccionar `main.tex` y usar **XeLaTeX** con BibTeX. Para una instalación local con los paquetes indicados en el preámbulo:

```bash
cd docs/report
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
```

El resultado es `main.pdf`, una compilación de esta versión anterior. No sobrescribe la memoria final en la carpeta superior. No hacen falta datasets ni pesos de modelos para compilar.

## Organización

- `config.tex`: portada, asignatura, institución y fecha.
- `sections/`: texto, con protocolo de Transformers y apartado clásico reservado.
- `tables/`: tablas LaTeX.
- `figures/`: once figuras, con originales PDF vectoriales, SVG y PNG.
- `data/`: agregados CSV/JSON que sustentan las figuras y las tablas.
- `references.bib`: bibliografía de los métodos y modelos.
- `scripts/make_figures.py`: regenera las figuras y las tablas desde los agregados.
- `scripts/validate_project.py`: comprueba fuentes, referencias, cifras y, opcionalmente, el PDF suministrado.

Los registros de compilaciones anteriores y las rutas del servidor original no se necesitan para usar esta copia y se han omitido. Tampoco se incluye el recolector dependiente de los informes privados del servidor; los agregados necesarios ya están en `data/`.

## Regenerar figuras y comprobar archivos

Desde la raíz del repositorio:

```bash
python -m pip install -r docs/report/requirements-figures.txt
python docs/report/scripts/make_figures.py
python docs/report/scripts/validate_project.py
```

La generación sobrescribe `figures/` y `tables/`; no entrena modelos ni modifica las secciones redactadas. Para comprobar también el PDF final, instalar `requirements-checks.txt` y añadir `--check-pdf` al validador. Esta comprobación inspecciona el PDF suministrado; no certifica una nueva compilación de estas fuentes anteriores.
