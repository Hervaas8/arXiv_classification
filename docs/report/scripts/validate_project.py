"""Validate earlier report sources offline; optionally inspect the final PDF."""

import argparse
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def require(condition, name):
    if not condition:
        raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-pdf', action='store_true', help='Requires pypdf; check the supplied final PDF')
    args = parser.parse_args()
    sources = list(ROOT.glob('*.tex')) + list((ROOT / 'sections').glob('*.tex')) + list((ROOT / 'tables').glob('*.tex'))
    content = '\n'.join(path.read_text(encoding='utf-8') for path in sources)
    for name in re.findall(r'\\input\{([^}]+)\}', content):
        require((ROOT / (name if name.endswith('.tex') else name + '.tex')).is_file(), f'Missing input: {name}')
    figures = re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', content)
    require(len(figures) == 11, 'Expected eleven included figures')
    for name in figures:
        require((ROOT / 'figures' / name).is_file(), f'Missing figure: {name}')
    labels = re.findall(r'\\label\{([^}]+)\}', content)
    require(len(labels) == len(set(labels)), 'Duplicate LaTeX labels')
    references = re.findall(r'\\(?:ref|eqref)\{([^}]+)\}', content)
    require(set(references) <= set(labels), 'Unresolved source cross-reference')
    bib = (ROOT / 'references.bib').read_text(encoding='utf-8')
    keys = set(re.findall(r'@\w+\{([^,]+)', bib))
    for citation in re.findall(r'\\cite\w*\{([^}]+)\}', content):
        require(set(citation.split(',')) <= keys, f'Unresolved citation: {citation}')
    counts = list(csv.DictReader((ROOT / 'data/split_counts.csv').open(encoding='utf-8', newline='')))
    require(sum(int(row['original_rows']) for row in counts) == 43555, 'Original row count differs')
    require(sum(int(row['exact_unique']) for row in counts) == 32584, 'Unique row count differs')
    final = list(csv.DictReader((ROOT / 'data/official_results.csv').open(encoding='utf-8', newline='')))[-1]
    require(float(final['f1']) == 0.244, 'Final reported test score differs')
    metrics = json.loads((ROOT / 'data/qwen_selected_metrics.json').read_text(encoding='utf-8'))
    require(abs(metrics['validation']['f1'] - 0.4212072244267154) < 1e-13, 'Selected validation score differs')
    if args.check_pdf:
        from pypdf import PdfReader
        reader = PdfReader(ROOT.parent / 'LC_Memoria.pdf')
        texts = [page.extract_text() for page in reader.pages]
        require(all(len(text.strip()) > 10 for text in texts), 'Unexpected blank PDF page')
        require('??' not in '\n'.join(texts), 'Unresolved reference marker in PDF')
        require('0,244' in '\n'.join(texts), 'Reported final score absent from PDF')
        print(f'PASS: supplied final PDF ({len(reader.pages)} pages). Earlier editable sources are a different version.')
    print(f'PASS: {len(sources)} LaTeX sources, {len(figures)} included figures, references and aggregate counts.')


if __name__ == '__main__':
    main()
