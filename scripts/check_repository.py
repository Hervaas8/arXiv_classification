"""Validate the checkout offline, without datasets, GPU or ML dependencies."""

import ast
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    from src.catalog import load_catalog, resolve
    from src.train_encoders import read_pipeline_cells

    sources = [ROOT / 'experiments.py']
    for folder in ('src', 'scripts', 'tests', 'docs/report/scripts'):
        sources.extend((ROOT / folder).glob('*.py'))
    for path in sources:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    for path in ROOT.rglob('*.json'):
        if not any(part in {'outputs', '.git', '__pycache__'} for part in path.parts):
            json.loads(path.read_text(encoding='utf-8'))

    catalog = load_catalog()
    for name in set(catalog['experiments']) | set(catalog['aliases']):
        _, family, config = resolve(name)
        require(family in {'encoders', 'qwen'}, f'Unknown family: {name}')
        require('model_name' in config, f'Missing model: {name}')
    cells = read_pipeline_cells()
    for tag, source in cells.items():
        ast.parse(source, filename=f'notebook:{tag}')

    tree = ast.parse((ROOT / 'src/data_split.py').read_text(encoding='utf-8'))
    labels = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'LABELS' for target in node.targets))
    require(len(labels) == len(set(labels)) == 28, 'Expected 28 unique labels')
    manifest = json.loads((ROOT / 'configs/particion/shared.json').read_text(encoding='utf-8'))
    require(manifest['label_order'] == labels, 'Split label order differs')
    expected = {'train': 30507, 'validation': 6513, 'holdout': 6535}
    assignments = list(csv.DictReader((ROOT / 'configs/particion/assignments.csv').open(encoding='utf-8', newline='')))
    by_id = {int(row['row_id']): row for row in assignments}
    require(len(assignments) == len(by_id) == 43555, 'Missing or duplicate row IDs')
    all_ids = set()
    group_sets = {}
    for split, count in expected.items():
        ids = manifest['partitions'][split]
        require(len(ids) == len(set(ids)) == count, f'Invalid {split} row count')
        require(not all_ids.intersection(ids), f'Overlapping {split} row IDs')
        all_ids.update(ids)
        require(all(by_id[row_id]['split'] == split for row_id in ids), f'CSV/JSON split mismatch: {split}')
        group_sets[split] = {by_id[row_id]['group_id'] for row_id in ids}
    require(all_ids == set(range(43555)), 'Partitions do not cover the original rows')
    for left, right in [('train', 'validation'), ('train', 'holdout'), ('validation', 'holdout')]:
        require(group_sets[left].isdisjoint(group_sets[right]), f'Group leakage: {left}/{right}')
    training_ids = manifest['training_row_ids']
    require(len(training_ids) == len(set(training_ids)) == 22790, 'Invalid deduplicated training IDs')
    require(set(training_ids) <= set(manifest['partitions']['train']), 'Training IDs outside train')
    require({int(row['row_id']) for row in assignments if row['use_for_training'] == 'True'} == set(training_ids), 'Training membership mismatch')
    digest = (ROOT / 'configs/particion/dataset.sha256').read_text().strip()
    require(re.fullmatch(r'[0-9a-f]{64}', digest), 'Invalid dataset hash')

    recipes = json.loads((ROOT / 'configs/final_recipes.json').read_text(encoding='utf-8'))
    for name, recipe in recipes.items():
        require(recipe['label_order'] == labels, f'Label order: {name}')
        require(len(recipe['thresholds']) == 28 and all(0 <= value <= 1 for value in recipe['thresholds']), f'Thresholds: {name}')
        for member in recipe.get('members', []):
            resolve(member['experiment'])
        if 'member_weights' in recipe:
            require(len(recipe['member_weights']) == len(recipe['members']), f'Weights: {name}')
            require(abs(sum(recipe['member_weights']) - 1) < 1e-10, f'Weight sum: {name}')

    for name in ('README.md', 'data/README.md', 'docs/REPRODUCIBILITY.md', 'docs/report/README.md'):
        path = ROOT / name
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if not re.match(r'https?://|mailto:|#', link):
                require((path.parent / link.split('#')[0]).exists(), f'Broken local link in {name}: {link}')
    print(f'PASS: {len(sources)} Python sources, {len(catalog["experiments"])} experiments, '
          f'{len(catalog["aliases"])} aliases, {len(cells)} notebook stages, 43,555 split assignments.')


if __name__ == '__main__':
    main()
