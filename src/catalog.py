"""Un catálogo de parámetros para todos los entrenamientos, sin scripts por semilla o LR."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]

def load_catalog():return json.loads((ROOT/'configs/experiments.json').read_text())

def resolve(name):
    d=load_catalog();visited=set()
    while name in d['aliases']:
        if name in visited:raise ValueError('Ciclo de alias')
        visited.add(name);name=d['aliases'][name]
    if name not in d['experiments']:raise KeyError(f'Experimento desconocido: {name}')
    e=d['experiments'][name]
    return name,e['family'],{**d['families'][e['family']],**e['overrides']}
