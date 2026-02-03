import json
import os

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(p, obj):
    d = os.path.dirname(p)
    if d:
        ensure_dir(d)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
