import glob
import json
import os
from tqdm import tqdm
from src.utils_io import write_json

def list_jsons(root):
    return [f for f in glob.glob(os.path.join(root, "**/*.json"), recursive=True) if os.path.isfile(f)]

def extract(scene):
    furniture = scene.get("furniture", [])
    out = []
    for o in furniture:
        if not isinstance(o, dict):
            continue
        size = o.get("size")
        if not (isinstance(size, list) and len(size) >= 3):
            bbox = o.get("bbox")
            if isinstance(bbox, list) and len(bbox) >= 3:
                size = bbox[:3]
        if not (isinstance(size, list) and len(size) >= 3):
            continue
        cat = o.get("sourceCategoryId") or o.get("title") or o.get("uid") or o.get("jid") or "unknown"
        out.append({"cat": str(cat), "size": [float(size[0]), float(size[1]), float(size[2])]})
    return out

def prompt(objs):
    lines = []
    lines.append("RoomType=unknown")
    lines.append("ExistingFurniture:")
    for i, o in enumerate(objs[:40], 1):
        sx, sy, sz = o["size"]
        lines.append(f"{i}. cat={o['cat']} size=({sx:.3f},{sy:.3f},{sz:.3f})")
    lines.append("Task: Generate a new layout plan by assigning each item a position (x,z) in meters and a rotation (deg). Keep y=0 for floor placement.")
    lines.append("Output JSON only with: items:[{cat,size,pos:[x,0,z],rot:[0,yaw,0]}]")
    return "\n".join(lines)

def completion(objs):
    items = []
    for o in objs[:40]:
        sx, sy, sz = o["size"]
        items.append({"cat": o["cat"], "size": [sx, sy, sz], "pos": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0]})
    return json.dumps({"items": items}, ensure_ascii=False)

def convert(root, out):
    files = list_jsons(root)
    records = []
    for f in tqdm(files):
        try:
            scene = json.load(open(f, "r", encoding="utf-8"))
        except Exception:
            continue
        objs = extract(scene)
        if len(objs) < 3:
            continue
        records.append({"prompt": prompt(objs), "completion": completion(objs)})
    write_json(out, records)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--root_3dfront", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    convert(a.root_3dfront, a.out)
