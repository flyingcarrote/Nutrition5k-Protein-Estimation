"""Local review tool for the manifest_v0 -> manifest_v1 manual checks.

    python scripts/review_server.py          # then open http://localhost:8765

Runs only on this machine (binds to 127.0.0.1); nothing is uploaded anywhere.
Every click is saved immediately to the files EDA.ipynb reads:

    configs/review/dish_label_review.csv   R4/R5 dishes: keep / drop / unsure  (+ note)
                                           -> "drop" rows become R6 (MANUAL_BAD) in EDA.ipynb
    configs/protein_source_map.csv         ingredient -> animal / plant / other   (overrides keywords)
    configs/review/merge_decisions.csv     each candidate pair: separate / b->a / a->b
    configs/ingredient_merge.yaml          synonym table for the Top-30 labels (generated from the above)
    configs/review/same_plate_check.csv    E00b pairs: same plate y / n

Re-run EDA.ipynb afterwards to apply the decisions.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "n5k"
PROC = DATA / "processed"
IMG = DATA / "imagery" / "realsense_overhead"
CFG = ROOT / "configs"
REV = CFG / "review"
UI = Path(__file__).with_name("review_ui.html")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765

DISH_FILE = REV / "dish_label_review.csv"
SRC_FILE = CFG / "protein_source_map.csv"
MERGE_FILE = CFG / "ingredient_merge.yaml"
MERGE_DEC_FILE = REV / "merge_decisions.csv"
PAIR_FILE = REV / "same_plate_check.csv"
MERGE_HEADER = """# Ingredient synonym table for Problem A labels (proposal §5.2 step 3). Owner: P1 + P2.
# Format:  "raw name" : "merged label name"      (written by scripts/review_server.py)
# Changing this file can change the Top-30 -> re-run EDA.ipynb and tell P2.
"""
LOCK = threading.Lock()


# ---------------------------------------------------------------- reading inputs
def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_ingredients():
    """dish_id -> [(name, grams, kcal, fat, carb, protein)] from the raw metadata."""
    out = {}
    for path in sorted((DATA / "metadata").glob("dish_metadata_cafe*.csv")):
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if not row or not row[0].startswith("dish_"):
                    continue
                starts = [i for i, v in enumerate(row) if i > 5 and v.startswith("ingr_")]
                items = []
                for s in starts:
                    g = row[s:s + 7]
                    if len(g) < 7:
                        continue
                    try:
                        items.append([g[1].strip().lower(), *[round(float(x), 2) for x in g[2:7]]])
                    except ValueError:
                        pass
                out[row[0]] = items
    return out


def load_state():
    manifest = {r["dish_id"]: r for r in read_csv(PROC / "manifest.csv")}
    ingr = parse_ingredients()

    dishes = []
    for r in read_csv(PROC / "manual_review_R4_R5.csv"):
        m = manifest.get(r["dish_id"], {})
        dishes.append({
            "dish_id": r["dish_id"], "split": r["split"],
            "calories": float(r["calories"]), "atwater": float(r["atwater_kcal"]),
            "mass": float(r["mass"]), "protein": float(r["protein"]),
            "fat": float(m.get("fat") or 0), "carb": float(m.get("carb") or 0),
            "density": float(r["protein_density"]),
            "r4": m.get("flag_r4_atwater") == "1", "r5": m.get("flag_r5_density") == "1",
            "has_img": (IMG / r["dish_id"] / "rgb.png").exists(),
            "ingredients": ingr.get(r["dish_id"], []),
        })

    sources = [{"name": r["name"], "n_dishes": int(r["n_dishes"]), "assigned": r["assigned"]}
               for r in read_csv(PROC / "protein_source_review.csv")]
    merges = [{"a": r["name_a"], "b": r["name_b"]} for r in read_csv(PROC / "merge_candidates.csv")]
    pairs = [{"a": r["a"], "b": r["b"], "gap_s": int(float(r["gap_s"]))}
             for r in read_csv(ROOT / "figures" / "eda" / "E00b_pairs_to_check.csv")]
    for p in pairs:
        ga = {i[0]: i[1] for i in ingr.get(p["a"], [])}
        gb = {i[0]: i[1] for i in ingr.get(p["b"], [])}
        p["ingr_a"] = [[k, v] for k, v in ga.items()]
        p["ingr_b"] = [[k, v, k not in ga] for k, v in gb.items()]

    decisions = {
        "dish": {r["dish_id"]: {"decision": r["decision"], "note": r.get("note", "")} for r in read_csv(DISH_FILE)},
        "source": {r["name"]: r["source"] for r in read_csv(SRC_FILE)},
        "merge": {f'{r["a"]}|{r["b"]}': r["decision"] for r in read_csv(MERGE_DEC_FILE)},
        "pair": {f'{r["a"]}|{r["b"]}': r["same_plate"] for r in read_csv(PAIR_FILE)},
    }
    return {"dishes": dishes, "sources": sources, "merges": merges, "pairs": pairs, "decisions": decisions}


# ---------------------------------------------------------------- writing decisions
def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    tmp.replace(path)


def save(kind, payload):
    with LOCK:
        if kind == "dish":
            cur = {r["dish_id"]: r for r in read_csv(DISH_FILE)}
            d = payload["dish_id"]
            if payload.get("decision"):
                cur[d] = {"dish_id": d, "split": payload.get("split", ""), "decision": payload["decision"],
                          "note": payload.get("note", "")}
            else:
                cur.pop(d, None)
            write_csv(DISH_FILE, ["dish_id", "split", "decision", "note"],
                      [[r["dish_id"], r.get("split", ""), r["decision"], r.get("note", "")] for r in cur.values()])
        elif kind == "source":
            cur = {r["name"]: r["source"] for r in read_csv(SRC_FILE)}
            if payload.get("source"):
                cur[payload["name"]] = payload["source"]
            else:
                cur.pop(payload["name"], None)
            write_csv(SRC_FILE, ["name", "source"], sorted(cur.items()))
        elif kind == "merge":
            cur = {(r["a"], r["b"]): r["decision"] for r in read_csv(MERGE_DEC_FILE)}
            key = (payload["a"], payload["b"])
            if payload.get("decision"):
                cur[key] = payload["decision"]
            else:
                cur.pop(key, None)
            write_csv(MERGE_DEC_FILE, ["a", "b", "decision"], [[a, b, d] for (a, b), d in cur.items()])
            # regenerate the synonym table: "b->a" means raw name b is labelled as a
            rules = {}
            for (a, b), d in cur.items():
                if d == "b->a":
                    rules[b] = a
                elif d == "a->b":
                    rules[a] = b
            for k in list(rules):                     # follow chains (x->y, y->z  =>  x->z)
                seen, v = {k}, rules[k]
                while v in rules and v not in seen:
                    seen.add(v); v = rules[v]
                rules[k] = v
            body = "".join(f'"{k}": "{v}"\n' for k, v in sorted(rules.items()) if k != v)
            MERGE_FILE.write_text(MERGE_HEADER + (body or "{}\n"))
        elif kind == "pair":
            cur = {f'{r["a"]}|{r["b"]}': r["same_plate"] for r in read_csv(PAIR_FILE)}
            key = f'{payload["a"]}|{payload["b"]}'
            if payload.get("same_plate"):
                cur[key] = payload["same_plate"]
            else:
                cur.pop(key, None)
            write_csv(PAIR_FILE, ["a", "b", "same_plate"], [[*k.split("|"), v] for k, v in cur.items()])
        else:
            raise ValueError(kind)


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype.startswith("application/json") else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, UI.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._send(200, json.dumps(load_state()).encode(), "application/json")
        if path.startswith("/img/"):
            dish = unquote(path[5:])
            p = IMG / dish / "rgb.png"
            if dish.startswith("dish_") and "/" not in dish and p.exists():
                return self._send(200, p.read_bytes(), "image/png")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if urlparse(self.path).path != "/api/save":
            return self._send(404, b"not found", "text/plain")
        try:
            msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            save(msg["kind"], msg["payload"])
            self._send(200, b'{"ok":true}', "application/json")
        except Exception as e:  # report to the page so the user sees a failed save
            self._send(400, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"review tool: http://localhost:{PORT}   (Ctrl+C to stop)")
    print(f"decisions are written to {CFG}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
