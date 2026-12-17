import csv
import hashlib
import json
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1]
WORK = PACKAGE = PUBLIC / "work"
OUT = PACKAGE / "history"

def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))

def csvout(file, rows):
    with file.open("w",encoding="utf-8-sig",newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dump(file,content):
    file.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False), encoding="utf-8", newline="\r\n")

def hashjson(v):
    return hashlib.sha256(json.dumps(v,ensure_ascii=False).encode("utf8")).hexdigest()
