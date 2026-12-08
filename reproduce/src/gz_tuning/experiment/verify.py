"""Check the code against the pre-registration hashes. A file may differ from a recorded
hash only if release_amendments.json lists that hash and the file's current hash."""
import hashlib, json, sys
from pathlib import Path

G = Path(__file__).resolve().parent.parent
E, U = G / "experiment", G / "utils"
SPECS = [U / n for n in ("frozen_config.json", "frozen_baselines.json", "frontier_spec.json", "claim2_spec.json")]
SPECS += [E / f"{n}_spec.json" for n in ("mismatch", "ecm_remedy", "offsets_aug", "offsets_aug_fresh", "claim3_timing")]
files = {p.name: p for p in G.rglob("*") if p.suffix in (".py", ".sh")}
amended = json.loads((E / "release_amendments.json").read_text())
bad, used = [], set()
for spec in SPECS:
    record = json.loads(spec.read_text())
    for name, want in record.get("file_sha1", record).items():
        got = hashlib.sha1(files[name].read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if got == want:
            continue
        a = amended.get(name)
        if a and got == a["release_sha1"] and want in a["replaces"]:
            used.add(name)
        else:
            bad.append(f"{spec.name}: {name}")
for name in sorted(used):
    print(f"amended  {name}: {amended[name]['reason']}")
print("UNEXPECTED hash changes: " + ", ".join(bad) if bad else f"OK: {len(SPECS)} records checked")
sys.exit(1 if bad else 0)
