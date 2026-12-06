import json
from pathlib import Path
from urllib.parse import urlparse

# domain -> open | permitted | restricted | unverified
# Wikipedia: CC BY-SA -> open
# Sahapedia: primarily CC-BY-NC-SA 4.0 (some custom terms) -> keep unverified or mark permitted for non-commercial research
# UNESCO: CC BY-SA for OA publications, but site Terms of Use reserve TDM rights & third-party IP -> keep unverified
# Kerala Tourism: © Dept. of Tourism, Govt. of Kerala -> unverified (private research) or restricted (filter out before indexing)
RULES = {
    "wikipedia.org": "open",
    # "sahapedia.org": "permitted",
    # "ich.unesco.org": "unverified",
    # "keralatourism.org": "unverified",
}

root = Path(".")
mp = root / "corpus_d1" / "_provenance_manifest.json"
man = json.loads(mp.read_text(encoding="utf-8"))
final = {}

for doc_id, rec in man["documents"].items():
    host = urlparse(rec["url"]).netloc if rec.get("url") else ""
    for dom, lic in RULES.items():
        if host.endswith(dom):
            rec["license_status"] = lic
            break
    final[doc_id] = rec["license_status"]  # manual edits in the manifest are kept

mp.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")

for doc_id, lic in final.items():
    for p in (
        root / "corpus_d1" / f"{doc_id}.json",
        root / "chunks" / f"{doc_id}_chunks.json",
    ):
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for x in (data if isinstance(data, list) else [data]):
            x["license_status"] = lic
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

with open(root / "chunks" / "all_chunks.jsonl", "w", encoding="utf-8") as out:
    for f in sorted((root / "chunks").glob("DOC_*_chunks.json")):
        for x in json.loads(f.read_text(encoding="utf-8")):
            out.write(json.dumps(x, ensure_ascii=False) + "\n")

print("done", len(final), "documents")
