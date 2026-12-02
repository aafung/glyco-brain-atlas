#!/usr/bin/env bash
# Download any missing Allen CCFv3 structure meshes listed in subregions.txt (plus divisions).
# The Allen server resets parallel connections, so this downloads one file at a time.
set -u
cd "$(dirname "$0")/.."
BASE=https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/structure_meshes
python - > pipeline/_ids.txt <<'EOF'
import json
g = json.load(open("ccf_raw/structure_graph.json", encoding="utf-8"))["msg"][0]
by = {}
def f(n):
    by[n["acronym"]] = n["id"]
    for c in n.get("children", []): f(c)
f(g)
ids = [997, 315, 698, 1089, 703, 477, 803, 549, 1097, 313, 771, 354, 512, 1009, 73]
for line in open("pipeline/subregions.txt", encoding="utf-8"):
    if line.startswith("#") or not line.strip(): continue
    ids += [by[a] for a in line.split(":")[1].split()]
print("\n".join(map(str, ids)))
EOF
mkdir -p ccf_raw/meshes
for id in $(tr -d '\r' < pipeline/_ids.txt); do
  f=ccf_raw/meshes/$id.obj
  head -c 1 "$f" 2>/dev/null | grep -q "#" && continue   # already a valid OBJ
  curl -sSfL --http1.1 --retry 5 --retry-delay 2 -o "$f" "$BASE/$id.obj" || echo "FAIL $id"
done
