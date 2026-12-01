#!/bin/bash
# Rebuild docs/HARPOR_how_it_works.pdf from the Markdown in this folder (run from anywhere, on the Mac).
# The appendices A to E come from facts/ (gen_appendices.py); appendix F is hand-written.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$HERE/../../.venv/bin/python"        # needs reportlab; the repo's .venv has it
python3 "$HERE/tools/gen_appendices.py" "$HERE/facts" "$HERE/appendices"
sed "s#PIPELINE_PNG#$HERE/tools/pipeline.png#" "$HERE/chapters/01_overview.md" > "$HERE/tools/final_01.md"
"$PY" - "$HERE" <<'PYEOF'
import json, sys, glob, os
h = sys.argv[1]
chs = [h + "/tools/final_01.md"] + sorted(glob.glob(h + "/chapters/[01][0-9]_*.md"))[1:]
apps = sorted(glob.glob(h + "/appendices/app_*.md"))
json.dump({"out": os.path.normpath(h + "/../HARPOR_how_it_works.pdf"), "chapters": chs, "appendices": apps,
           "title": {"subtitle": "How the pipeline works, from a capture to simulation models",
                     "meta": ["A detailed technical description of the code, written from the working tree of the HARPOR repository on 1 December 2026 (main at `6348cb0`, with uncommitted changes).",
                              "The code is the source of truth. Appendix F lists the places where the README differs from the code."],
                     "image": h + "/tools/pipeline.png"}}, open(h + "/tools/final.json", "w"), indent=1)
PYEOF
cd "$HERE/tools" && "$PY" build_pdf.py final.json
# the 3-page summary, docs/HARPOR_in_brief.pdf, from brief.md
"$PY" "$HERE/tools/build_compact.py" "$HERE/brief.md" "$HERE/tools/pipeline.png" "$HERE/../HARPOR_in_brief.pdf"
