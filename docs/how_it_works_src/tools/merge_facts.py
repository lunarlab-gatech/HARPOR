"""Merge the agents' facts files into raw tables for the appendices.

    python3 merge_facts.py SP/facts OUT_DIR

Writes OUT_DIR/raw_<section>.md with one merged table per section (rows tagged with the agent letter),
and OUT_DIR/raw_lists.md with the bullet sections (README differences, open questions, measured runs).
"""

import os
import re
import sys
from collections import OrderedDict

SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells, cur, tick = [], [], 0
    for ch in line:
        if ch == "`":
            tick ^= 1
        if ch == "|" and not tick:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    cells.append("".join(cur).strip())
    return cells


def sections(text):
    out = OrderedDict()
    cur = None
    for line in text.split("\n"):
        m = re.match(r"^##\s+(.*)$", line)
        if m:
            cur = m.group(1).strip()
            out[cur] = []
            continue
        if cur is not None:
            out[cur].append(line)
    return out


def tables(lines):
    res = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("|") and i + 1 < len(lines) and SEP_RE.match(lines[i + 1]):
            header = split_row(lines[i])
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            res.append((header, rows))
            continue
        i += 1
    return res


def main(src, out):
    os.makedirs(out, exist_ok=True)
    merged = OrderedDict()
    lists = OrderedDict()
    for name in sorted(os.listdir(src)):
        if not name.endswith(".md"):
            continue
        tag = name[:-3]
        secs = sections(open(os.path.join(src, name), encoding="utf-8").read())
        for sec, lines in secs.items():
            key = sec.lower()
            tbs = tables(lines)
            if tbs:
                for header, rows in tbs:
                    entry = merged.setdefault(key, {"header": header, "rows": []})
                    for r in rows:
                        entry["rows"].append([tag] + r)
            bullets = [l for l in lines if l.strip().startswith("- ")]
            if bullets and not tbs:
                lists.setdefault(sec, []).extend("%s %s" % (l.rstrip(), "[%s]" % tag) for l in bullets)
    for key, entry in merged.items():
        fn = os.path.join(out, "raw_%s.md" % re.sub(r"[^a-z0-9]+", "_", key).strip("_"))
        with open(fn, "w", encoding="utf-8") as f:
            f.write("| Agent | " + " | ".join(entry["header"]) + " |\n")
            f.write("|" + "---|" * (len(entry["header"]) + 1) + "\n")
            for r in entry["rows"]:
                f.write("| " + " | ".join(r) + " |\n")
        print(fn, len(entry["rows"]), "rows")
    with open(os.path.join(out, "raw_lists.md"), "w", encoding="utf-8") as f:
        for sec, bl in lists.items():
            f.write("## %s\n\n%s\n\n" % (sec, "\n".join(bl)))
    print("lists:", {k: len(v) for k, v in lists.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
