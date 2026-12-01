"""Build the appendix chapters from the agents' facts files.

    python3 gen_appendices.py SP/facts OUT_DIR

Writes OUT_DIR/app_a_files.md, app_b_env.md, app_c_commands.md, app_d_constants.md and app_e_glossary.md.
The README differences appendix is written by hand.
"""

import os
import re
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(__file__))
from merge_facts import sections, tables  # noqa: E402

ORDER = "ABDEFGHIJK"  # agent letters in chapter order
CHAPTER_OF = {"A": "2 and 3", "B": "4 and 5", "D": "6", "E": "7", "F": "8", "G": "9", "H": "10", "I": "11",
              "J": "12", "K": "13"}


def load(src):
    data = {}
    for name in sorted(os.listdir(src)):
        if not name.endswith(".md"):
            continue
        tag = name[:-3]
        secs = sections(open(os.path.join(src, name), encoding="utf-8").read())
        data[tag] = {k.lower(): tables(v) for k, v in secs.items()}
    return data


def rows_of(data, key, ncols):
    out = []
    for tag in sorted(data, key=lambda t: ORDER.index(t) if t in ORDER else 99):
        for sec, tbs in data[tag].items():
            if sec.startswith(key):
                for header, rows in tbs:
                    for r in rows:
                        r = (r + [""] * ncols)[:ncols]
                        out.append((tag, r))
    return out


def norm(s):
    s = s.strip().strip("`").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def norm_path(p):
    p = norm(p)
    p = p.replace("`", "")
    if p.startswith("S/"):
        p = "J/agent/s/" + p[2:]
    if p == "S":
        p = "J/agent/s/"
    return p


def cell(s):
    return s.replace("|", "/").strip()


FOLDER_ORDER = ["J/job.json", "J/", "J/logs", "J/frames", "J/scene", "J/pool", "J/selection", "J/run/", "J/run/vomp",
                "J/run/parts", "J/agent/", "J/agent/s/", "J/physics", "J/turntable", "J/results"]


def path_key(p):
    best = len(FOLDER_ORDER)
    for i, f in enumerate(FOLDER_ORDER):
        if p.startswith(f):
            best = i
    return (0 if p.startswith("J/") else 1, best, p.lower())


def files_appendix(data):
    rows = rows_of(data, "files", 4)
    merged = OrderedDict()
    for tag, (path, writer, reader, content) in rows:
        k = norm_path(path)
        if not k:
            continue
        cur = merged.get(k)
        if cur is None or len(content) > len(cur[4]):
            merged[k] = (tag, k, writer, reader, content)
    items = sorted(merged.values(), key=lambda r: path_key(r[1]))
    groups = OrderedDict()
    for it in items:
        p = it[1]
        if p.startswith("J/agent/s/"):
            g = "The agent session folder J/agent/s"
        elif p.startswith("J/run/"):
            g = "The run folder J/run"
        elif p.startswith("J/physics"):
            g = "The physics folder J/physics"
        elif p.startswith("J/agent"):
            g = "The agent folder J/agent"
        elif p.startswith("J/"):
            g = "The job folder J"
        else:
            g = "Other folders and files"
        groups.setdefault(g, []).append(it)
    out = ["# Files of a job", "",
           "This appendix lists the files that a job reads and writes. J is the job folder. `J/agent/s` is the agent "
           "session folder, which the chapters also call S. The last column names the chapter that describes the "
           "file in detail. When two chapters list the same file, the appendix keeps the longer description.", ""]
    for g, its in groups.items():
        out += ["## " + g, "", "| Path | Written by | Read by | Content | Ch. |", "|---|---|---|---|---|"]
        for tag, p, w, r, c in its:
            out.append("| `%s` | %s | %s | %s | %s |" % (p, cell(w), cell(r), cell(c), CHAPTER_OF.get(tag, "")))
        out.append("")
    return "\n".join(out), len(items)


def env_appendix(data):
    rows = rows_of(data, "environment variables", 4)
    merged = OrderedDict()
    for tag, (name, default, reader, meaning) in rows:
        k = norm(name)
        if not k:
            continue
        if k in merged:
            t0, n0, d0, r0, m0 = merged[k]
            readers = r0 if reader.strip() in r0 else (r0 + ", " + reader.strip()).strip(", ")
            merged[k] = (t0, n0, d0 if len(d0) >= len(default) else default, readers,
                         m0 if len(m0) >= len(meaning) else meaning)
        else:
            merged[k] = (tag, k, default, reader.strip(), meaning)
    priv = rows_of(data, "private files", 3)
    pm = OrderedDict()
    for tag, (path, mode, content) in priv:
        k = norm(path)
        if k and (k not in pm or len(content) > len(pm[k][3])):
            pm[k] = (tag, k, mode, content)
    out = ["# Environment variables and private files", "",
           "This appendix lists the environment variables that HARPOR reads and the private files that hold keys, "
           "tokens and settings. The chapters give the context of each one.", "",
           "## Environment variables", "", "| Name | Default | Read by | Meaning |", "|---|---|---|---|"]
    for tag, n, d, r, m in sorted(merged.values(), key=lambda x: x[1].lower()):
        out.append("| `%s` | %s | %s | %s |" % (n, cell(d), cell(r), cell(m)))
    out += ["", "## Private files and folders", "", "| Path | Mode | Content |", "|---|---|---|"]
    for tag, p, mo, c in sorted(pm.values(), key=lambda x: x[1].lower()):
        out.append("| `%s` | %s | %s |" % (p, cell(mo), cell(c)))
    out.append("")
    return "\n".join(out), len(merged), len(pm)


def commands_appendix(data):
    rows = rows_of(data, "commands", 3)
    seen = OrderedDict()
    for tag, (cmd, where, what) in rows:
        k = norm(cmd)
        if k and (k not in seen or len(what) > len(seen[k][3])):
            seen[k] = (tag, k, where, what)
    out = ["# Commands", "",
           "This appendix lists the commands of HARPOR: the setup scripts, the stage commands that the job runner "
           "starts, the agent's helpers and the tools for the owner. J is the job folder.", "",
           "| Command | Runs in | What it does | Ch. |", "|---|---|---|---|"]
    for tag, c, w, wh in sorted(seen.values(), key=lambda x: (ORDER.index(x[0]) if x[0] in ORDER else 99)):
        out.append("| `%s` | %s | %s | %s |" % (c.replace("`", ""), cell(w), cell(wh), CHAPTER_OF.get(tag, "")))
    out.append("")
    return "\n".join(out), len(seen)


def constants_appendix(data):
    rows = rows_of(data, "constants", 4)
    by_file = OrderedDict()
    seen = set()
    for tag, (name, value, file, meaning) in rows:
        n = norm(name)
        f = norm(file).replace("`", "")
        f = re.sub(r":\d+(-\d+)?$", "", f)
        if not n:
            continue
        key = (n, f)
        if key in seen:
            continue
        seen.add(key)
        by_file.setdefault(f or "(file not given)", []).append((n, value, meaning, tag))
    out = ["# Constants", "",
           "This appendix lists the named constants of the code, grouped by file, with their values. The chapter in "
           "the last column explains how each one is used.", ""]
    for f in sorted(by_file, key=lambda x: x.lower()):
        out += ["## " + f, "", "| Name | Value | Meaning | Ch. |", "|---|---|---|---|"]
        for n, v, m, tag in sorted(by_file[f], key=lambda x: x[0].lower()):
            out.append("| `%s` | %s | %s | %s |" % (n.replace("`", ""), cell(v), cell(m), CHAPTER_OF.get(tag, "")))
        out.append("")
    return "\n".join(out), len(seen)


def glossary_appendix(data):
    rows = rows_of(data, "terms", 2)
    merged = OrderedDict()
    for tag, (term, meaning) in rows:
        k = norm(term).lower()
        if k and k not in merged:
            merged[k] = (norm(term), meaning, tag)
    out = ["# Glossary", "",
           "This appendix explains the terms that the chapters use. A term in a monospaced font is a name in the code.",
           "", "| Term | Meaning | Ch. |", "|---|---|---|"]
    for k in sorted(merged, key=lambda x: x.strip("`").lower()):
        t, m, tag = merged[k]
        tt = t if not re.search(r"[_./]|^[a-z]+[A-Z]", t) or t.startswith("`") else "`%s`" % t
        out.append("| %s | %s | %s |" % (cell(tt), cell(m), CHAPTER_OF.get(tag, "")))
    out.append("")
    return "\n".join(out), len(merged)


def main(src, out):
    data = load(src)
    os.makedirs(out, exist_ok=True)
    for fn, (text, *counts) in [("app_a_files.md", files_appendix(data)), ("app_b_env.md", env_appendix(data)),
                                ("app_c_commands.md", commands_appendix(data)),
                                ("app_d_constants.md", constants_appendix(data)),
                                ("app_e_glossary.md", glossary_appendix(data))]:
        open(os.path.join(out, fn), "w", encoding="utf-8").write(text)
        print(fn, counts)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
