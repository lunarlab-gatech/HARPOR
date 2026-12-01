"""Style and format lint for the chapter Markdown files.

    python3 lint.py FILE.md [...]      prints counts and the first examples of each problem
"""

import re
import sys

BANNED = [
    (r"\bshould\b", "should"), (r"\bmay\b", "may"), (r"\bmight\b", "might"), (r"\bensures?\b", "ensure"),
    (r"\bensured\b", "ensure"), (r"\bsimply\b", "simply"), (r"\bcrucial(ly)?\b", "crucial"),
    (r"worth noting", "worth noting"), (r"under the hood", "under the hood"), (r"\belegant", "elegant"),
    (r"\bhonest", "honest"), (r"precisely speaking", "precisely speaking"), (r"\bseamless", "seamless"),
    (r"\brobust", "robust"), (r"\bleverag", "leverage"), (r"\bdelve", "delve"), (r"\butiliz", "utilize"),
    (r"\bsince\b", "since"), (r"\bdiscontinu", "discontinue"), (r"\ballows?\b", "allow"),
    (r"\b(do|does|did|is|are|was|were|has|have|had|can|could|would|wo|ca)n't\b", "contraction"),
    (r"\b(it|that|there|what|he|she|they|we|you)'(s|re|ll|ve|d)\b", "contraction"),
    (r"—", "em dash"), (r"\bhas been\b|\bhave been\b|\bhad been\b", "perfect tense"),
    (r"\b(is|are|was|were) (\w+ing)\b", "progressive?"),
]


def strip_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "X", text)
    return text


def sentences(par):
    par = re.sub(r"\s+", " ", par)
    # protect abbreviations and numbers
    par = re.sub(r"\b(e\.g|i\.e|etc|vs|Sec|Fig|Eq|approx|No)\.", lambda m: m.group(0).replace(".", "<dot>"), par)
    par = re.sub(r"(\d)\.(\d)", r"\1<dot>\2", par)
    out = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", par)
    return [s.replace("<dot>", ".") for s in out if s.strip()]


def lint(path):
    raw = open(path, encoding="utf-8").read()
    words_total = len(re.findall(r"\S+", raw))
    issues = {}

    def add(kind, ex):
        issues.setdefault(kind, []).append(ex)

    # format checks on raw lines
    in_code = False
    for n, line in enumerate(raw.split("\n"), 1):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            if len(line) > 90:
                add("code line > 90", "%d: %s" % (n, line[:60]))
            continue
        if line.strip().startswith("|") and not re.match(r"^\s*\|[\s:|-]+\|?\s*$", line):
            cells = line.strip().strip("|").split("|")
            ticks = line.count("`")
            if len(cells) > 5:
                add("table > 5 columns", "%d: %d cells" % (n, len(cells)))
            if ticks % 2:
                add("odd backticks in table row", "%d" % n)
        if re.search(r";", re.sub(r"`[^`]*`", "", line)) and not line.strip().startswith("|"):
            add("semicolon", "%d: %s" % (n, line.strip()[:80]))
        if re.match(r"^#{1,4}\s+\d", line):
            add("numbered heading", "%d: %s" % (n, line))
    text = strip_code(raw)
    for pat, name in BANNED:
        for m in re.finditer(pat, text, flags=re.I if name not in ("since",) else re.I):
            s = text[max(0, m.start() - 50): m.end() + 40].replace("\n", " ")
            add(name, s)
    # sentence length, outside tables, headings and lists' code
    long_count = 0
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.split("\n") if not l.strip().startswith("|") and not l.startswith("#")]
        b = " ".join(re.sub(r"^\s*([-*]|\d+\.)\s+", "", l) for l in lines)
        for s in sentences(b):
            nw = len(s.split())
            if nw > 25:
                long_count += 1
                add("sentence > 25 words", "(%d) %s" % (nw, s[:120]))
    print("== %s: %d words" % (path.split("/")[-1], words_total))
    for kind, exs in sorted(issues.items(), key=lambda kv: -len(kv[1])):
        print("  %-28s %4d   e.g. %s" % (kind, len(exs), exs[0][:110]))
    return issues


if __name__ == "__main__":
    for p in sys.argv[1:]:
        lint(p)
