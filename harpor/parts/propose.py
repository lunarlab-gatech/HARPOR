"""The part list of an articulated object: from the job's VLM or from the user (README.md note 10).

Runs in envs/sam3d through `python -m harpor.parts.stage propose` and writes run/proposal.json:

  {source: vlm|user, agent, model, noun, base, parts: [{name, parent, joint, count, axis_hint}],
   requirements: [{part, joint, text, range, source}], warnings, seconds}

The VLM is the job's agent model (tools.MODELS). Opus is Claude Opus 5.5 and Fable is Claude Fable
5.2, both through the anthropic SDK with the same request (beta messages with the server-side refusal
fallback, as claude_agent; the job's effort, else high; both always think and take no temperature). Astra is
GPT-6-Astra through the OpenAI Responses API, called with urllib (no openai
SDK is installed). Both get view 0's photo (run/input/images, as JPEG, at most 1024 px) and a prompt
that asks for one JSON object. parse() takes the first JSON object of the answer; an answer that does
not parse or validate is asked again once, with the reason.

validate() is the rule for every list, the VLM's and the user's: 1 to 12 parts, unique slugs
(sam3_masks.slug) that differ from the noun's and from "world" (joints.WORLD, the parent of a fixed
base), every parent in the list, exactly one root, which is the base, and no loops. The prompt asks for
whole rigid pieces (a chair's seat and backrest are one part) and for a base name that SAM 3 can find apart
from the parts: part_masks
segments the base too, and the face vote uses its masks as evidence for the faces that do not move.
joint is revolute, prismatic, fixed or unknown; count is how many identical parts the name covers
(the face vote numbers them); axis_hint is a few words on where the hinge or slide is. validate()
returns only these fields, since the web page's round trip carries no others. Names and texts lose
their control and format characters (a terminal escape, a right-to-left mark), since the stage log
prints them.

requirements say what the built model must do (paper Eq. 2; harpor.parts.stage finish expands them to
the found links). Each part that is not fixed has one, so the base has none: text, a few words on the
motion; range, the full travel in degrees (revolute) or cm (prismatic), or None; and source, vlm or default.
The VLM answers motion and range per part, and requirements_from() keeps them only within the limits. A
user's list gets default_requirements(): the default text and no range. confirm() keeps the
requirement of a part with the same name (by slug, so a change of case keeps it, as the page keeps the
axis hint) and joint, under the confirmed name, and gives any other part the default (reconcile).
A requirement of joint unknown takes either moving joint.

The API key comes from the key file (the line of the agent's provider) into memory only. It is never
printed or stored: the VLM's answer passes through agent_step.scrub with every key of the file
(controller.read_keys) as soon as it arrives, before it is parsed or cut, with its JSON escapes of
plain characters written out first (unescape), so that a key spelt with escapes is found too. So do
every output and every error message; the API errors report only their kind or HTTP status, because
an error body can quote the key.
"""

import json
import time
from pathlib import Path

from harpor.agent import vlm
from harpor.agent.tools import MODELS
from harpor.fileio import write_json
from harpor.parts.joints import WORLD
from harpor.stage_a.sam3_masks import slug
from harpor.webapp.steps import KEY_VAR

JOINTS = ("revolute", "prismatic", "fixed", "unknown")
MAX_PARTS, MAX_COUNT, MAX_NAME, MAX_HINT = 12, 8, 40, 120
MAX_RANGE = 720  # degrees, or cm for a slide
TEXT = {"revolute": "turns about its hinge or axle", "prismatic": "slides along its track",
        "unknown": "moves relative to its parent"}

PROMPT = """The photo shows a {noun}. We are building a simulation model of this {noun} in which its moving parts can move.

List the parts of the {noun} that move relative to its main body, such as doors, drawers, lids, flaps, turning knobs or wheels. Use what you can see in the photo. A part is the whole rigid piece that moves as one, with every rigid piece fixed to it: handles, hinges, feet and trim move with their part and are not parts of their own, and the seat, backrest and armrests of an office chair turn together as one part, "seat and backrest". Include small moving parts too, such as casters, levers and buttons. If nothing moves, give an empty list.

Answer with one JSON object and nothing else:
{{"base": "<the main body, which does not move, as a short noun phrase>",
 "parts": [{{"name": "<short noun phrase>", "parent": "<the base, or the other part that this part is attached to>",
            "joint": "revolute or prismatic or fixed or unknown", "count": <how many such parts the {noun} has>,
            "axis_hint": "<where the hinge or slide is and which way the part moves, in a few words>",
            "motion": "<what the part does when someone uses it, in a few words>",
            "range": <the full travel of the part from one end to the other, in degrees when it turns and in cm when it slides, or null>}}]}}

Rules:
- A name is 1 to 4 words that an image segmentation model can find in the photo, such as "drawer", "glass door" or "lid", and it covers the whole part. Names differ from each other and from "{noun}".
- Name the base the same way, as what stays still when the parts move, so that the model can find it apart from them: "chair base" for an office chair whose seat turns.
- Identical parts get one entry with a count ("drawer", count 3). Give parts separate names only when they differ ("top drawer" and "bottom door").
- revolute: the part turns about a hinge or axle (door, lid, flap, knob, a turning seat). prismatic: the part slides (drawer, sliding door). unknown: you cannot tell.
- A part has one joint. A part that moves about two different axes is two parts, the second attached to the first: a swivel caster is a "caster fork" that turns on the base and a "caster wheel" that spins in the fork. When a part both turns and slides along one axis, give its main motion.
- Look at each caster in the photo. A fixed caster has no fork that turns: its wheel spins on a bracket fixed to the base, so it is one part attached to the base. Carts and hoppers often have two swivel casters and two fixed ones. List the two kinds separately, each with its own count: "swivel wheel" attached to "caster fork", and "fixed wheel" attached to the base. Each fork holds one wheel, so the fork's count equals the swivel wheels' count. A fork swivels about a vertical axis through its mount on the base, and its wheel's axle trails a short distance behind that axis. The axles of the fixed wheels are parallel.
- range is a number without units: 90 for a door that opens a quarter turn, 360 for a seat that turns all the way round, 40 for a drawer that pulls out 40 cm. Give null for a fixed part, and when you cannot tell.
- At most {most} parts."""


def _slug(name):
    try:
        return slug(name)
    except SystemExit as e:  # slug() is the CLI's check
        raise ValueError(str(e)) from None


def _words(s):
    """s on one line, its words one space apart, without control and format characters."""
    return " ".join("".join(c for c in s if c.isprintable() or c.isspace()).split())


def validate(parts, noun=None):
    """The part list in its normal form, the base first: [{name, parent, joint, count, axis_hint}].
    parts: a list of dicts. Missing joints are "unknown", missing counts 1; the base gets joint "fixed"
    and count 1, and every parent is written as its part's name. Raises ValueError with the reason when
    the list breaks a rule (see the module docstring)."""
    if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_PARTS:
        raise ValueError(f"a part list has 1 to {MAX_PARTS} parts")
    noun_slug = _slug(noun) if noun else None
    out, by_slug = [], {}
    for p in parts:
        if not isinstance(p, dict):
            raise ValueError(f"a part is an object with a name, not {p!r}")
        name = p.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("every part needs a name")
        name = _words(name)
        if len(name) > MAX_NAME:
            raise ValueError(f"part name {name!r} is longer than {MAX_NAME} characters")
        s = _slug(name)
        if s in by_slug:
            raise ValueError(f"parts {by_slug[s]['name']!r} and {name!r} give the same name {s!r}")
        if s == noun_slug:
            raise ValueError(f"part {name!r} has the name of the whole object; call its main body '{noun} body'")
        if s == WORLD:
            raise ValueError(f'part {name!r}: "{WORLD}" is reserved for the world that a fixed base hangs from')
        parent = p.get("parent")
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f"part {name!r}: the parent is a part name")
        joint = p.get("joint") or "unknown"
        if not isinstance(joint, str) or joint.strip().lower() not in JOINTS:
            raise ValueError(f"part {name!r}: joint is one of {', '.join(JOINTS)}, not {joint!r}")
        count = p.get("count")
        count = 1 if count is None else count
        if isinstance(count, float) and count.is_integer():
            count = int(count)
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
            raise ValueError(f"part {name!r}: count is a whole number from 1 to {MAX_COUNT}")
        hint = p.get("axis_hint")
        hint = _words(hint)[:MAX_HINT] if isinstance(hint, str) else None
        parent = _words(parent) if parent else ""
        rec = {"name": name, "parent": parent or None, "joint": joint.strip().lower(), "count": count,
               "axis_hint": hint or None}
        by_slug[s] = rec
        out.append(rec)
    roots = [p["name"] for p in out if p["parent"] is None]
    if len(roots) != 1:
        raise ValueError(f"exactly one part, the base, has no parent; here {len(roots)} have none: {roots}")
    for p in out:
        if p["parent"] is not None:
            ps = _slug(p["parent"])
            if ps not in by_slug:
                raise ValueError(f"part {p['name']!r}: its parent {p['parent']!r} is not in the list")
            if ps == _slug(p["name"]):
                raise ValueError(f"part {p['name']!r} is its own parent")
            p["parent"] = by_slug[ps]["name"]
    for p in out:
        seen, q = set(), p
        while q["parent"] is not None:
            if q["name"] in seen:
                raise ValueError(f"the parents of {p['name']!r} form a loop")
            seen.add(q["name"])
            q = by_slug[_slug(q["parent"])]
    root = by_slug[_slug(roots[0])]
    root.update(joint="fixed", count=1)
    return [root] + [p for p in out if p is not root]


def _range(r):
    """r as a float when it is a finite number above 0 and at most MAX_RANGE, else None."""
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 < r <= MAX_RANGE:
        return None  # NaN and inf fail the comparison too
    return float(r)


def _requirement(part, source, motion=None, span=None):
    """The requirement of a part of validate()'s list (see the module docstring). motion and span: the VLM's
    answer fields, kept only within the limits."""
    text = _words(motion)[:MAX_HINT] if isinstance(motion, str) else ""
    return {"part": part["name"], "joint": part["joint"], "text": text or TEXT[part["joint"]], "range": _range(span),
            "source": source}


def requirements_from(items, parts):
    """The requirements of a VLM answer: items, its "parts" objects; parts, validate()'s list of them. A
    part takes the motion and range of the item of its name; the fixed parts get none."""
    said = {_words(p["name"]): p for p in items if isinstance(p, dict) and isinstance(p.get("name"), str)}
    out = []
    for p in parts:
        if p["joint"] != "fixed":
            item = said.get(p["name"], {})
            out.append(_requirement(p, "vlm", item.get("motion"), item.get("range")))
    return out


def default_requirements(parts):
    """The requirements of a list without the VLM's answer fields (the user's): the default text, no range."""
    return [_requirement(p, "default") for p in parts if p["joint"] != "fixed"]


def reconcile(parts, old):
    """The requirements of a confirmed list parts: a part keeps the one of old with its name's slug and
    its joint, under its confirmed name; any other part gets the default. old: the proposal's
    requirements, None in an older proposal."""
    kept = {(_slug(r["part"]), r["joint"]): r for r in old or []}
    out = []
    for p in parts:
        if p["joint"] != "fixed":
            r = kept.get((_slug(p["name"]), p["joint"]))
            out.append({**r, "part": p["name"]} if r else _requirement(p, "default"))
    return out


def not_json(text):
    """Why the first JSON object of an answer does not decode, else None (vlm.not_json, with the hint for range)."""
    why = vlm.not_json(text)
    return f"{why}; a number such as range takes no units" if why else None


def parse(text):
    """The first JSON object in text (vlm.parse). ValueError when there is none."""
    try:
        return vlm.parse(text)
    except ValueError:
        raise ValueError(not_json(text) if "{" in text else "the answer holds no JSON object") from None


def from_answer(text, noun):
    """(parts, warnings) from a VLM answer {base, parts}: the base becomes the root, a part without a
    parent (or with the noun as parent) hangs from the base, a base named like the noun becomes
    "<noun> body", and a part that repeats the base is dropped. Then validate(). ValueError when the
    answer cannot be used; when the answer's object does not decode, parse() may give an object inside
    it, so the reason is the decode error."""
    d = parse(text)
    base = d.get("base")
    if not isinstance(base, str) or not base.strip():
        raise ValueError(not_json(text) or 'the answer has no "base"')
    items = d.get("parts") or []
    if not isinstance(items, list) or not all(isinstance(p, dict) for p in items):
        raise ValueError('"parts" is not a list of objects')
    warnings, said = [], _words(base)
    if _slug(said) == _slug(noun):
        base = f"{noun} body"
        warnings.append(f"the base {said!r} has the name of the object; it is called {base!r}")
    top = {_slug(said), _slug(noun), _slug(base)}
    parts = [{"name": base, "parent": None, "joint": "fixed"}]
    for p in items:
        p = dict(p)
        if isinstance(p.get("name"), str) and p["name"].strip() and _slug(p["name"]) in top:
            warnings.append(f"the part {p['name']!r} repeats the base; left out")
            continue
        parent = p.get("parent")
        if not isinstance(parent, str) or not parent.strip() or _slug(parent) in top:
            p["parent"] = base
        parts.append(p)
    if len(parts) > MAX_PARTS:
        warnings.append(f"{len(parts) - 1} parts listed; the first {MAX_PARTS - 1} are kept")
        parts = parts[:MAX_PARTS]
    if len(parts) == 1:
        warnings.append("no moving part was listed")
    return validate(parts, noun), warnings


def propose_vlm(noun, image, agent, key, client=None, keys=(), effort=None):
    """The proposal of the job's VLM for the photo at image. agent: astra, opus or fable (MODELS); effort: the job's
    (vlm.EFFORT without one). Every answer is scrubbed of key and keys (the other keys of the key file) before anything
    reads it."""
    from harpor.webapp.agent_step import scrub

    if agent not in KEY_VAR:
        raise SystemExit(f"the VLM is {', '.join(KEY_VAR)}, not {agent!r}")
    t0, photo = time.time(), vlm.jpeg(image)
    prompt, extra = PROMPT.format(noun=noun, most=MAX_PARTS - 1), ""
    for attempt in (1, 2):
        text = (vlm.ask_astra(key, prompt + extra, photo, effort=effort) if agent == "astra"
                else vlm.ask_claude(key, prompt + extra, photo, client, MODELS[agent], effort=effort))
        text = scrub(vlm.unescape(text), [key, *keys])
        try:
            parts, warnings = from_answer(text, noun)
            break
        except ValueError as e:
            if attempt == 2:
                raise SystemExit(f"the VLM gave no usable part list twice; the second time: {e}") from None
            extra = f"\n\nYour previous answer could not be used: {e}. Answer with the JSON object only."
    return {"source": "vlm", "agent": agent, "model": MODELS[agent], "effort": vlm.openai_effort(effort)
            if agent == "astra" else (effort or vlm.EFFORT), "noun": noun, "base": parts[0]["name"], "parts": parts,
            "requirements": requirements_from(parse(text).get("parts") or [], parts), "warnings": warnings,
            "seconds": round(time.time() - t0, 1), "attempts": attempt, "answer": text[:4000]}


def propose_user(job):
    """The proposal of the list the user typed (job.json parts.list)."""
    from harpor.webapp import steps

    items = job["parts"]["list"]
    if not items:
        raise SystemExit("the job has no part list; type the parts")
    try:
        parts = validate(items, job["prompt"])
        agent = steps.agent(job)
    except ValueError as e:
        raise SystemExit(f"the part list: {e}") from None
    return {"source": "user", "agent": agent, "model": None, "noun": job["prompt"], "base": parts[0]["name"],
            "parts": parts, "requirements": default_requirements(parts), "warnings": [], "seconds": 0.0}


def run(job_dir, key_file=None, agent=None, client=None, effort=None):
    """Write J/run/proposal.json: the user's list when the job's parts mode is "user" or its agent is
    "none", else the VLM's (the key from key_file, at effort, by default the job's: steps.effort), with its
    requirements."""
    from harpor.agent import controller
    from harpor.stage_a.mvsam3d import view_names
    from harpor.webapp import steps
    from harpor.webapp.agent_step import scrub

    J = Path(job_dir)
    job = steps.job(J)
    agent = agent or steps.agent(job)
    mode = steps.parts_mode(job)
    keys = controller.read_keys(key_file) if key_file and Path(key_file).is_file() else []
    out = J / "run" / "proposal.json"
    out.unlink(missing_ok=True)
    try:
        if mode == "user" or agent == "none":
            proposal = propose_user(job)
        else:
            if not key_file or not Path(key_file).is_file():
                raise SystemExit("the VLM's part list needs --key-file")
            key = vlm.read_key(key_file, agent)
            if not key:
                raise SystemExit(f"the key file has no {KEY_VAR[agent]} line")
            view0 = view_names(J / "run")[0]
            proposal = propose_vlm(job["prompt"], J / "run" / "input" / "images" / f"{view0}.png", agent, key, client,
                                   keys, effort=effort or steps.effort(job))
    except SystemExit as e:
        raise SystemExit(scrub(str(e.code), keys)) from None
    proposal = scrub({**proposal, "mode": mode}, keys)
    write_json(out, proposal)
    print(f"proposal ({proposal['source']}{', ' + proposal['model'] if proposal.get('model') else ''}): "
          f"base {proposal['base']!r}, {len(proposal['parts']) - 1} moving parts -> {out}")
    for p in proposal["parts"][1:]:
        print(f"  {p['name']} > {p['parent']} : {p['joint']}" + (f" x{p['count']}" if p["count"] > 1 else "")
              + (f" ({p['axis_hint']})" if p["axis_hint"] else ""))
    for r in proposal["requirements"]:
        print(f"  requirement of {r['part']}: {r['text']}" + (f", range {r['range']:g}" if r.get("range") else "")
              + f" ({r['source']})")
    for w in proposal["warnings"]:
        print(f"  warning: {w}")
    return proposal


def confirm(job_dir, parts):
    """Rewrite J/run/proposal.json with the list the user confirmed (the "VLM proposes, I edit" mode):
    parts goes through validate() (its ValueError passes on), its requirements through reconcile(), and
    the record gains confirmed and edited. Returns it."""
    from harpor.webapp import steps

    J = Path(job_dir)
    job = steps.job(J)
    f = J / "run" / "proposal.json"
    proposal = json.loads(f.read_text())
    parts = validate(parts, job["prompt"])
    proposal.update(base=parts[0]["name"], parts=parts, requirements=reconcile(parts, proposal.get("requirements")),
                    edited=parts != proposal.get("parts"), confirmed=True)
    write_json(f, proposal)
    return proposal
