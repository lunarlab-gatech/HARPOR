"""Helper commands export_glb, review, checkpoint and finish (README.md note 5), and add_part, set_joint,
move_faces, review_articulation and simulate of the articulation mode (note 10).

The agent calls them by name inside its container. The client in bin/ sends each command line to the
controller's tool server (server.py), which runs this module on the host. The host-only control
folder holds the events and the clock record. The events are the record of what the helpers did:
exports, reviews, joints, checkpoints and finish, each with a sha256 of the GLB or the .blend. The
controller trusts them and not the agent-writable copies in work/. Each command prints about 20 lines
at most and writes details to files under work/. Every command but finish ends with the seconds left
before the deadline, also when it fails, but not after a usage error. Paths in output and events are
relative to work/, so they read the same on the host and in the container.

set_joint, add_part, move_faces, review_articulation and simulate work only in the articulation mode. Blender in the
agent's SIF has no trimesh and cannot see harpor/parts, so the joint checks (harpor.parts.joints), the joint motions
and the penetration test run here on the host, and the Blender scripts only store the joint and render. simulate runs
the host's own check of a candidate (harpor.agent.validate): the joints, the surface against the original, the
clearance of each hinge and slide, and MuJoCo. Like export_glb it runs outside the time budget (OFF_CLOCK).

A session with rounds runs them with controller.run_rounds, each with a new agent. The
round_start event begins one, and the deadline, the finish that ends a round and its deliverable come
from the events since then (round_events). In a planning round (kind replan) every helper is refused.

These helpers run on the host but act on a folder the agent controls. So they read and write work/
without following symlinks: folders must be real folders, new files are created exclusively, and
reads take regular files only. Files written after a wait, during an export or a render, go through a
descriptor of their folder (folder, new_folder), since the agent can swap the folder for a link meanwhile.

Blender writes each export and its report into control/staging/. The host reads and hashes them, moves them into
control/exports/, which the agent's containers never see and the helpers' Blender sees read-only, and only then
gives the agent its copies in work/exports/ (export_glb). review, review_articulation and simulate read the host's
copy (host_copy); checkpoint, finish and the controller check the agent's copy against the logged sha256. Agent text
that the host stores, the reason and limitations of finish and the defect of checkpoint, is kept as one line of
printable characters (printable).

Environment: HARPOR_WORK, HARPOR_CONTROL (default: work/../control; both are resolved), HARPOR_BLENDER
(default blender, split like a shell) and, for simulate, HARPOR_MUJOCO (the python of envs/mujoco, split
like a shell; without it simulate reports sim_unavailable).
"""

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from harpor.fileio import write_json

BLENDER_SCRIPTS = Path(__file__).resolve().parent / "blender"
# The agents' models, here because this module needs only the standard library: claude_agent, the
# controller, harpor.agent.vlm, harpor.parts.propose and the web app's key check all read them. Codex runs
# CODEX_MODEL (GPT-6.2-Astra). The claude agent runs
# CLAUDE_MODEL (Claude Opus 5.5) by default, or FABLE_MODEL (Claude Fable 5.2).
CODEX_MODEL, CLAUDE_MODEL, FABLE_MODEL = "gpt-6.2-astra", "claude-opus-5-5", "claude-fable-5-2"
CLAUDE_MODELS = (CLAUDE_MODEL, FABLE_MODEL)  # the models that the claude agent takes
# The web app's agents (steps.AGENTS, without "none") and the model of each one. The same model also
# lists the parts (harpor.parts.propose) and judges the physics (physics_review).
MODELS = {"astra": CODEX_MODEL, "opus": CLAUDE_MODEL, "fable": FABLE_MODEL}
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # Claude's effort levels
FALLBACK_BETA = "server-side-fallback-2026-07-01"  # Claude's server-side refusal fallback
TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
# USD per million tokens of the models that can serve a turn: the claude agent's models and the refusal
# fallbacks that "default" picks for them (Claude Opus 5, Claude Opus 4.8). cache_creation_input_tokens
# is the 5-minute write (1.25x input), cache_creation_1h the 1-hour write (2x input). A model not listed
# is priced as the dearest one.
PRICES = {
    CLAUDE_MODEL: {"input_tokens": 4.0, "output_tokens": 20.0, "cache_read_input_tokens": 0.20,
                   "cache_creation_input_tokens": 5.0, "cache_creation_1h": 8.0},
    FABLE_MODEL: {"input_tokens": 8.0, "output_tokens": 40.0, "cache_read_input_tokens": 0.20,
                  "cache_creation_input_tokens": 10.0, "cache_creation_1h": 16.0},
    "claude-opus-5": {"input_tokens": 5.0, "output_tokens": 25.0, "cache_read_input_tokens": 0.50,
                      "cache_creation_input_tokens": 6.25, "cache_creation_1h": 10.0},
    "claude-opus-4-8": {"input_tokens": 5.0, "output_tokens": 25.0, "cache_read_input_tokens": 0.50,
                        "cache_creation_input_tokens": 6.25, "cache_creation_1h": 10.0},
}
EXPORT_TIMEOUT_S = 180.0
# simulate as a whole, its export included, stays under Claude's 300 s command limit (claude_agent), so that a
# helper left running cannot hold the tool server; its check gets what the export left, at least SIMULATE_MIN_S
SIMULATE_TIMEOUT_S, SIMULATE_MIN_S = 270.0, 30.0
OFF_CLOCK = {"export": EXPORT_TIMEOUT_S, "simulate": SIMULATE_TIMEOUT_S}  # {kind: cap of one run} of the helpers
# whose <kind>_started and <kind>_done events move the deadline
MAX_EXCLUDED_S = 600.0  # cap on the export and simulate time that moves the deadline
REVIEW_TIMEOUT_S = 300.0  # render only
SET_JOINT_TIMEOUT_S = 120.0
ADD_PART_TIMEOUT_S = 180.0  # one Blender run of add_part or move_faces
MAX_PLANES = 6  # of one add_part: a box
MAX_FACES_BYTES = 64 << 20  # an add_part --faces file
MAX_TINTS = 4  # links that one review colors
VERDICTS = {"refinement": ("complete", "unchanged", "needs_review"),
            "articulation": ("articulated", "unchanged", "needs_review")}
MAX_LIMITATIONS = 3
MAX_DETAIL_VIEWS = 4
MAX_READ_BYTES = 2 << 30
RECEIPT = re.compile(r"[ra]\d{3}-[0-9a-f]{12}")  # r: review, a: review_articulation
REVIEW_EVENTS = ("review", "review_articulation")
AXIS_TOLERANCE = 1e-3  # a set_joint axis this close to unit length is normalized
MAX_JOINT_ROWS = 15
MAX_REVIEW_ROWS = 11
MAX_SIMULATE_ROWS, MAX_SIMULATE_FINDINGS = 8, 6  # simulate's requirement rows and finding rows
STATES, MIN_STATES, MAX_STATES = 3, 2, 5  # review_articulation --states
ORBIT_AZIMUTHS = (-45.0, 45.0)  # degrees from the front (view 0's side), 25 degrees up
SAMPLES = 2000  # surface samples per moving link
DEPTH_TOLERANCE = 0.005  # of the object's diagonal: the cut faces touch at rest, which is not penetration
THIN_TOLERANCE = 0.25  # of a link's thinnest obb extent: a sample inside a thin link is at most half as deep
# A hole whose rim spans at most this share of its link's diagonal gets a lid in the check's copy (close_holes). The
# owner chose this on 2026-11-26: MV-SAM3D meshes can have small holes (a 28 cm hole in a 2.7 m dumpster), and a real
# opening, such as a container's mouth, is larger than this.
MAX_HOLE = 0.2
# Rays of trimesh's contains test run near +x: the box of a ray along an axis meets few triangle boxes in
# the rtree, so the pure-Python test is about 50 times faster than with trimesh's default diagonal.
RAY = (1.0, 0.0123, 0.0071)
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW  # a real folder, not a link to one
_children = []


def read_file(path, limit=MAX_READ_BYTES):
    """Bytes of a regular file. A final symlink, a FIFO, a device or a file over limit raises OSError."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise OSError(f"{path} is not a regular file of at most {limit} bytes")
        with os.fdopen(os.dup(fd), "rb") as f:
            return f.read(limit + 1)
    finally:
        os.close(fd)


def open_new(path, mode="w", dir_fd=None):
    """A new file for writing. Fails if anything, a symlink included, is already at path. dir_fd: the descriptor
    of the folder that a relative path is in."""
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=dir_fd), mode)


def real_dir(work, name):
    """work/name as a real folder, created if missing. Exits if it is a symlink or a file."""
    d = Path(work) / name
    with contextlib.suppress(FileExistsError):
        d.mkdir()
    if not stat.S_ISDIR(os.lstat(d).st_mode):
        sys.exit(f"{name}/ must be a folder, not a link or a file")
    return d


@contextlib.contextmanager
def folder(path, dir_fd=None):
    """A descriptor of the real folder at path, for the files that a helper writes there after a wait (open_new and
    put with it as dir_fd). It is opened without following a link, so a link that the agent swapped in for the
    folder meanwhile raises OSError and cannot send those files out of work/. dir_fd: as open_new's."""
    fd = os.open(path, DIRECTORY, dir_fd=dir_fd)
    try:
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def new_folder(work, name, sub, command):
    """A descriptor of the new folder work/name/sub, made and opened through a descriptor of work/name (folder). The
    files that a helper writes through it stay in work/, whatever links the agent swaps in for either folder, also
    while Blender renders there. Exits when work/name is not a real folder or sub is there already."""
    try:
        with folder(real_dir(work, name)) as d:
            os.mkdir(sub, dir_fd=d)
            fd = os.open(sub, DIRECTORY, dir_fd=d)
    except FileExistsError:
        sys.exit(f"{name}/{sub} already exists; remove it and run {command} again")
    except OSError:
        sys.exit(f"{name}/ must be a folder, not a link or a file")
    try:
        yield fd
    finally:
        os.close(fd)


def put(fd, name, data):
    """Write data (bytes) as name in the folder of descriptor fd: under a new name (open_new), then moved over name
    with os.replace, which swaps the name itself, so a file or link that the agent put there is replaced, never
    written through."""
    tmp = f".{name}.{os.urandom(6).hex()}"
    with open_new(tmp, "wb", dir_fd=fd) as f:
        f.write(data)
    os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)


def put_json(fd, name, obj):
    """obj as JSON through put, as harpor.fileio.write_json writes it."""
    put(fd, name, json.dumps(obj, indent=2).encode())


def in_work(work, path):
    """A path the agent gave, as /work/... or relative to work, mapped to the host. Exits if it leaves work."""
    p, work = Path(path), Path(work).resolve()
    if p.is_absolute():
        try:
            p = p.relative_to("/work")
        except ValueError:
            sys.exit(f"{path} is outside /work")
    host = (work / p).resolve()
    if not host.is_relative_to(work):
        sys.exit(f"{path} is outside /work")
    return host


def sha256(path):
    return hashlib.sha256(read_file(path)).hexdigest()


@contextlib.contextmanager
def host_file(control, data):
    """The path of a temporary GLB in control/ that holds data, for a check that reads a path: it reads the bytes
    that were hashed, which the agent cannot change."""
    with tempfile.NamedTemporaryFile(dir=control, suffix=".glb") as f:
        f.write(data)
        f.flush()
        yield f.name


def printable(text):
    """text as one line of printable characters, for agent text that the host stores or prints. Tabs, line breaks
    and other whitespace become one space, and every character that str.isprintable refuses is dropped: C0 and C1
    controls and DEL, so ESC and with it every terminal sequence (OSC 52, OSC 0, CSI), format characters such as
    bidi overrides (Cf), surrogates, private-use and unassigned code points. Letters of any script stay. No cap: the
    tool server already caps each argument at 4096 characters (server.MAX_ARG_CHARS)."""
    kept = "".join(c for c in str(text) if c.isspace() or c.isprintable())
    return " ".join(kept.split())


def iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="seconds")


def env_values(path, names):
    """The values of the lines NAME=value of an env file whose NAME is in names, in file order, without
    one pair of quotes around them (as a shell reads them)."""
    values = []
    for line in Path(path).read_text().splitlines():
        name, sep, value = line.partition("=")
        if sep and name in names:
            value = value.strip()
            values.append(value[1:-1] if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"" else value)
    return values


def log_event(control, event, **fields):
    with open(Path(control) / "events.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "event": event, **fields}) + "\n")


def json_lines(text):
    """The JSON objects among the lines of text. Other lines are skipped."""
    for line in text.splitlines():
        with contextlib.suppress(ValueError):
            e = json.loads(line)
            if isinstance(e, dict):
                yield e


def read_jsonl(path):
    """The JSON objects of a JSONL file, read as read_file reads: the Codex agent can write session/, so a link, a
    FIFO or a device there gives nothing, as do other lines and a missing or unreadable file."""
    with contextlib.suppress(OSError):
        yield from json_lines(read_file(path).decode(errors="replace"))


def read_events(control):
    """Events from control/events.jsonl. Lines that do not parse are skipped. A missing file gives none,
    but one that cannot be read raises OSError, so a failed read never looks like an empty log."""
    path = Path(control) / "events.jsonl"
    return list(json_lines(path.read_text(errors="replace"))) if path.exists() else []


def round_events(control):
    """Events since the last round_start; all of them in a session without rounds (controller.run_rounds).

    The finish that ends a round, its deadline and its deliverable come from these. File numbering (_count),
    the export cache, receipts and the result's counts stay global: an earlier round's receipt is still valid
    while its GLB is intact."""
    events = read_events(control)
    start = max((i for i, e in enumerate(events) if e.get("event") == "round_start"), default=-1)
    return events[start + 1:]


def round_info(control):
    """{round, kind} of the last round_start (kind build or repair), else {}."""
    e = next((e for e in reversed(read_events(control)) if e.get("event") == "round_start"), None)
    return {"round": e.get("round"), "kind": e.get("kind")} if e else {}


def write_budget(work, started_at, budget_s, excluded_s=0.0, exports=(), simulations=(), **round_keys):
    """Write work/run_budget.json, the agent's view of the deadline. round_keys: round and kind of the round
    (round_info), none in a session without rounds. Returns the deadline."""
    deadline = started_at + budget_s + excluded_s
    write_json(Path(work) / "run_budget.json", {
        "budget_s": budget_s, "started_at": started_at, "started_at_iso": iso(started_at),
        "deadline": deadline, "deadline_iso": iso(deadline), "excluded_s": excluded_s,
        "exports": list(exports), "export_timeout_s": EXPORT_TIMEOUT_S, "simulations": list(simulations),
        "simulate_timeout_s": SIMULATE_TIMEOUT_S, "max_excluded_s": MAX_EXCLUDED_S, **round_keys,
    })
    return deadline


def start_budget(work, control, started_at, budget_s):
    """Start the clock: control/budget.json is the record, run_budget.json the agent's view."""
    write_json(Path(control) / "budget.json", {"started_at": started_at, "budget_s": budget_s})
    return write_budget(work, started_at, budget_s, **round_info(control))


def _extend_budget(work, control):
    """Rewrite the agent's view from the control record and this round's export and simulate events (OFF_CLOCK),
    never from the view."""
    b = json.loads((Path(control) / "budget.json").read_text())
    events = round_events(control)
    runs = {kind: [{kind: e[kind], "seconds": e["seconds"]} for e in events if e.get("event") == f"{kind}_done"]
            for kind in OFF_CLOCK}
    excluded = min(sum(x["seconds"] for xs in runs.values() for x in xs), MAX_EXCLUDED_S)
    return write_budget(work, b["started_at"], b["budget_s"], excluded, runs["export"], runs["simulate"],
                        **round_info(control))


def time_left(work, control):
    """Seconds before this round's deadline, counted as the controller counts them. Returns (left, budget_s)."""
    budget_s = json.loads((Path(control) / "budget.json").read_text())["budget_s"]
    return max(_extend_budget(work, control) - time.time(), 0.0), budget_s


def _kill_group(p):
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGKILL)
    p.wait()


def _run(cmd, log, timeout, **popen):
    """Run cmd in its own process group and kill the group on timeout or SIGTERM. popen: more arguments of
    subprocess.Popen, such as cwd and env.

    Blender may run inside Apptainer, so the whole group goes, not only the direct child.
    """
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **popen)
    _children.append(p)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        _kill_group(p)
        raise
    finally:
        _children.remove(p)


def run_ok(cmd, log, timeout):
    """True when _run exits 0. A timeout, or a command that does not start, goes to log and gives False."""
    try:
        return _run(cmd, log, timeout) == 0
    except (subprocess.TimeoutExpired, OSError) as e:
        log.write(f"{e}\n")
        return False


def blender_argv(blender, script, *args, blend=None):
    """The command that runs BLENDER_SCRIPTS/script in Blender without a window, with args after "--".
    blend: a .blend to open first, with the auto-run of the scripts stored in it off (the agent wrote
    it). --python-exit-code must come before --python: Blender applies it only to the scripts that
    follow it."""
    return [*blender, "-b", "--factory-startup", *(["--disable-autoexec", str(blend)] if blend else []),
            "--python-exit-code", "1", "--python", str(BLENDER_SCRIPTS / script), "--", *map(str, args)]


def _on_sigterm(signum, frame):
    # No wait here: the interrupted code may hold the child's wait lock.
    for p in list(_children):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
    sys.exit(128 + signum)


def _count(control, event):
    return sum(e.get("event") == event for e in read_events(control))


def host_copy(control, glb):
    """The host's copy of the export glb (work/exports/NNN.glb, or that path relative to work/): control/exports/
    under the same name, the file that the export's Blender wrote. The agent's containers never see it, and the
    helpers' Blender sees it read-only (controller.blender_command)."""
    return Path(control) / "exports" / Path(glb).name


def give(glb, data, report):
    """Give the agent its copies of an export: data at glb (work/exports/NNN.glb) and report at NNN.json.

    Each is put over its own name (put), so a file or link that the agent put there is replaced, never written
    through. The names are the host's, numbered from its events, so a file in the way does not fail an export that
    Blender finished. Both go through one descriptor of exports/ (folder), opened now: the agent may have swapped the
    folder for a link while Blender ran, and a check by path (real_dir) could lose that race. Such a folder fails the
    export."""
    with folder(glb.parent) as fd:
        put(fd, glb.name, data)
        put(fd, glb.with_suffix(".json").name, report)


def export_glb(work, control, blender, blend=None, timeout=EXPORT_TIMEOUT_S):
    """Export the saved .blend to exports/NNN.glb outside the time budget and re-import it to check it.

    Blender writes the GLB and its report into control/staging/, the one folder of control/ that the helpers'
    Blender can write. After Blender exits, the host reads each once, hashes the GLB, moves both into control/exports/
    (host_copy) and only then gives the agent its copies (give). So export_done logs the sha256 of the bytes Blender
    wrote, whatever the agent does in work/exports/ meanwhile, and no later Blender run can change the host's copies,
    whatever links the agent puts in work/ for it to write through. Returns the cached export when the .blend and both
    copies of the last export are unchanged since it ran. Every export_started gets an export_done, also when the
    export fails; ok means that the agent has its copies. Returns (glb, report, cached), glb the agent's copy.
    """
    work = Path(work).resolve()
    exports = real_dir(work, "exports")
    blend = in_work(work, blend or "candidate.blend")
    # A known limit: Blender opens the .blend after this hash, so the agent can swap the file in between. The .blend
    # stays in work/, since Blender resolves the agent's relative // paths against its folder. Only the agent's own
    # export cache suffers: blend_sha256 then names another scene than the export's, whose bytes are still Blender's.
    try:
        blend_sha = sha256(blend)
    except OSError:
        sys.exit(f"{blend.relative_to(work)} is missing or not a regular file; save the scene first")
    done = [e for e in read_events(control) if e.get("event") == "export_done"]
    if done and done[-1]["ok"] and done[-1]["blend_sha256"] == blend_sha:
        glb, host = work / done[-1]["glb"], host_copy(control, done[-1]["glb"])
        with contextlib.suppress(OSError, ValueError):
            # The host's copy is the one the helpers read, the agent's the one checkpoint and finish check.
            if sha256(host) == sha256(glb) == done[-1]["glb_sha256"]:
                return glb, json.loads(read_file(host.with_suffix(".json"), 1 << 20)), True
    n = _count(control, "export_started") + 1
    glb, host = exports / f"{n:03d}.glb", host_copy(control, f"{n:03d}.glb")
    staged = [Path(control) / "staging" / f"{n:03d}{suffix}" for suffix in (".glb", ".json")]
    for d in (staged[0].parent, host.parent):
        d.mkdir(exist_ok=True)
    cmd = blender_argv(blender, "export_glb.py", *staged, blend=blend)
    log_event(control, "export_started", export=n)
    t, ok, glb_sha, rep, why = time.time(), False, None, None, ""
    try:
        for p in staged:  # what an earlier Blender run may have left there, through a link that the agent put in work/
            p.unlink(missing_ok=True)
        with folder(exports) as fd, open_new(glb.with_suffix(".log").name, dir_fd=fd) as log:
            ran = run_ok(cmd, log, timeout)
        if ran:
            data, text = read_file(staged[0]), read_file(staged[1], 1 << 20)
            glb_sha, rep = hashlib.sha256(data).hexdigest(), json.loads(text)
            for p in staged:  # no Blender runs between the read and the move
                os.replace(p, host.with_name(p.name))
            give(glb, data, text)
            ok = True
    except (OSError, ValueError) as e:
        why = f" ({e})"
    finally:
        seconds = min(time.time() - t, timeout)
        log_event(control, "export_done", export=n, seconds=seconds, ok=ok, glb=str(glb.relative_to(work)),
                  blend_sha256=blend_sha, glb_sha256=glb_sha)
        _extend_budget(work, control)
    if not ok:
        sys.exit(f"export {n:03d} failed after {seconds:.1f} s; see {glb.with_suffix('.log').relative_to(work)}{why}")
    return glb, rep, False


def manifest(control):
    """The controller's copy of input/manifest.json, which the agent cannot edit. Its "mode" is "refinement" or
    "articulation"; an older session without one is a refinement."""
    m = json.loads((Path(control) / "manifest.json").read_text())
    return {"mode": "refinement", **m} if isinstance(m, dict) else m


def check_detail(detail):
    """Close-up cameras as [x, y, z, radius, dx, dy, dz] in W. Exits on a bad rig."""
    detail = [list(map(float, d)) for d in detail or []]
    if len(detail) > MAX_DETAIL_VIEWS:
        sys.exit(f"{len(detail)} detail views given; at most {MAX_DETAIL_VIEWS} are allowed")
    for d in detail:
        if len(d) != 7 or not all(map(math.isfinite, d)) or d[3] <= 0 or not any(d[4:]):
            sys.exit(f"bad detail view {d}: give X Y Z RADIUS DX DY DZ with RADIUS > 0 and a nonzero direction")
    return detail


def check_tint(tint, clay):
    """The links that a review colors, each in one flat color (review.py), so that a part shows against the rest:
    at most MAX_TINTS distinct names, and not with clay, which gives every surface one material."""
    tint = list(dict.fromkeys(tint or []))
    if tint and clay:
        sys.exit("--tint and --clay do not go together: clay gives every surface the same gray")
    if len(tint) > MAX_TINTS:
        sys.exit(f"{len(tint)} links to tint; at most {MAX_TINTS} are allowed")
    return tint


def review(work, control, blender, clay=False, detail=(), tint=()):
    """Render the original and the candidate with the same cameras and lights. Returns the receipt. The receipt's
    sha256 and the render are of the host's copy of the export, which the agent cannot change meanwhile. The host
    writes the receipt's folder through descriptors (new_folder): the export and the render take minutes, in which
    the agent can swap reviews/ for a link. tint: the candidate's links to render in one flat color each."""
    work = Path(work).resolve()
    detail, tint = check_detail(detail), check_tint(tint, clay)
    real_dir(work, "reviews")  # checked before the export too, so that a link there costs no export
    glb, _, cached = export_glb(work, control, blender)
    m = manifest(control)
    host = host_copy(control, glb)
    sha = sha256(host)
    receipt = f"r{_count(control, 'review') + 1:03d}-{sha[:12]}"
    out = work / "reviews" / receipt
    with new_folder(work, "reviews", receipt, "review") as fd:
        put_json(fd, "args.json", {
            "root": str(work), "out": str(out), "clay": clay, "views": m["views"], "candidate": str(host),
            "original": str(work / "original" / "original.glb"), "detail": detail, "tint": tint,
        })
        with open_new("blender.log", dir_fd=fd) as log:
            ok = run_ok(blender_argv(blender, "review.py", out / "args.json"), log, REVIEW_TIMEOUT_S)
        if not ok:
            sys.exit(f"review render failed; see {(out / 'blender.log').relative_to(work)}")
        rec = {"receipt": receipt, "glb": str(glb.relative_to(work)), "sha256": sha, "clay": clay, "cached": cached,
               "tint": tint, "sheet": str((out / "sheet.png").relative_to(work)),
               "review": str((out / "review.json").relative_to(work)), "time": time.time()}
        rec["lidar"] = _review_lidar(work, control, fd, out, host, rec)
        put_json(fd, "receipt.json", rec)
    log_event(control, "review", receipt=receipt, glb=rec["glb"], sha256=sha)
    return rec


def _review_lidar(work, control, fd, out, host, rec):
    """The LiDAR part of a review (lidar_geometry.review_outputs): lidar.json and lidar_viewNN.png in the receipt
    folder, through its descriptor, and the summary lines; [] for a session without LiDAR evidence. lidar.json names
    the .blend that the export came from (the newest export_done of that GLB), which lidar_sculpt checks."""
    from harpor.agent import lidar_geometry

    if lidar_geometry.active(control) is None:
        return []
    done = [e for e in read_events(control) if e.get("event") == "export_done" and e.get("glb") == rec["glb"]]
    try:
        view = json.loads(read_file(out / "review.json", 1 << 24))
    except (OSError, ValueError):
        view = None
    m = lidar_geometry.manifest(control)
    files, lines = lidar_geometry.review_outputs(work, control, host, view, {
        "receipt": rec["receipt"], "glb": rec["glb"], "sha256": rec["sha256"],
        "blend_sha256": done[-1].get("blend_sha256") if done else None,
        "max_displacement_m": m["settings"]["max_displacement_m"]})
    for name, data in (files or {}).items():
        put(fd, name, data)
    return lines


def _articulation_only(control, command):
    if manifest(control)["mode"] != "articulation":
        sys.exit(f"{command} works only in the articulation mode")


def glb_joints(data):
    """(joints, mesh node names, glTF dict) of GLB bytes (harpor.parts.joints). Exits when they cannot be read, or
    the nodes form a cycle, which would loop the walks up the tree (J.parents)."""
    from harpor.parts import joints as J

    try:
        if data[:4] != b"glTF" or data[16:20] != b"JSON":
            raise ValueError("not a binary glTF 2.0 file")
        doc = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
        J.parents(doc)
        return J.read_joints(doc), J.mesh_nodes(doc), doc
    except (ValueError, AttributeError, TypeError) as e:
        sys.exit(f"cannot read the joints of the GLB: {e}")


def joint_spec(parent, kind, origin=None, axis=None, lower=None, upper=None):
    """The joint of set_joint's arguments in frame W (harpor.parts.joints). An axis within AXIS_TOLERANCE
    of unit length is normalized. Exits with the reason on a bad argument."""
    from harpor.parts import joints as J

    if kind == "fixed":
        if any(x is not None for x in (origin, axis, lower, upper)):
            sys.exit("a fixed joint takes only --child, --parent and --type")
        return {"version": 1, "frame": "W", "parent": parent, "type": "fixed"}
    if parent == J.WORLD:
        sys.exit("only a fixed joint attaches a part to the world: give --type fixed with --parent world")
    given = {"origin": origin, "axis": axis, "lower": lower, "upper": upper}
    missing = [f"--{k}" for k, v in given.items() if v is None]
    if missing:
        sys.exit(f"a {kind} joint needs {', '.join(missing)}")
    if not all(map(math.isfinite, [*origin, *axis, lower, upper])):
        sys.exit("origin, axis, lower and upper must be finite numbers")
    n = math.sqrt(sum(a * a for a in axis))
    if abs(n - 1) > AXIS_TOLERANCE:
        sys.exit(f"--axis must be a unit vector; its length is {n:.6g}")
    if not lower <= 0 <= upper or not lower < upper:
        sys.exit(f"the range [{lower:g}, {upper:g}] must hold 0 with lower < upper: the part as it is now is the "
                 "pose 0; use type fixed for a part that cannot move")
    if kind == "revolute" and max(-lower, upper) > 2 * math.pi:
        sys.exit("a revolute range is in radians, at most 2 pi each way")
    return {"version": 1, "frame": "W", "parent": parent, "type": kind, "origin": [float(x) for x in origin],
            "axis": [a / n for a in axis], "lower": float(lower), "upper": float(upper)}


def _set_joint_run(work, blender, blend, child, spec, label):
    """Run blender/set_joint.py once on blend. Returns its record, set_joint/<label>.json."""
    d = real_dir(work, "set_joint")
    out, log_path = d / f"{label}.json", d / f"{label}.log"
    if os.path.lexists(out):  # set_joint.py would change the .blend and then fail to write its record
        sys.exit(f"{out.relative_to(work)} already exists; remove it and run set_joint again")
    cmd = blender_argv(blender, "set_joint.py", out, child, json.dumps(spec), blend=blend)
    rec = None
    try:
        with open_new(log_path) as log:
            ok = run_ok(cmd, log, SET_JOINT_TIMEOUT_S)
        if ok:
            rec = json.loads(read_file(out, 1 << 22))
    except FileExistsError:
        sys.exit(f"{log_path.relative_to(work)} already exists; remove it and run set_joint again")
    except (OSError, ValueError):
        pass
    if not isinstance(rec, dict) or not isinstance(rec.get("joints"), dict) or not isinstance(rec.get("links"), list):
        sys.exit(f"set_joint failed; see {log_path.relative_to(work)}")
    return rec


def _problem_key(problem):
    """A problem of harpor.parts.joints.validate as a key: a cycle is its set of links, because validate
    words the same cycle from the first of its links that it meets."""
    m = re.fullmatch(r"the joints form a cycle: (.+)", problem)
    return ("cycle", frozenset(m.group(1).split(" -> "))) if m else problem


def set_joint(work, control, blender, child, spec):
    """Set the joint of child in candidate.blend, or remove it (spec None), then check the joints of the
    whole scene with harpor.parts.joints.validate. A change that adds a problem is undone: the child gets
    its previous joint back. Problems from before the change do not block it. Writes work/joints.json and
    returns it: joints, links, holders, the problems left (all from before), and root, fixed_base and the
    welded loose links when the tree is valid."""
    from harpor.parts import joints as J

    work = Path(work).resolve()
    _articulation_only(control, "set_joint")
    if child == J.WORLD:
        sys.exit(f'"{J.WORLD}" is the fixed base, not a part')
    if spec and spec["parent"] == child:
        sys.exit(f"{child} cannot be its own parent")
    blend = in_work(work, "candidate.blend")
    try:
        sha256(blend)
    except OSError:
        sys.exit("candidate.blend is missing or not a regular file; save the scene first")
    label, action = f"{_count(control, 'joint') + 1:03d}", "set" if spec else "remove"
    try:
        rec = _set_joint_run(work, blender, blend, child, spec, label)
        if not rec.get("ok"):
            sys.exit(str(rec.get("error") or "set_joint failed"))
    except SystemExit as e:
        log_event(control, "joint", child=child, action=action, ok=False, why=str(e.code))
        raise
    joints, links, previous = rec["joints"], rec["links"], rec.get("previous")
    before = dict(joints)
    if previous is None:
        before.pop(child, None)
    else:
        before[child] = previous
    known = {_problem_key(p) for p in J.validate(before, links)}
    problems = J.validate(joints, links)
    added = [p for p in problems if _problem_key(p) not in known]
    if added:
        try:
            _set_joint_run(work, blender, blend, child, previous, label + "_undo")
            undone = f"{child} has no joint again" if previous is None else f"the joint of {child} is back as it was"
        except SystemExit as e:
            undone = f"the undo failed ({e.code}); remove the joint with set_joint --child {child} --remove"
        log_event(control, "joint", child=child, action=action, ok=False, why=added)
        sys.exit(f"refused: {added[0]}" + (f" (and {len(added) - 1} more)" if len(added) > 1 else "") + f"\n{undone}")
    out = {"joints": joints, "links": links, "holders": rec.get("holders") or {}, "problems": problems}
    if joints and not problems:
        root, _, fixed = J.tree(joints, links)
        out.update(root=root, fixed_base=fixed, loose=J.welds(joints, links, root, out["holders"]))
    write_json(work / "joints.json", out)
    log_event(control, "joint", child=child, action=action, ok=True, joint=spec, joints=len(joints),
              blend_sha256=sha256(blend))
    return out


def part_selection(work, faces=None, planes=None, seed=None):
    """(spec, record) of an add_part selection: the SPEC of blender/add_part.py, and what the event log keeps of
    it (a faces file by its path in work and its sha256; planes and seed as given, in W). Exits on a bad one."""
    planes = [list(map(float, p)) for p in planes or []]
    if (faces is None) == (not planes):
        sys.exit(f"give the faces of the part: --faces FILE, or --plane (1 to {MAX_PLANES} times) with --seed")
    if faces is not None:
        if seed is not None:
            sys.exit("--seed goes with --plane; a --faces file is the whole selection")
        path = in_work(work, faces)
        try:
            data = read_file(path, MAX_FACES_BYTES)
        except OSError:
            sys.exit(f"{faces} is missing, not a regular file, or over {MAX_FACES_BYTES >> 20} MB; save the polygon "
                     "indices with numpy.save")
        return {"faces": str(path)}, {"faces": str(path.relative_to(Path(work).resolve())),
                                      "sha256": hashlib.sha256(data).hexdigest()}
    if len(planes) > MAX_PLANES:
        sys.exit(f"{len(planes)} planes given; at most {MAX_PLANES} are allowed")
    for q in planes:
        if len(q) != 6 or not all(map(math.isfinite, q)) or not any(q[3:]):
            sys.exit(f"bad plane {q}: give PX PY PZ NX NY NZ, a point on the plane and a nonzero normal that points "
                     "to the part's side, in W")
    if seed is None or len(seed) != 3 or not all(map(math.isfinite, seed)):
        sys.exit("--plane needs --seed X Y Z: a point on the part, in W")
    spec = {"planes": planes, "seed": [float(x) for x in seed]}
    return spec, spec


def reserves(control):
    """{reserve: requirement} of control/parts.json: the links that add_part may create, each for a part of the
    part list that the split did not find (harpor.parts.stage)."""
    from harpor.agent import validate

    return {r["reserve"]: r for r in validate.requirements(control)
            if r.get("status") == "not_found" and isinstance(r.get("reserve"), str)}


def _cut_run(work, control, blender, command, event, args, spec, **fields):
    """Run blender/<command>.py once on candidate.blend for add_part or move_faces, with args and the selection
    spec after its OUT.json. The .blend from before is kept as <command>/NNN_before.blend, so the agent can take
    the change back by copying it over candidate.blend, and Blender saves the .blend only when it succeeded. A
    run that fails or that the script refuses logs event with ok False, fields and why, and exits. Returns (the
    script's record, the backup's path in work, the sha256 of the saved .blend); the caller logs the success."""
    blend = in_work(work, "candidate.blend")
    try:
        before = read_file(blend)
    except OSError:
        sys.exit("candidate.blend is missing or not a regular file; save the scene first")
    d = real_dir(work, command)
    label = f"{_count(control, event) + 1:03d}"
    out, log_path, backup = d / f"{label}.json", d / f"{label}.log", d / f"{label}_before.blend"
    rec = None
    try:
        if os.path.lexists(out):  # the script would stop at it, after Blender started
            sys.exit(f"{out.relative_to(work)} already exists; remove it and run {command} again")
        try:
            with folder(d) as fd:
                with open_new(backup.name, "wb", dir_fd=fd) as f:
                    f.write(before)
                with open_new(log_path.name, dir_fd=fd) as log:
                    ok = run_ok(blender_argv(blender, f"{command}.py", out, *args, json.dumps(spec), blend=blend),
                                log, ADD_PART_TIMEOUT_S)
            if ok:
                rec = json.loads(read_file(out, 1 << 22))
        except FileExistsError:
            sys.exit(f"{backup.relative_to(work)} or {log_path.relative_to(work)} already exists; remove them and "
                     f"run {command} again")
        except (OSError, ValueError):
            pass
        if not isinstance(rec, dict) or not isinstance(rec.get("links"), list):
            sys.exit(f"{command} failed; see {log_path.relative_to(work)}")
        if not rec.get("ok"):
            sys.exit(f"refused: {rec.get('error') or command + ' failed'}")
    except SystemExit as e:
        log_event(control, event, **fields, ok=False, why=str(e.code))
        raise
    return rec, str(backup.relative_to(work)), sha256(blend)


def add_part(work, control, blender, name, source=None, faces=None, planes=None, seed=None):
    """Cut the new part name out of the part object source in candidate.blend (blender/add_part.py). name must be
    a reserve of control/parts.json, so a part that the split did not find, and source defaults to that
    requirement's parent. The run is _cut_run's: the .blend from before the cut is kept as
    add_part/NNN_before.blend. Logs a part event with the selection, which is the record of which surface became
    the part, and returns the script's record with requirement, backup and blend_sha256."""
    work = Path(work).resolve()
    _articulation_only(control, "add_part")
    free = reserves(control)
    if name not in free:
        sys.exit(f"{name!r} is not a part to create; " + (f"the requirements reserve {', '.join(sorted(free))}"
                                                           if free else "the split found every part of the list"))
    req = free[name]
    source = source or req.get("parent")
    if not isinstance(source, str) or not source:
        sys.exit("give --source, the part object to cut from")
    if source == name:
        sys.exit(f"{name} cannot be cut from itself")
    spec, selection = part_selection(work, faces, planes, seed)
    fields = {"name": name, "source": source, "requirement": req["id"], "selection": selection}
    rec, backup, sha = _cut_run(work, control, blender, "add_part", "part", [name, source], spec, **fields)
    log_event(control, "part", **fields, ok=True, faces=rec["part"]["faces"], pieces=rec["pieces"],
              share_of_object=rec["share_of_object"], blend_sha256=sha)
    return {**rec, "requirement": req["id"], "backup": backup, "blend_sha256": sha}


def move_faces(work, control, blender, source, target, faces=None, planes=None, seed=None):
    """Move the selected faces of the part object source to the part object target in candidate.blend
    (blender/move_faces.py): for a part that the split got wrong. Any two links of the scene, the base included; the
    selection is add_part's (part_selection). The run is _cut_run's: the .blend from before is kept as
    move_faces/NNN_before.blend. Logs a faces_moved event with the selection, which is the record of which surface
    changed parts, and returns the script's record with backup and blend_sha256."""
    work = Path(work).resolve()
    _articulation_only(control, "move_faces")
    for flag, link in (("--from", source), ("--to", target)):
        if not isinstance(link, str) or not link:
            sys.exit(f"give {flag}, a part object")
    if source == target:
        sys.exit(f"{source} cannot give faces to itself")
    spec, selection = part_selection(work, faces, planes, seed)
    fields = {"source": source, "target": target, "selection": selection}
    rec, backup, sha = _cut_run(work, control, blender, "move_faces", "faces_moved", [source, target], spec, **fields)
    log_event(control, "faces_moved", **fields, ok=True, faces=rec["moved"], share_of_source=rec["share_of_source"],
              blend_sha256=sha)
    return {**rec, "backup": backup, "blend_sha256": sha}


def carriers(joints, links, held):
    """{link: the link whose motion it has}: itself for the root and the child of a moving joint; for
    the child of a fixed joint, the carrier of its parent; for a loose link, the carrier of the link
    it is welded to (harpor.parts.joints.welds; held: holders). Links that move alike but hang on different
    joints get different carriers."""
    from harpor.parts import joints as J

    root, _, _ = J.tree(joints, links)
    weld = J.welds(joints, links, root, held)
    out = {}
    for link in links:
        chain, k = [], link
        while k not in out and k != root and not (k in joints and joints[k]["type"] not in J.STATIC):
            chain.append(k)
            k = joints[k]["parent"] if k in joints else weld[k]  # holders lead up the glTF tree
        top = out.get(k, k)
        for c in [*chain, k]:
            out[c] = top
    return out


def motions(joints, links, held, q):
    """{link: its 4x4 motion in W} with every joint at q[child]: a jointed link moves with its parent, a loose
    link with the link it is welded to (carriers; held: holders)."""
    import numpy as np

    from harpor.parts import joints as J

    root, children, _ = J.tree(joints, links)
    carrier = carriers(joints, links, held)
    M, todo = {root: np.eye(4)}, [root]
    while todo:
        p = todo.pop()
        for c in children[p]:
            M[c] = M[p] @ J.joint_transform(joints[c], q[c])
            todo.append(c)
    return {link: M[link] if link in M else M[carrier[link]] for link in links}


def articulation_poses(joints, links, held, states=STATES):
    """[{name, t, q, motions}] for t from 0 to 1 in `states` steps: every joint at lower + t (upper - lower),
    with each link's motion (motions)."""
    from harpor.parts import joints as J

    full = {c: J.full(j) for c, j in joints.items()}
    poses = []
    for k in range(states):
        t = k / (states - 1)
        q = {c: j["lower"] + t * (j["upper"] - j["lower"]) for c, j in full.items()}
        poses.append({"name": f"s{k}", "t": t, "q": q, "motions": motions(joints, links, held, q)})
    return poses


def sweep_poses(joints, links, held, child, qs):
    """[{name, q, motions}] for each value of qs: the joint of child there and every other joint at 0, with each
    link's motion (motions). The clearance search of harpor.agent.validate moves one joint at a time."""
    poses = []
    for k, value in enumerate(qs):
        q = {**dict.fromkeys(joints, 0.0), child: float(value)}
        poses.append({"name": f"s{k}", "q": q, "motions": motions(joints, links, held, q)})
    return poses


def close_holes(mesh, max_share=MAX_HOLE):
    """(the mesh with each small hole closed, the number of holes closed), for the clearance check's copy only. A hole
    is a connected set of boundary edges (edges of one face). It is small when the box diagonal of its rim is at most
    max_share of the mesh's diagonal, and then it gets a lid: one new vertex at the middle of the rim and one triangle
    per rim edge, against that edge's direction in its face, so the winding stays consistent. A larger hole stays
    open, and edges in three or more faces stay as they are."""
    import numpy as np
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, inv, n = np.unique(mesh.edges_sorted, axis=0, return_inverse=True, return_counts=True)
    rims = mesh.edges[n[inv.ravel()] == 1]  # directed as in their faces
    if not len(rims):
        return mesh, 0
    nv = len(mesh.vertices)
    _, label = connected_components(coo_matrix((np.ones(len(rims)), (rims[:, 0], rims[:, 1])), shape=(nv, nv)),
                                    directed=False)
    diag = float(np.linalg.norm(mesh.extents))
    vertices, faces = [mesh.vertices], [mesh.faces]
    for c in np.unique(label[rims[:, 0]]):
        rim = rims[label[rims[:, 0]] == c]
        pts = mesh.vertices[np.unique(rim)]
        if np.linalg.norm(np.ptp(pts, axis=0)) > max_share * diag:
            continue
        vertices.append(pts.mean(axis=0)[None])
        faces.append(np.column_stack([rim[:, 1], rim[:, 0], np.full(len(rim), nv + len(vertices) - 2)]))
    if len(faces) == 1:
        return mesh, 0
    return trimesh.Trimesh(np.concatenate(vertices), np.concatenate(faces), process=False), len(faces) - 1


def link_meshes(glb):
    """{link: trimesh.Trimesh in W} of a GLB: the primitives of each mesh node (harpor.physics.mjcf.load_s),
    as one mesh without textures and with coincident vertices merged, so a closed part is watertight. Each small
    hole gets a lid (close_holes), and metadata["holes_closed"] counts them. These meshes are the check's own:
    nothing that the agent or the export sees changes."""
    import numpy as np
    import trimesh

    from harpor.physics.mjcf import load_s

    parts = {}
    for link, _, m in load_s(glb, by_link=True):
        parts.setdefault(link, []).append(m)
    out = {}
    for link, ms in parts.items():
        offsets = np.cumsum([0] + [len(m.vertices) for m in ms[:-1]])
        mesh, closed = close_holes(trimesh.Trimesh(np.concatenate([m.vertices for m in ms]),
                                                   np.concatenate([m.faces + o for m, o in zip(ms, offsets)])))
        mesh.metadata["holes_closed"] = closed
        out[link] = mesh
    return out


def _thinnest(mesh):
    """The smallest extent of a mesh's oriented box (0 for a flat or empty mesh)."""
    import trimesh

    try:
        return float(min(trimesh.bounds.oriented_bounds(mesh)[1]))
    except Exception:  # qhull fails on a flat or degenerate mesh
        return 0.0


def penetration(meshes, joints, poses, carrier, samples=SAMPLES, seed=0):
    """Per moving joint and pose: the share of the surface samples of the joint's child, and of the links
    it carries (carriers), that lie inside another link deeper than that link's tolerance, the largest
    depth among them and the link that holds the most of them. meshes: link_meshes at rest. The
    tolerance is DEPTH_TOLERANCE of the diagonal, at most THIN_TOLERANCE of the link's thinnest obb
    extent, so a part that passes through a thin part is found. Inside is trimesh's ray parity test
    (contains), depth the distance to that link's surface (closest_point). The samples move into each
    other link's rest frame, so each mesh builds its ray and proximity trees once. Each state's by_link gives,
    per other link with a sample inside it, the samples deeper than its tolerance (deep) and the largest depth of
    any sample inside it (depth), so the clearance search can judge each link on its own (validate.clearance)."""
    import numpy as np
    import trimesh
    from trimesh.ray.ray_util import contains_points

    from harpor.parts import joints as J

    t0 = time.time()
    allv = np.concatenate([m.vertices for m in meshes.values()])
    diag = float(np.linalg.norm(np.ptp(allv, 0)))
    tol = DEPTH_TOLERANCE * diag
    tols = {k: min(tol, THIN_TOLERANCE * _thinnest(m)) or tol for k, m in meshes.items()}  # flat: nothing inside
    ray = np.array(RAY) / np.linalg.norm(RAY)
    report = {}
    for child, j in joints.items():
        if j["type"] in J.STATIC:
            continue
        group = [k for k in meshes if carrier[k] == child]
        pts = np.concatenate([trimesh.sample.sample_surface(meshes[k], samples, seed=seed)[0] for k in group])
        states = []
        for p in poses:
            deep, depth, count, by_link = np.zeros(len(pts), bool), np.zeros(len(pts)), {}, {}
            for other, m in meshes.items():
                if other in group:
                    continue
                T = np.linalg.inv(p["motions"][other]) @ p["motions"][child]
                x = pts @ T[:3, :3].T + T[:3, 3]
                inside = contains_points(m.ray, x, check_direction=ray)
                if not inside.any():
                    continue
                d = np.zeros(len(x))
                d[inside] = trimesh.proximity.closest_point(m, x[inside])[1]
                hit = d > tols[other]
                count[other] = int(hit.sum())
                by_link[other] = {"deep": count[other], "depth": float(d.max())}
                deep |= hit
                depth = np.maximum(depth, np.where(hit, d, 0.0))
            worst = max(count, key=count.get) if any(count.values()) else None
            states.append({"name": p["name"], "inside_share": round(float(deep.mean()), 4),
                           "max_depth": float(depth.max()), "worst_other_link": worst, "by_link": by_link})
        report[child] = {"type": j["type"], "parent": j["parent"], "moving_links": group, "samples": len(pts),
                         "states": states}
    return {"tolerance": tol, "diagonal": diag, "samples_per_link": samples,
            "links": {k: {"faces": len(m.faces), "watertight": bool(m.is_watertight), "tolerance": tols[k],
                          "holes_closed": m.metadata.get("holes_closed", 0)} for k, m in meshes.items()},
            "joints": report, "seconds": round(time.time() - t0, 2)}


def review_articulation(work, control, blender, states=STATES, clay=False):
    """Export the scene, move every joint from lower to upper in `states` steps (all joints at once),
    check the moving parts for penetration on the host and render each state under every input camera
    and 2 orbit views. The joints, the check and the render are of the host's copy of the export, and the receipt's
    folder is written through descriptors, as in review. Returns (the receipt record, report.json)."""
    from harpor.parts import joints as J

    work = Path(work).resolve()
    _articulation_only(control, "review_articulation")
    if not MIN_STATES <= states <= MAX_STATES:
        sys.exit(f"--states {states}: give {MIN_STATES} to {MAX_STATES}")
    real_dir(work, "reviews_articulation")  # checked before the export too, so that a link there costs no export
    glb, _, cached = export_glb(work, control, blender)
    host = host_copy(control, glb)
    data = read_file(host)
    sha = hashlib.sha256(data).hexdigest()
    joints, links, doc = glb_joints(data)
    if not joints:
        sys.exit(f"{glb.relative_to(work)} holds no joint; set the joints with set_joint first, or run review when no "
                 "part moves")
    problems = J.validate(joints, links)
    if problems:
        sys.exit(f"the joints of {glb.relative_to(work)} are not a valid tree: {problems[0]}")
    if all(j["type"] == "fixed" for j in joints.values()):
        sys.exit("every joint is fixed, so nothing moves; review_articulation needs a revolute or prismatic joint "
                 "(run review when no part moves)")
    receipt = f"a{_count(control, 'review_articulation') + 1:03d}-{sha[:12]}"
    out = work / "reviews_articulation" / receipt
    with new_folder(work, "reviews_articulation", receipt, "review_articulation") as fd:
        held = J.holders(doc)
        poses = articulation_poses(joints, links, held, states)
        try:
            with host_file(control, data) as path:
                meshes = link_meshes(path)
            if sorted(meshes) != sorted(links):
                raise ValueError(f"the mesh nodes {sorted(links)} load as the meshes {sorted(meshes)}")
            check = penetration(meshes, joints, poses, carriers(joints, links, held))
        except Exception as e:  # a mesh trimesh cannot test; the renders still show the motion
            check = {"error": f"{type(e).__name__}: {e}", "tolerance": None, "links": {}, "joints": {}}
        report = {"receipt": receipt, "glb": str(glb.relative_to(work)), "sha256": sha,
                  "states": [{k: p[k] for k in ("name", "t", "q")} for p in poses], **check}
        put_json(fd, "report.json", report)
        put_json(fd, "args.json", {
            "root": str(work), "out": str(out), "clay": clay, "views": manifest(control)["views"],
            "candidate": str(host), "links": links, "orbit": list(ORBIT_AZIMUTHS),
            "states": [{"name": p["name"], "t": p["t"], "motions": {k: M.tolist() for k, M in p["motions"].items()}}
                       for p in poses]})
        with open_new("blender.log", dir_fd=fd) as log:
            ok = run_ok(blender_argv(blender, "review_articulation.py", out / "args.json"), log, REVIEW_TIMEOUT_S)
        if not ok:
            sys.exit(f"review_articulation render failed; see {(out / 'blender.log').relative_to(work)}")
        rec = {"receipt": receipt, "glb": str(glb.relative_to(work)), "sha256": sha, "clay": clay, "cached": cached,
               "joints": len(joints), "states": len(poses), "sheet": str((out / "sheet.png").relative_to(work)),
               "report": str((out / "report.json").relative_to(work)), "time": time.time()}
        put_json(fd, "receipt.json", rec)
    log_event(control, "review_articulation", receipt=receipt, glb=rec["glb"], sha256=sha, joints=len(joints))
    return rec, report


def simulate(work, control, blender):
    """Export the scene and check the export as the host checks a round's candidate (harpor.agent.validate.check
    against root/original.glb), outside the time budget. Every simulate_started gets a simulate_done, with the
    check's seconds capped at SIMULATE_TIMEOUT_S, also when the check fails; the export counts as an export. The
    check gets SIMULATE_TIMEOUT_S less the export's time, at least SIMULATE_MIN_S. Returns (record, report): a copy
    of the report goes to simulate/sNNN-<sha12>/report.json. The agent is alive during the check, so the check reads
    the host's copy of the export (host_copy), and the folder is checked after it, since the agent could put a link
    there."""
    from harpor.agent import validate

    work = Path(work).resolve()
    _articulation_only(control, "simulate")
    t = time.time()
    glb, _, cached = export_glb(work, control, blender)
    timeout = max(SIMULATE_MIN_S, SIMULATE_TIMEOUT_S - (time.time() - t))
    n, rel = _count(control, "simulate_started") + 1, str(glb.relative_to(work))
    log_event(control, "simulate_started", simulate=n, glb=rel)
    t, report, why = time.time(), None, ""
    try:
        report = validate.check(host_copy(control, glb), control, Path(control).parent / "original.glb", timeout)
    except (OSError, ValueError) as e:  # the host's copy cannot be read or copied
        why = f" ({e})"
    finally:
        seconds = min(time.time() - t, SIMULATE_TIMEOUT_S)
        got = {k: report[k] for k in ("sha256", "outcome", "scope")} if report else {}
        log_event(control, "simulate_done", simulate=n, seconds=seconds, ok=report is not None, glb=rel, **got)
        _extend_budget(work, control)
    if report is None:
        sys.exit(f"simulate {n:03d} failed after {seconds:.1f} s{why}")
    out = real_dir(work, "simulate") / f"s{n:03d}-{report['sha256'][:12]}"
    try:
        out.mkdir()
    except FileExistsError:
        sys.exit(f"simulate/{out.name} already exists; remove it and run simulate again")
    write_json(out / "report.json", report)
    rec = {"simulate": n, "glb": rel, "sha256": report["sha256"], "cached_export": cached,
           "cached": report["cached"], "seconds": seconds, "report": str((out / "report.json").relative_to(work))}
    return rec, report


def _receipt(work, control, receipt):
    """The review or review_articulation event of a receipt, checked against the agent's copy of its GLB as it is
    now, and those bytes, read once: that copy is the one the controller delivers. receipt.json is not read."""
    rec = next((e for e in read_events(control) if e.get("event") in REVIEW_EVENTS and e.get("receipt") == receipt),
               None)
    if not RECEIPT.fullmatch(receipt) or rec is None:
        sys.exit(f"unknown review receipt {receipt!r}")
    try:
        data = read_file(Path(work) / rec["glb"])
    except OSError:
        data = b""
    if hashlib.sha256(data).hexdigest() != rec["sha256"]:
        sys.exit(f"{rec['glb']} changed after review {receipt}")
    return rec, data


def checkpoint(work, control, receipt, defect):
    """Read-only copy of a reviewed GLB in checkpoints/, labeled needs_review with the open defect, kept as one
    printable line (printable)."""
    work = Path(work).resolve()
    rec, data = _receipt(work, control, receipt)
    dst = real_dir(work, "checkpoints") / f"{_count(control, 'checkpoint') + 1:03d}-{receipt}.glb"
    try:
        with open_new(dst, "wb") as f:
            f.write(data)
            os.fchmod(f.fileno(), 0o444)
    except FileExistsError:
        sys.exit(f"{dst.relative_to(work)} already exists")
    meta = {"receipt": receipt, "glb": str(dst.relative_to(work)), "sha256": rec["sha256"],
            "status": "needs_review", "defect": printable(defect), "time": time.time()}
    write_json(dst.with_suffix(".json"), meta)
    log_event(control, "checkpoint", glb=meta["glb"], sha256=rec["sha256"], defect=meta["defect"], receipt=receipt)
    return meta


def _articulated(control, rec, data):
    """Exits unless the GLB of a receipt holds a valid joint set that review_articulation reviewed."""
    from harpor.parts import joints as J

    joints, links, _ = glb_joints(data)
    if not joints:
        sys.exit(f"{rec['glb']} holds no joint; verdict articulated needs at least one (set_joint)")
    problems = J.validate(joints, links)
    if problems:
        sys.exit(f"the joints of {rec['glb']} are not a valid tree: {problems[0]}")
    if not any(e.get("event") == "review_articulation" and e.get("sha256") == rec["sha256"]
               for e in read_events(control)):
        sys.exit(f"{rec['glb']} has no articulation review; run review_articulation and finish with its receipt")


def finish(work, control, receipt, verdict, reason, limitations=()):
    """Log the hand-off and write work/finish.json for the agent. The controller then ends the session.

    Verdict articulated needs a GLB with a valid joint set that review_articulation reviewed. The surface check
    only reports (harpor.agent.surface), so it does not refuse a hand-off.
    A GLB must also keep the size of the controller's original.glb (controller.check_size), so the agent sees
    a unit slip here, while it can still fix it. Every check reads the bytes that _receipt checked. The reason and
    each limitation are kept as one printable line (printable)."""
    work = Path(work).resolve()
    mode = manifest(control)["mode"]
    allowed = VERDICTS[mode]
    if verdict not in allowed:
        sys.exit(f"unknown verdict {verdict!r} for {mode}; use one of {', '.join(allowed)}")
    if len(limitations) > MAX_LIMITATIONS:
        sys.exit(f"{len(limitations)} limitations given; at most {MAX_LIMITATIONS} are allowed")
    rec, data = _receipt(work, control, receipt)
    if verdict == "articulated":
        _articulated(control, rec, data)
    if verdict != "unchanged":
        from harpor.agent.controller import check_size  # the controller imports this module

        # root/original.glb, not work/original/original.glb, which the agent can write. A GLB whose size cannot
        # be read is left to the controller, whose check_glb names what is wrong with it.
        with host_file(control, data) as path:
            why = check_size(path, Path(control).parent / "original.glb")
        if why and why.startswith("wrong size"):
            sys.exit(f"{rec['glb']} cannot be delivered: {why}. A unit slip in Blender changes every side by the "
                     "same factor; undo it")
    out = {"receipt": receipt, "verdict": verdict, "reason": printable(reason),
           "limitations": [printable(x) for x in limitations],
           "glb": "original/original.glb" if verdict == "unchanged" else rec["glb"],
           "sha256": None if verdict == "unchanged" else rec["sha256"], "time": time.time()}
    write_json(work / "finish.json", out)
    log_event(control, "finish", **{k: v for k, v in out.items() if k != "time"})
    return out


def _time_left_line(work, control):
    left, budget_s = time_left(work, control)
    return f"time left: {left:.0f} s of the {budget_s:.0f} s budget"


def _fmt(x):
    """A number or a list of numbers, short; anything else as repr."""
    if isinstance(x, (list, tuple)):
        return "(" + ", ".join(_fmt(v) for v in x) + ")"
    return f"{x:.4g}" if isinstance(x, (int, float)) and not isinstance(x, bool) else repr(x)


def _joint_row(child, j):
    """One line of set_joint's table."""
    if not isinstance(j, dict):
        return f"{child}: {j!r} is not a joint"
    row = f"{child} > {j.get('parent')}: {j.get('type')}"
    if j.get("type") != "fixed":
        row += (f", origin {_fmt(j.get('origin'))}, axis {_fmt(j.get('axis'))}, range [{_fmt(j.get('lower'))}, "
                f"{_fmt(j.get('upper'))}] {'rad' if j.get('type') == 'revolute' else 'm'}")
    return row


def _state_cell(s):
    if not s["inside_share"]:
        return f"{s['name']} none"
    return f"{s['name']} {s['inside_share']:.1%}, deepest {s['max_depth']:.3g}, most in {s['worst_other_link']}"


def _requirement_row(r):
    """One requirement of simulate's report: its outcome, the range its link achieved and its findings' codes."""
    row = f"{r['requirement']} {r['target'][0] if r['target'] else 'not found'} ({r['joint']}): {r['outcome']}"
    m = r["measured"]
    if m.get("achieved"):
        row += ", achieved [{}, {}] of [{}, {}]".format(*map(_fmt, [*m["achieved"], *m["reference"]]))
    if m.get("reduced"):
        row += ", reduced: {:.0%} of its span target of {} rad".format(m["reduced"]["share"], _fmt(m["reduced"]["target"]))
    codes = list(dict.fromkeys(f["code"] for f in r["findings"]))
    return row + (f"; {', '.join(codes)}" if codes else "")


def _surface_row(s):
    """simulate's line of the surface report, whose findings are report only (harpor.agent.surface)."""
    if "shares" not in s:
        return f"surface check failed: {str(s.get('error'))[:300]}"
    sh = s["shares"]
    return (f"surface (report only): present {sh['present']:.1%}, deleted "
            f"{sh['deleted']:.1%}, other UVs {sh['uv_changed']:.1%}, other material {sh['material_changed']:.1%}, "
            f"flipped {sh['flipped']:.1%}, added {sh['added']:.1%}")


def _finding_row(f, scope):
    where = " ".join(str(x) for x in (f.get("requirement"), f.get("link")) if x)
    return f"{scope} {f['code']}{' ' + where if where else ''}: {f['why']}"[:300]

def _command(a, work, control, blender):
    """Run one parsed helper command and print its result."""
    if a.cmd == "export_glb":
        glb, rep, cached = export_glb(work, control, blender, a.blend)
        budget = json.loads((control / "budget.json").read_text())
        deadline = _extend_budget(work, control)
        print(f"{glb.relative_to(work)} ({'cached, scene unchanged' if cached else 'new'})")
        print(f"sha256 {sha256(host_copy(control, glb))}")
        print(f"meshes {rep['meshes']}, materials {rep['materials']}, images {rep['images']}, "
              f"triangles {rep['triangles']}")
        if "nodes" in rep and manifest(control)["mode"] == "articulation":
            nodes = [str(n) for n in rep["nodes"]]
            print(f"nodes {len(nodes)}: {', '.join(nodes[:10])}{' ...' if len(nodes) > 10 else ''}; "
                  f"joints {len(rep.get('joints') or {})}")
        print(f"deadline {iso(deadline)} (unix {deadline:.0f}), excluded {deadline - budget['started_at'] - budget['budget_s']:.1f} s")
        for w in rep["warnings"][:5]:
            print(f"warning: {w}")
    elif a.cmd == "review":
        rec = review(work, control, blender, a.clay, a.detail, a.tint)
        print(f"receipt {rec['receipt']}")
        print(f"candidate {rec['glb']} ({'cached' if rec['cached'] else 'new'} export)")
        print(f"sheet {rec['sheet']}")
        print(f"details {rec['review']}")
        rev = json.loads(read_file(work / rec["review"], 1 << 24))
        if "center_shift" in rev:
            print(f"evidence, not proof: center shift {rev['center_shift']:.3f} of the original diagonal, "
                  f"extent ratio {' '.join(f'{x:.2f}' for x in rev['extent_ratio'])}")
        ious = [f"{v['name']} {v['iou_candidate']:.2f}" for v in rev["views"] if "iou_candidate" in v]
        if ious:
            print("candidate mask IoU: " + ", ".join(ious[:12]))
        for line in rec.get("lidar", [])[:8]:
            print(line)
        if rec.get("lidar"):
            print(f"lidar details {Path(rec['review']).parent / 'lidar.json'} and lidar_viewNN.png")
    elif a.cmd == "set_joint":
        if a.remove:
            if any(x is not None for x in (a.parent, a.type, a.origin, a.axis, a.lower, a.upper)):
                sys.exit("--remove takes only --child")
            spec = None
        elif a.parent is None or a.type is None:
            sys.exit("give --parent and --type, or --remove")
        else:
            spec = joint_spec(a.parent, a.type, a.origin, a.axis, a.lower, a.upper)
        rec = set_joint(work, control, blender, a.child, spec)
        js = rec["joints"]
        print(f"joint of {a.child} {'removed' if spec is None else 'set'}; candidate.blend holds {len(js)} "
              f"joint{'' if len(js) == 1 else 's'} (all in joints.json)")
        if "root" in rec:
            welded = [f"{k} > {v}" for k, v in rec["loose"].items()]
            print(f"root {rec['root']} ({'fixed base' if rec['fixed_base'] else 'free base'})"
                  + (f"; welded without a joint: {', '.join(welded[:6])}{' ...' if len(welded) > 6 else ''}"
                     if welded else ""))
        for child, j in list(js.items())[:MAX_JOINT_ROWS]:
            print("  " + _joint_row(child, j))
        if len(js) > MAX_JOINT_ROWS:
            print(f"  ... and {len(js) - MAX_JOINT_ROWS} more")
        if rec["problems"]:
            n = len(rec["problems"])
            print(f"problem left from before this change: {rec['problems'][0]}"
                  + (f" (and {n - 1} more)" if n > 1 else ""))
    elif a.cmd == "add_part":
        rec = add_part(work, control, blender, a.name, a.source, a.faces, a.plane, a.seed)
        part, rest = rec["part"], rec["rest"]
        print(f"part {rec['name']} cut from {rec['source']} for requirement {rec['requirement']}; candidate.blend "
              "is saved")
        print(f"{rec['name']}: {part['faces']} faces and {part['cap_faces']} cap faces ({part['holes']} holes closed, "
              f"{part['open_cut_edges']} cut edges left open); {rec['source']} keeps {rest['faces']} faces and "
              f"{rest['cap_faces']} cap faces ({rest['open_cut_edges']} cut edges left open)")
        shares = [f"{100 * rec[k]:.1f}% of {what}" for k, what in (("share_of_source", rec["source"]),
                                                                  ("share_of_object", "the object"))
                  if rec.get(k) is not None]
        print(f"area {rec['area']:.4g} m2" + (": " + ", ".join(shares) if shares else "")
              + f"; connected pieces {rec['pieces']}")
        print("box in W: min " + " ".join(f"{x:.4f}" for x in rec["box"]["min"]) + ", max "
              + " ".join(f"{x:.4f}" for x in rec["box"]["max"]))
        if rec["pieces"] > 1:
            print(f"warning: the part is in {rec['pieces']} pieces that share no edge; a part is usually one piece")
        for w in rec["warnings"][:5]:
            print(f"warning: {w}")
        print(f"see it with review --tint {rec['name']}; it has no joint yet (set_joint --child {rec['name']}). To "
              f"take the cut back: cp /work/{rec['backup']} /work/candidate.blend")
    elif a.cmd == "move_faces":
        rec = move_faces(work, control, blender, a.source, a.target, a.faces, a.plane, a.seed)
        share = f" ({100 * rec['share_of_source']:.1f}% of its surface)" if rec.get("share_of_source") is not None else ""
        print(f"{rec['moved']} faces moved from {rec['source']}{share} to {rec['target']}; candidate.blend is saved")
        for link in (rec["source"], rec["target"]):
            c = rec["after"][link]
            print(f"{link}: {c['faces']} faces and {c['cap_faces']} cap faces ({c['open_cut_edges']} cut edges left "
                  f"open), connected pieces {c['pieces']}")
        for w in rec["warnings"][:5]:
            print(f"warning: {w}")
        print(f"see both with review --tint {rec['source']} --tint {rec['target']}. The joints are as they were. To "
              f"take the move back: cp /work/{rec['backup']} /work/candidate.blend")
    elif a.cmd == "review_articulation":
        rec, rep = review_articulation(work, control, blender, a.states, a.clay)
        print(f"receipt {rec['receipt']}")
        n = rec["joints"]
        print(f"candidate {rec['glb']} ({'cached' if rec['cached'] else 'new'} export), {n} joint{'' if n == 1 else 's'}")
        print(f"sheet {rec['sheet']}: one row per view: each input view (the photo, then the states), then 2 orbit "
              "views (the states)")
        print(f"details {rec['report']}")
        names, ts = (", ".join(x) for x in zip(*[(s["name"], f"{s['t']:.2g}") for s in rep["states"]]))
        print(f"states {names}: every joint at {ts} of the way from lower to upper")
        if rep.get("error"):
            print(f"penetration check failed: {rep['error'][:300]}")
        else:
            print(f"penetration: the share of a moving part's surface samples deeper than {rep['tolerance']:.3g} "
                  "(less in thin parts) inside another part, the largest depth, and the part that holds the most")
        rows = list(rep["joints"].items())
        for child, j in rows[:MAX_REVIEW_ROWS]:
            print(f"  {child} ({j['type']} > {j['parent']}): " + "; ".join(_state_cell(s) for s in j["states"]))
        if len(rows) > MAX_REVIEW_ROWS:
            print(f"  ... and {len(rows) - MAX_REVIEW_ROWS} more")
        unclosed = [k for k, v in rep["links"].items() if not v["watertight"]]
        if unclosed:
            print(f"warning: not closed, so inside and outside are uncertain: {', '.join(unclosed[:8])} (the check "
                  f"closes holes up to {MAX_HOLE:.0%} of a part's size itself: these have a larger hole, or edges in "
                  "three or more faces)")
    elif a.cmd == "simulate":
        from harpor.agent import validate

        rec, rep = simulate(work, control, blender)
        print(f"simulate {rec['simulate']:03d}: {rec['glb']} ({'cached' if rec['cached_export'] else 'new'} export), "
              f"sha256 {rec['sha256'][:12]}{', checked before' if rec['cached'] else ''}")
        print(f"outcome {rep['outcome']}, scope {rep['scope']}; details {rec['report']}")
        for r in rep["records"][:MAX_SIMULATE_ROWS]:
            print("  " + _requirement_row(r))
        if len(rep["records"]) > MAX_SIMULATE_ROWS:
            print(f"  ... and {len(rep['records']) - MAX_SIMULATE_ROWS} more requirements")
        print(_surface_row(rep["surface"]))
        found = validate.ranked(rep["findings"])
        for f in found[:MAX_SIMULATE_FINDINGS]:
            print("  " + _finding_row(f, validate.label(f)))
        if len(found) > MAX_SIMULATE_FINDINGS:
            print(f"  ... and {len(found) - MAX_SIMULATE_FINDINGS} more findings")
    elif a.cmd == "checkpoint":
        meta = checkpoint(work, control, a.receipt, a.defect)
        print(f"checkpoint {meta['glb']} (read-only, needs_review)")
        print(f"defect: {meta['defect']}")
    else:
        out = finish(work, control, a.receipt, a.verdict, a.reason, a.limitation)
        print(f"finished: {out['verdict']}, {out['glb']}")
        if out["sha256"]:
            print(f"sha256 {out['sha256']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="harpor-tools", description="HARPOR agent helpers (README.md note 5).")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export_glb", help="export the saved .blend to a GLB, outside the time budget")
    e.add_argument("--blend", help="a .blend inside /work; default /work/candidate.blend")
    r = sub.add_parser("review", help="render original and candidate with the same cameras and lights")
    r.add_argument("--clay", action="store_true", help="opaque gray material on every surface")
    r.add_argument("--detail", nargs=7, type=float, action="append", metavar=("X", "Y", "Z", "R", "DX", "DY", "DZ"),
                   help="a close-up camera on the sphere at X Y Z with radius R, looking along DX DY DZ (all in W); "
                        f"repeat up to {MAX_DETAIL_VIEWS} times")
    r.add_argument("--tint", action="append", metavar="LINK",
                   help=f"render this link of the candidate in one flat color, to see a part against the rest; "
                        f"repeat up to {MAX_TINTS} times; not with --clay")
    n = sub.add_parser("add_part", help="cut a part that the split did not find out of a part object "
                                        "(articulation mode)")
    n.add_argument("--name", required=True, help="the new part: the reserve of its requirement in input/parts.json")
    n.add_argument("--source", help="the part object to cut from; default: the requirement's parent")
    n.add_argument("--faces", metavar="FILE", help="a .npy file in /work with the polygon indices of --source that "
                                                   "become the part (or one bool per polygon)")
    n.add_argument("--plane", nargs=6, type=float, action="append", metavar=("PX", "PY", "PZ", "NX", "NY", "NZ"),
                   help="a plane in W, by a point and a normal that points to the part's side; the part is on that "
                        f"side of every plane; repeat up to {MAX_PLANES} times, with --seed")
    n.add_argument("--seed", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="with --plane: a point on the part, in W; the connected piece nearest it is taken")
    j = sub.add_parser("set_joint", help="set or remove the joint of one part in candidate.blend (articulation mode)")
    j.add_argument("--child", required=True, help="the part: its object's name")
    j.add_argument("--parent", help="the part it moves against, or world (with --type fixed) for a fixed base")
    j.add_argument("--type", choices=("revolute", "prismatic", "fixed"))
    j.add_argument("--origin", nargs=3, type=float, metavar=("X", "Y", "Z"), help="a point on the axis, in W")
    j.add_argument("--axis", nargs=3, type=float, metavar=("X", "Y", "Z"), help="the unit direction of the axis, in W")
    j.add_argument("--lower", type=float, help="radians (revolute) or meters (prismatic), at most 0")
    j.add_argument("--upper", type=float, help="at least 0 and more than --lower")
    j.add_argument("--remove", action="store_true", help="remove the joint of --child")
    m = sub.add_parser("move_faces", help="move faces from one part object to another, for a part that the split "
                                          "got wrong (articulation mode)")
    m.add_argument("--from", dest="source", required=True, help="the part object that holds the faces now")
    m.add_argument("--to", dest="target", required=True, help="the part object that they belong to")
    m.add_argument("--faces", metavar="FILE", help="a .npy file in /work with the polygon indices of --from to move "
                                                   "(or one bool per polygon)")
    m.add_argument("--plane", nargs=6, type=float, action="append", metavar=("PX", "PY", "PZ", "NX", "NY", "NZ"),
                   help="a plane in W, by a point and a normal that points to the faces to move; they are on that "
                        f"side of every plane; repeat up to {MAX_PLANES} times, with --seed")
    m.add_argument("--seed", nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="with --plane: a point on the faces to move, in W; the connected piece nearest it is taken")
    v = sub.add_parser("review_articulation", help="render the joints from lower to upper and check for penetration")
    v.add_argument("--states", type=int, default=STATES, help=f"poses from lower to upper, {MIN_STATES} to "
                                                               f"{MAX_STATES}")
    v.add_argument("--clay", action="store_true", help="opaque gray material on every surface")
    sub.add_parser("simulate", help="export and check the scene as the host checks it: joints, surface, clearance "
                                    "and MuJoCo, outside the time budget (articulation mode)")
    c = sub.add_parser("checkpoint", help="read-only copy of a reviewed GLB")
    c.add_argument("--receipt", required=True)
    c.add_argument("--defect", required=True, help="the open defect")
    f = sub.add_parser("finish", help="hand off the reviewed GLB; the last action")
    f.add_argument("--receipt", required=True)
    f.add_argument("--verdict", required=True, help=f"refinement: {', '.join(VERDICTS['refinement'])}; "
                                                    f"articulation: {', '.join(VERDICTS['articulation'])}")
    f.add_argument("--reason", required=True)
    f.add_argument("--limitation", action="append", default=[], help="repeat up to 3 times")
    a = p.parse_args(argv)
    # Resolved, as controller.blender_command binds them: Blender's container has no path through a symlink, such as
    # a home folder's link to a scratch file system.
    work = Path(os.environ.get("HARPOR_WORK", "/work")).resolve()
    control = Path(os.environ.get("HARPOR_CONTROL", work.parent / "control")).resolve()
    blender = shlex.split(os.environ.get("HARPOR_BLENDER", "blender"))

    try:
        if round_info(control).get("kind") == "replan":  # no export, receipt or off-clock time in a planning round
            sys.exit(f"{a.cmd} refused: this is a planning round, in which no helper runs; write your plan to "
                     "/work/plan.md and stop")
        _command(a, work, control, blender)
    except SystemExit as e:
        # A failed helper other than finish also ends with the time left; argparse and SIGTERM exits do not.
        if a.cmd == "finish" or not isinstance(e.code, str):
            raise
        try:
            line = _time_left_line(work, control)
        except (OSError, ValueError, KeyError):
            raise e from None
        sys.exit(f"{e.code}\n{line}")
    if a.cmd != "finish":
        print(_time_left_line(work, control))


if __name__ == "__main__":
    # Run as harpor.agent.tools, the module that harpor.agent.validate imports, so that _on_sigterm sees the
    # children that validate starts (MuJoCo) as well as this module's (Blender): under -m this file is __main__,
    # a second copy with its own _children.
    from harpor.agent import tools

    signal.signal(signal.SIGTERM, tools._on_sigterm)
    tools.main()
