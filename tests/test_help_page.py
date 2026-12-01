"""harpor/webapp/static/help.html: the help page that the app's Help link opens. One section per part of the app, the
method notes with the numbers of the code they explain and no scripts."""
import html
import inspect
import re
from html.parser import HTMLParser
from pathlib import Path

from harpor.agent import controller, tools, vlm
from harpor.parts import geometry, propose, vote
from harpor.physics import estimate, material_transfer
from harpor.stage_a import lidar_scale, part_masks
from harpor.webapp import agent_step, jobs, site, steps, turntable, video, views
from harpor.webapp import lidar as lidar_stage

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "harpor" / "webapp" / "static"
HELP = STATIC / "help.html"
# The sections in order. The ids are stable: the app's Help links point to them, and the public page keeps them.
SECTIONS = ("about", "capture", "add-job", "status", "topics", "settings", "review", "parts", "agent", "lidar",
            "inputs", "results", "joints", "physics", "downloads", "demos", "retry", "troubleshooting")
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class Page(HTMLParser):
    """The tags of a page with their attributes; each table row's cells as text, with the section it is in; and every
    end tag that closes no open element (or the wrong one), and the elements left open."""

    def __init__(self):
        super().__init__()
        self.tags, self.rows, self.stray, self.open = [], [], [], []
        self._section, self._row, self._cell = None, None, None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if tag not in VOID:
            self.open.append(tag)
        if tag == "section":
            self._section = a.get("id")
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag):
        if self.open and self.open[-1] == tag:
            self.open.pop()
        else:
            self.stray.append(tag)
        if tag == "section":
            self._section = None
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append((self._section, self._row))
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def parse(text):
    p = Page()
    p.feed(text)
    p.close()
    return p


def sections(page):
    """{id: the text of its <section>}: comments and tags gone, entities decoded, white space collapsed."""
    out = {}
    for sid, body in re.findall(r'<section id="([\w-]+)">(.*?)</section>', page, re.S):
        text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<!--.*?-->", "", body, flags=re.S)))
        text = re.sub(r"\(\s+", "(", re.sub(r"\s+([,;:)]|\.(?=\s|$))", r"\1", re.sub(r"\s+", " ", text)))
        out[sid] = text.strip()
    return out



def test_help_page_holds_the_method_numbers():
    """Each section gives the rules and numbers of the code that it explains, read from the code, so a changed
    constant fails here: the notes that the Results and Downloads tabs once showed behind their info buttons, and the
    numbers that left the main UI (the input types, the upload limit, 2 to 12 views and the 0.25 s snap of a manual
    pick). The physics section gives VoMP's grid and material rows, the estimate stage's views and friction bounds
    (harpor.physics.estimate) and the skip note of a job without a key. The
    stage table lists every stage with its GPU mark, the list of results.zip names every file that jobs.package
    writes, and the calibration example reads. Nothing says that the model gives the mass: VoMP does."""
    page = HELP.read_text()
    text = sections(page)
    num = lambda x: f"{x:g}"  # noqa: E731
    usd = lambda x: f"${x:.2f}".removesuffix(".00")  # noqa: E731  4.0 -> $4, 0.2 -> $0.20
    iou, small = num(steps.MIN_IOU), f"{vote.MIN_AREA:.1%}"
    score = num(inspect.signature(part_masks.run).parameters["threshold"].default)
    seam_lines = inspect.signature(geometry.seams).parameters["max_lines"].default
    levels = ", ".join(steps.EFFORTS[:-1]) + " or " + steps.EFFORTS[-1]  # "low, medium, high, xhigh or max"
    f_lo, f_hi = (f"{x:g}" for x in estimate.FRICTION_RANGE)
    # The voxels of the final mesh that hold VoMP's materials. "64³" is VoMP's own grid (vomp_run.py).
    grid = inspect.signature(material_transfer.occupied_voxels).parameters["resolution"].default
    snap_s = num(inspect.signature(video.snap).parameters["window_s"].default)
    nviews = re.search(r'<input type="range" id="nviews" min="(\d+)" max="(\d+)"', (STATIC / "index.html").read_text())
    upload = re.search(r"^MAX_UPLOAD = (\d+) << 30$", (ROOT / "harpor" / "webapp" / "server.py").read_text(), re.M)
    assert nviews and upload
    prices = [f"{usd(tools.PRICES[m][k])} {w}" for m in tools.CLAUDE_MODELS
              for k, w in (("input_tokens", "input"), ("output_tokens", "output"),
                           ("cache_read_input_tokens", "cache read"), ("cache_creation_input_tokens", "cache write"))]
    size_err = 0.05  # the mass of the filled voxels goes with the size cubed
    mass_err = f"{size_err:.0%} size error gives about a {(1 + size_err) ** 3 - 1:.0%} mass error"
    src = inspect.getsource(jobs.package)
    zipped = re.findall(r'\("([\w.]+\.(?:glb|json|mp4))", ', src)
    zipped += [d + "/" for d in re.findall(r'"(\w+)"', re.search(r"for d in \(([^)]*)\)", src)[1])]
    assert len(zipped) >= 13, zipped  # the package source still reads as it did; update the pattern when it changes
    L = lidar_scale
    span_mm = re.search(r"DIFF_SPAN_MM = (\d+)", (STATIC / "app.js").read_text())[1]
    assert jobs.KEY.pattern.startswith("[A-Za-z0-9_-]{")  # #agent: "one word of letters, digits, - and _"
    facts = {"capture": [*jobs.VIDEOS, *jobs.BAGS, *jobs.STRAY, "HDR off"],
             "add-job": [f"up to {upload[1]} GB"],
             "status": [*steps.NAMES, "one at a time", "Predicts the object's materials with VoMP",
                        "transfers materials to recompute mass and inertia", "The job's model estimates the friction",
                        "The agent and estimate stages use the API key", "So does the propose stage",
                        "turned off: rigid object", "Part list waiting", "part list, LiDAR failure", "agent sets the joints"],
             "settings": [f"within {snap_s} s", f"{nviews[1]} to {nviews[2]}", "view 0", "Make a 360 video",
                          "estimates the friction", "Effort", "Default", "Articulated object (has moving parts)",
                          "Part list", "Skip the split",
                          f"{turntable.FRAMES / turntable.FPS:g} s", f"{turntable.ELEVATION_DEG}°"],
             "parts": [f"at least {score}", f"less than {small}", "not found", "still have a part",
                       "outside the object", "union", "welds them into one body", "propose stage", "parts stage",
                       *propose.JOINTS, "VLM, then I check", "I type them", "whatever Review views before building says",
                       "It pauses for the part list",
                       "only choice", f"1 to {propose.MAX_PARTS} parts", f"at most {propose.MAX_NAME} characters",
                       f"A count is 1 to {propose.MAX_COUNT}", "Parts, one per line", "Undo edits",
                       "keeps its axis hint", "Back to part list", "without asking the VLM again", "Skip the split",
                       "needs an agent", "every part but the base"],
             "review": [f"under {views.MIN_AREA:.0%} of the image", f"below {num(views.MIN_CONSISTENCY)}",
                        f"closer than {num(views.MIN_SPACING_DEG)}°", "over a third"],
             "agent": [f"{num(agent_step.BUDGET_S)} s to edit", f"{num(agent_step.BUDGET_S)} s to set the joints",
                       f"up to {num(tools.MAX_EXCLUDED_S)} s",
                       f"{num(controller.REPAIR_BUDGET_S)} s for a repair", f"up to {controller.MAX_BUILDS - 1} repairs",
                       f"{num(controller.ROUND_BUDGET_S['replan'])} s to plan", "replan",
                       "Rounds", "needs review", "Requirements", "Requirement r1", *controller.OUTCOMES, "not split off",
                       "cut out by the agent", "clear from", "reduced", "not required", "Judge", "never pass",
                       "Joint changes", "unchanged (no joints)", "the split parts", levels,
                       f"{vlm.EFFORT} for the part list", "Default leaves each its own",
                       "the agent, the part list, the friction estimate and the judge", "always runs at xhigh",
                       "Surface retained", "report only",
                       f"{controller.CLAUDE_EFFORT} effort", f"{agent_step.EFFORT['fable']} effort", "Claude Fable 5.2",
                       "30 days", f"below {iou}", "skipped", *prices, "A ? means",
                       "refusal fallback", f"at most {tools.MAX_LIMITATIONS}", *{v for vs in tools.VERDICTS.values() for v in vs}, "fallback_original", "checkpoint", "export", "API key",
                       "can reach the network", "no network access", "sk-ant-", "forgets the key", "key field",
                       "letters, digits, - and _", "VoMP's mass and materials, but no friction"],
             "lidar": ["median", "before MV-SAM3D", "Without LiDAR", f"under {L.MIN_POINTS} points",
                       f"over {L.MAX_IQR_REL:.0%}", f"more than {L.OUTLIER_MIN_REL:.0%}",
                       f"fewer than {L.MIN_VIEWS} views", f"over {L.MAX_SPREAD_REL:.0%}",
                       f"outside {num(L.S_MIN)} to {num(L.S_MAX)}", f"at most {num(L.MAX_TRANSLATION)} m",
                       "T_cam_lidar", "camera_axes", "time_offset_s", "replaces the bag's TF"],
             "inputs": ["0.6 of that median", "16 to 32", "★", f"at most {lidar_stage.SCAN_POINTS:,}",
                        f"within {lidar_stage.WINDOW_S * 1000:g} to {lidar_stage.WINDOW_MAX_S * 1000:g} ms", "pinch", "Reset",
                        "outlier, scattered or few points",
                        "every candidate view", "Compare with DA3", f"at most {lidar_stage.DA3_POINTS:,}",
                        f"full at {span_mm} mm", f"A 1% gap is {span_mm} mm at {int(span_mm) / 10:g} m",
                        f"within {L.RAY_SPAN:.0%} of the point's range", "the largest differences do not show",
                        "Turn the box off to see the whole scan", "read the object's dots and the median",
                        "outside the mask"],
             "results": [f"Below {iou}", "view 0's camera frame", "aligned.glb", "larger than", "mean over the views",
                         "360 video", "reduced motion", "Split parts", "Parts with joints", "Agent result, no joints",
                         "off (parts welded into one body)", "Parts not split off", "Part masks"],
             "joints": ["A ? means", "With 0", "nearest part above it", "fixed to the world", "one rigid body",
                        "1 (no joints, one rigid body)", "none (welded to X)", "in degrees", "in cm", "Links", "Base",
                        "Joint of a part"],
             "physics": ["64³", "nearest predicted voxel", "VoMP does not run again after the agent",
                         "VoMP does not predict friction", f"up to {estimate.MAX_VIEWS} of the job's photos",
                         "view 0 first", "same API key", "the size of the mesh", "outer surface",
                         "a low and a high bound", "The model gives no mass", f"from {f_lo} to {f_hi}",
                         "asks once more", "A second invalid answer fails the stage", f"note says {steps.NO_KEY_SKIP}.",
                         "VoMP's mass and materials", "one rigid body",
                         "Mass", "Center of mass", "Young's modulus (median)", "Poisson ratio (median)",
                         "Density (median)", "Friction", f"{grid} voxels along its longest side", mass_err,
                         "counts as solid", "Pa", "kg/m³", "VoMP v1.1", "bottom of the object",
                         "the surface material that the model named", "No partner surface",
                         "every collision surface and on the floor", "MuJoCo and USD", "The URDF holds no friction",
                         "has no Friction row", "medians of VoMP's prediction",
                         "No object has been weighed", "likely too narrow", "VoMP also runs once, on the whole object",
                         "one body per link", "Link masses", "(from hulls)", "median density", "Mass note"],
             "downloads": ["(package)", "API key", "the agent's result when the key was found in it",
                           "cameras' mean up", "one link", "one link per part", "the welded parts",
                           "each link's numbers", "the outcome of each requirement", f"up to {seam_lines} fitted lines",
                           "view 0's camera frame",
                           "mask IoU", "ok is false", "When the agent is not None", "It holds no friction",
                           "5th to 95th percentile",
                           "The align stage writes it", "The estimate stage adds the friction",
                           "the model's reason", "the number of tries", "has no estimate in it",
                           "VoMP does not read this file",
                           "uploaded calibration", "Stray capture", "aligned with the color camera", "view 0 first",
                           "null without LiDAR",
                           "excluded", "only in results.zip",
                           "urdf/meshes", *zipped, "H.264", f"{turntable.SIDE} x {turntable.SIDE} px",
                           f"{turntable.FPS} fps", f"{turntable.FRAMES / turntable.FPS:g} s"],
             "demos": ["gallery", "All demos", "Back button", "Coming soon", "360 video", "muted and looping", "3D view",
                       "aligned.glb", "<demo>_<name>"],
             "retry": ["first stage that is not done", "replaces the results", "Retry from turntable", "Back to part list",
                       "A Retry that runs the align stage again starts from vomp when the job has no VoMP output"],
             "troubleshooting": [f"{steps.OPTIONAL['turntable']}: …", "Retry from turntable"]}
    assert set(facts) <= set(text), set(facts) - set(text)
    for sid, want in facts.items():
        assert all(f in text[sid] for f in want), (sid, [f for f in want if f not in text[sid]])
    for gone in ("estimates the mass", "the model's mass", "solid or hollow", "filled volume", "Material row"):
        assert gone not in page, gone
    # Every stage, in order, and the GPU mark on the ones that run on the GPU.
    stages = [r for s, r in parse(page).rows if s == "status" and r[0] in steps.NAMES]
    assert [r[0] for r in stages] == steps.NAMES
    assert {r[0] for r in stages if r[2] == "GPU"} == set(steps.GPU) and all(r[2] in ("", "GPU") for r in stages)
    # The calibration example is a file that the lidar stage reads.
    lidar = re.search(r'<section id="lidar">.*?</section>', page, re.S)[0]
    example = re.search(r"<pre>(.*?)</pre>", lidar, re.S)[1]
    cal = lidar_scale.read_calibration(html.unescape(example), "calibration.yaml")
    assert cal["given_as"] == "T_cam_lidar" and len(cal["T_cam_lidar"]) == 4


def test_help_page_gives_the_rank_and_the_time_off_the_clock():
    """The agent section names what the job's pick of the stored GLBs compares, in controller.RANK's order, and the
    helpers whose time does not count (tools.OFF_CLOCK), with the cap that holds in each round."""
    text = sections(HELP.read_text())["agent"]
    words = {"round outcome pass": "a GLB whose check passed wins",
             "required requirements passing": "meets the most requirements",
             "LiDAR regions resolved": "fixed more of the LiDAR regions", "LiDAR gain": "larger LiDAR gain",
             "source not an export": "did not come from an export", "version": "then the later one"}
    assert tuple(words) == controller.RANK
    at = [text.index(w) for w in words.values()]
    assert at == sorted(at), at
    clock = re.search(r"Time spent [^.]*\.", text)[0]
    assert set(tools.OFF_CLOCK) == {"export", "simulate"} and "exporting GLBs" in clock and "simulate helper" in clock
    assert clock.endswith(f"up to {tools.MAX_EXCLUDED_S:g} s in each round.")


def test_help_page_names_every_setting_and_every_result_row():
    """Every setting of the start form is named in the help page's Settings, Parts or LiDAR section: each legend, each
    radio choice, each check box and each labelled field of index.html's #startform, and each effort level. Every row
    label of the Results tab's facts (app.js renderResults and roundRows) is a term of the help page, and so is the
    start of each label that app.js builds ("Joint of door", "Requirement r1")."""
    index = (STATIC / "index.html").read_text()
    form = re.search(r'<form id="startform".*?</form>', index, re.S)[0]
    tag = lambda t: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", t)).split())  # noqa: E731
    names = [tag(x) for x in re.findall(r"<legend>(.*?)</legend>", form, re.S)]
    names += [tag(x) for x in re.findall(r'<label><input type="radio"[^>]*>(.*?)</label>', form, re.S)]
    names += [tag(x).split(" (")[0] for x in re.findall(r'<label class="check"[^>]*><input[^>]*>(.*?)</label>', form, re.S)]
    names += [tag(x) for x in re.findall(r'<label for="\w+">(.*?)</label>', form, re.S)]
    names += [tag(x) for x in re.findall(r"<label>([^<]+)<input", form)]
    names += [tag(x) for x in re.findall(r"<option[^>]*>(.*?)</option>", form, re.S)]
    for want in ("Views", "Agent", "Part list", "Effort", "Object name", "Number of views", "Auto", "Manual", "None",
                 "VLM", "VLM, then I check", "I type them", "Articulated object", "Skip the split", "Parts, one per line",
                 "Use LiDAR for metric scale", "Make a 360 video", "Review views before building", "Default", *steps.EFFORTS):
        assert want in names, (want, names)
    text = sections(HELP.read_text())
    settings = " ".join(text[s] for s in ("settings", "parts", "agent", "lidar")).lower()
    assert [n for n in names if n.lower() not in settings] == []
    app = (STATIC / "app.js").read_text()
    facts = app[app.index("async function renderResults"):app.index("// ---- 5a.")]
    rows = set(re.findall(r'\["([A-Z][^"]*)", ', facts)) | set(re.findall(r"\[`([A-Z][^`$]*?) \$\{", facts))
    for want in ("Metric scale", "Mask IoU", "Parts not split off", "Agent verdict", "Joints", "Joint changes", "Links",
                 "Base", "Link masses", "Mass note", "Rounds", "Requirements", "Judge", "Surface retained", "Friction",
                 "Joint of", "Requirement"):
        assert want in rows, (want, rows)
    page = " ".join(text.values())
    assert [r for r in sorted(rows) if r not in page] == []


def test_help_page_is_a_plain_page_with_every_section():
    """A page like privacy.html: the head that site.py rewrites (one charset meta, the stylesheet and the brand link
    once each), the header that the app and the demos page have too, with Help as the current page (tests/test_site.py
    compares them), no script, no inline style and no event attribute (the
    public site's CSP blocks them). Every section of the plan, in order, as <section id> with its <h2> first, and a
    contents list that links to each. Every link goes to a section of the page, or home, the stylesheet, or the
    header's Demos and Help pages."""
    page = HELP.read_text()
    p = parse(page)
    assert page.startswith("<!doctype html>\n<html lang=\"en\">")
    assert re.search(r"<title>Help · HARPOR</title>", page)
    for once in ('<meta charset="utf-8">', 'href="/static/style.css"', 'href="/"'):
        assert page.count(once) == 1, once
    assert ("meta", {"name": "viewport", "content": "width=device-width, initial-scale=1"}) in p.tags
    assert ("meta", {"name": "color-scheme", "content": "light dark"}) in p.tags
    head = " ".join(re.search(r"<header>(.*?)</header>", page, re.S)[1].split())
    assert head == ('<a href="/" class="brand">HARPOR</a> <a id="demolink" href="demos.html">Demos</a> '
                    '<a id="helplink" href="help.html" aria-current="page">Help</a>')
    assert not [t for t, _ in p.tags if t in ("script", "style", "iframe", "form", "img")]
    assert not [(t, a) for t, a in p.tags if "style" in a or any(k.startswith("on") for k in a)]
    assert not p.stray and not p.open, (p.stray, p.open)
    ids = [a["id"] for _, a in p.tags if "id" in a]
    assert len(ids) == len(set(ids))
    assert [a["id"] for t, a in p.tags if t == "section"] == list(SECTIONS)
    for sid in SECTIONS:
        assert re.search(rf'<section id="{sid}">\s*<h2>[^<]+</h2>', page), sid
    nav = re.search(r'<nav class="toc" aria-label="Contents">(.*?)</nav>', page, re.S)[1]
    assert re.findall(r'href="#([\w-]+)"', nav) == list(SECTIONS)
    for _, a in p.tags:
        href = a.get("href")
        if href is not None:
            assert (href in ("/", "/static/style.css", "demos.html", "help.html")
                    or (href.startswith("#") and href[1:] in ids)), href



def test_every_help_link_has_its_section():
    """The header's Help link (app.js HELP_AT), the error box's link and the demos page's Help link go to a section of
    the help page in both the local app and the static gallery."""
    app = (STATIC / "app.js").read_text()
    at = re.search(r"const HELP_AT = \{(.*?)\};", app, re.S)[1]
    anchors = set(re.findall(r':\s*"([\w-]+)"', at)) | set(re.findall(r'"help\.html#([\w-]+)"', app))
    anchors |= set(re.findall(r'"help\.html#([\w-]+)"', (STATIC / "demos.html").read_text()))
    assert "demos" in anchors
    assert {"add-job", "status", "troubleshooting"} <= anchors and len(anchors) >= 11, anchors
    for page in (HELP.read_text(), site.files()["help.html"].decode()):
        ids = {a["id"] for _, a in parse(page).tags if "id" in a}
        assert anchors <= ids, anchors - ids
