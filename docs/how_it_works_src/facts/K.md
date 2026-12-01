# Facts of agent K: the browser interface and the demo gallery

## Files

Paths that start with `<demos>` are in the demos folder (`WEBAPP_DEMOS`). Paths that start with `<site>` are in the output folder of `site.py build` (default `site/` in the repository root).

| Path | Written by | Read by | Content |
|---|---|---|---|
| `<demos>/<name>/demo.json` | `demos.py add` | `demos.load`: the server at start, `site.py build`, `demos.py check` | Keys `version` (1), `title`, `order`, `video`, `poster`, `model`, `facts` (list of [label, value]), `downloads` |
| `<demos>/<name>/turntable.mp4` | `add`, from `J/turntable/turntable.mp4` or `--video` | The demos page video | The 360 video, H.264 in yuv420p, at most 25 MiB |
| `<demos>/<name>/poster.jpg` | `add` (`poster`) | The demo's card and the video poster | The video's first frame, JPEG of quality 85 |
| `<demos>/<name>/aligned.glb` | `add`, from `J/physics/aligned.glb` or `--glb` (named `model.glb` when the source name is not valid) | The 3D view of the demo | The upright mesh, without Draco, KTX2 or outside `uri` |
| `<demos>/<name>/results.zip` | `add` (`clean_zip`), from `J/results.zip` or `--zip` | The demo's download list | The job's zip with key shapes as `[key]` and machine paths as file names, at most 25 MiB |
| `<demos>/placeholders.json` | The owner, by hand | `demos.placeholders` | `{"version": 1, "placeholders": [...]}`, 1 to 12 titles of the "Coming soon" cards |
| `<demos>/.<name>.tmp/` | `add` | `add`, through `demo` | The new demo before its rename to `<demos>/<name>`; deleted on any error |
| `<demos>/.<name>.old/` | `add --force` | none | The replaced demo, deleted after the new folder is in place |
| `<site>/index.html`, `<site>/demos.html` | `site.py build` | The static host | The public demos page, the same bytes in both files |
| `<site>/help.html` | `site.py build` | The static host | `static/help.html` with relative links and the CSP and referrer meta tags |
| `<site>/_headers` | `site.py build` | Cloudflare Pages | CSP, Referrer-Policy, Strict-Transport-Security, X-Content-Type-Options, Permissions-Policy, and the cache rule of `/static/vendor/*` |
| `<site>/.nojekyll` | `site.py build` | GitHub Pages | Empty marker that turns off Jekyll |
| `<site>/.harpor-gallery` | `site.py build` | `site.py build` | Empty marker of an earlier gallery build |
| `<site>/static/style.css`, `<site>/static/demos.js` | `site.py build` | The public pages | Copies of the app's files |
| `<site>/static/vendor/model-viewer-4.4.0.min.js`, `<site>/static/vendor/licenses/*.txt` | `site.py build`, after the SHA-384 test | The public demos page | The pinned viewer and its two license texts |
| `<site>/demos/<name>/<file>` | `site.py build` | The public pages | Copies of every listed demo file |
| `J/job.json` | The server and the runner | `demos.py add` | Status (must be `done`), input name, prompt, source kind and topic, agent |
| `J/frames/topics.json` | `topics` stage | `app.js` `loadTopics`, `loadFrames` (LiDAR box) | Camera topics, skipped topics, LiDAR topics, skipped LiDAR topics, TF links |
| `J/frames/meta.json` | `frames` stage | `app.js` `loadFrames`, through `GET /api/jobs/{id}/frames` | `times`, `rel`, `candidates`, `thumbs`, `thumb_size`, `video` facts, `preview` |
| `J/frames/thumbs/<i>.jpg` | `frames` stage | Jobs list (frame 0), frame grid | Thumbnails |
| `J/frames/preview.mp4` | `frames` stage | Inputs tab video | The input's preview video |
| `J/selection.json` | `select` stage | Inputs tab views, review (through `GET /selection`), `facts_of`, `add` private test | Picks in run order, candidates, `ring`, `anchor`, `coverage_deg`, `min_spacing_deg`, `ok`, warnings |
| `J/pool/lidar.json` | `lidar` stage | Review summary, failure panel, LiDAR legend, Metric scale row, `add` private test | `ok`, `s`, `reason`, `combine`, `source`, `extrinsic`, `warnings`, `views` |
| `J/lidar/check/<view>.jpg` | `lidar` stage | Review and failure panel | LiDAR check images |
| `J/lidar/cloud/<view>.glb` | `lidar` stage | LiDAR viewer, while `pool/lidar.json` has `ok` false | Points GLB of each candidate |
| `J/run/lidar/<i>.glb` | `select` stage (`views.build_run`) | LiDAR viewer | Points GLB with nodes `scan`, `used`, `da3`, `diff` |
| `J/run/input/images/<i>.png` | `select` stage (`views.build_run`) | Inputs tab, "Views used" | The image of view i |
| `J/run/overlay_<i>.png` | `place` stage (`stage_a/mvsam3d.py`) | Inputs tab, "Mesh fit" | Posed mesh in red over the photo, mask outline in green |
| `J/scene/sam3_<slug>/check/<name>.jpg` | `masks` stage | Review cards, part list photo | SAM 3 check images |
| `J/run/placement.json` | `place` stage | Results rows Metric scale and Mask IoU | `metric_scale`, `check.mean_mask_iou` |
| `J/run/proposal.json` | `propose` stage | Part list panel, through `GET /parts` | `parts`, `base`, `source`, `model`, `warnings` |
| `J/run/parts.json` | `parts` stage | Results row Parts not split off | `parts` with `prompt`, `status`, `why` |
| `J/run/parts/sam3/check/<view>.jpg` | `parts` stage | Results, "Part masks" | Part mask check images |
| `J/run/posed.glb`, `J/run/parts.glb`, `J/refined.glb` | Stage A, `parts`, `agent` | Results viewers, Downloads | Meshes |
| `J/turntable/turntable.mp4` | `turntable` stage | Results 360 video, Downloads, `add` | The 360 video |
| `J/physics/aligned.json` | `align` stage | `facts_of` (Size) | `extent_s` in m |
| `J/physics/summary.json` | `align` stage, `estimate` adds | Results physics rows, `facts_of` (Mass) | `rigid_body`, `median`, `links_skipped`, `estimate` |
| `J/physics/mjcf/mjcf.json` | `mjcf` stage | Results rows Links, Base, Joint of, Mass | `links`, `root`, `fixed_base`, `joints`, `welded`, `inertial` |
| `J/agent/evidence.json` | `agent` stage | Results Requirement rows | `selected`, `candidates` with `records`, `requirements` |
| `J/agent/result.json` | `agent` stage | Results agent rows (as `agent_result`), `facts_of` (Agent) | Verdict, source, reason, limitations, model, tokens, rounds, requirements, judge, surface |
| `J/logs/<stage>.log` | The runner | Log tab | Stage logs |
| `J/results.zip` | `package` stage | Downloads, `add` | The job's results |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `WEBAPP_DEMOS` | none | `steps.config_from_env` (server), `demos.py` (`add --out`, `check DIR`), `site.py build` (`--demos`) | The demos folder. The server shows it at `/demos.html`, and the commands use it when no folder is given |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `ACTIVE` | analyzing, queued, running | `app.js` | Statuses of a running job, one phase for the tabs |
| `BUILD` | 19 stages from `extract` to `package` | `app.js` | Build stages that the progress bar counts |
| `OPTIONAL` | `turntable` | `app.js` | A failed optional stage still leaves the job done |
| `AGENTS` | astra: OpenAI key, `sk-...`; opus and fable: Anthropic key, `sk-ant-...`; none: no key | `app.js` | Key label and placeholder of each agent |
| `MODEL_NAME` | `gpt-6.2-astra`, `claude-opus-5-5`, `claude-fable-5-2` and their names | `app.js`, `demos.py` | Model names in the Results rows and the demo facts |
| `EFFORT_DEFAULT` | opus xhigh, fable high | `app.js` | Default effort shown in the Effort menu |
| `EFFORTS` | low, medium, high, xhigh, max | `app.js` | Effort levels |
| `JOINTS` | revolute, prismatic, fixed, unknown | `app.js` | Joints of a typed part list |
| `NEEDS_YOU` | review, ready, choose_topic, failed | `app.js` | Jobs list rows that wait for the user |
| `KIND_LABEL` | video, rosbag, Stray capture | `app.js`, `demos.py` (`KIND`) | Input kind labels |
| `TAB_OF` | ready Settings; analyzing, queued, running Log; review, choose_topic Inputs; done Results; failed, cancelled Log | `app.js` | First tab of each status |
| `HELP_AT` | list add-job, lidarfail lidar, topics, review, partsreview parts, tabs to their sections, log status | `app.js` | Help link target of each screen |
| `MV_WAIT_MS` | 10000 ms | `app.js` | Wait for the model-viewer element before a viewer offers its file |
| `EDGE` | 24 px | `app.js` | Margin of the scrolled tab bar and its faded edge |
| `DIFF_SPAN_MM` | 15 mm | `app.js` | Gap of full color in Compare with DA3 |
| `PITCH_MAX` | 89° | `app.js` | Pitch limit of the LiDAR viewer |
| `FRAME_HALF` | 0.35 | `app.js` | Half height of the camera frame over its depth |
| `FIELD_HALF` | tan 25° | `app.js` | Half of the 50° vertical field of the LiDAR viewer |
| Jobs list poll | 5000 ms | `app.js` | Interval of `pollList` |
| Stage clock tick | 1000 ms | `app.js` | Interval of `tick` |
| Log length | 200,000 characters | `app.js` | The log keeps its last characters |
| Log follow margin | 30 px | `app.js` | The log follows its end within this distance |
| Snap window | 0.25 s | `app.js` (`snap`) | A manual pick shows on the sharpest frame within this time |
| Picks | 2 to 12 | `app.js`, `index.html` | Manual picks, and the range of the Number of views slider (default 6) |
| Object name length | 60 characters | `index.html` | `maxlength` of the Object name field |
| Upload rate floor | 1 byte per second | `app.js` | Lowest rate in the time left |
| LiDAR viewer controls | drag 0.01 rad per px, keys 5°, zoom factor 1.2, wheel exp(0.001 × deltaY) with 16 times for line mode | `app.js` | Viewer input steps |
| LiDAR viewer distances | orbit 0.02 to 200 m, start at least 0.05 m, near 0.02 × distance, far 200 × distance | `app.js` | Viewer camera limits |
| LiDAR viewer sizes | scan 2 px, used and diff 4 px, camera lines 1 px, pyramid depth 0.1 × start distance, default aspect 4:3 | `app.js` | Viewer drawing sizes |
| Sharpness chart | 600 × 60, line at 0.6, values clipped at 1.5 | `app.js` | Inputs tab chart |
| Top view radius | 1.3 × farthest camera, mark unit radius / 30 | `app.js` (`ring`) | Review plot scale |
| Seek offset | 0.001 s | `app.js` (`seekInput`) | Added to a view's time in the preview |
| Metric scale match | relative 1e-4 | `app.js` (`metricScale`) | The record's views and spread show only when its scale matches the placement's |
| `COOKIE` | `harpor_webapp` | `server.py` | Login cookie, HttpOnly, SameSite=Strict, no expiry |
| `TokenGate.OPEN` | `/help.html`, `/static/style.css` | `server.py` | Paths that pass without the cookie |
| Static names | `app.js`, `style.css`, `demos.js` | `server.py` | The only names that `GET /static/{name}` serves |
| `NAME` | `[a-z0-9][a-z0-9-]{0,39}` | `demos.py` | Demo folder name |
| `FILE` | `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}` | `demos.py` | Demo file name |
| `TYPES` | `.mp4`, `.glb`, `.zip`, `.jpg` with their media types | `demos.py` | Allowed demo file types |
| `MAGIC` | mp4 `ftyp` at 4, glb `glTF` at 0, zip `PK\x03\x04` at 0, jpg `\xff\xd8\xff` at 0 | `demos.py` | First bytes of each type |
| `MAX_FILE` | 25 MiB (26,214,400 bytes) | `demos.py` | Largest demo file, the limit per file of Cloudflare Pages |
| `MAX_JSON` | 64 KiB | `demos.py` | Largest `demo.json` and `placeholders.json` |
| `KEYS` | version, title, order, video, poster, model, facts, downloads | `demos.py` | Allowed keys of `demo.json` |
| `MAX_TITLE`, `MAX_FACTS`, `MAX_LABEL`, `MAX_VALUE` | 60, 8, 40, 160 | `demos.py` | Title length, fact count, label length, value length |
| `PRIVATE` | private scene names, `table.mov`, `gator_private`, `private_bags`, `@login-ice`, case ignored | `demos.py` | Private data that a demo must not hold |
| `MACHINE_PATH` | absolute paths under `/storage/<name>/`, `/home/`, `/Users/`, `/scratch/`, `/private/`, `/tmp/`, `/var/` | `demos.py` | Paths of a machine that a demo must not hold |
| `KEY_SHAPE` | `sk-` and 16 or more of letters, digits, `_`, `-` | `demos.py` | Key shape in text |
| `KEY_BYTES` | `sk-` and 20 or more such characters, with no such character before | `demos.py` | Key shape in binary data |
| `SCAN_CHUNK` | 1 MiB, with a 32-byte overlap | `demos.py` (`holds_key`) | Chunk of the key scan |
| `NO_DECODER` | `KHR_draco_mesh_compression`, `KHR_texture_basisu` | `demos.py` | GLB extensions that a demo must not use |
| `CLEAN_TEXT` | .json .log .urdf .xml .usda .txt .csv .md .yaml .yml .mtl .obj | `demos.py` | Zip members that the guard reads and `clean_zip` cleans as text |
| `MARKER` | `<!-- demos -->` | `demos.py` | Place of the gallery in `static/demos.html` |
| `MAX_PLACEHOLDERS` | 12 | `demos.py` | Most placeholder titles |
| `CARD_FACTS`, `SHORT` | Size and Mass; 24 characters | `demos.py` | Facts of a card, else other facts of at most 24 characters |
| Poster quality | JPEG quality 85 | `demos.py` (`poster`) | Quality of `poster.jpg` |
| Slug length | 40 characters | `demos.py` (`slug`) | Default demo name from the prompt |
| `OUT` | `site/` in the repository root | `site.py` | Default output folder |
| `VENDOR` | SHA-384 of the viewer and its two license texts | `site.py` | Pinned digests of the vendored files |
| `MODEL_VIEWER_STYLE` | `'sha256-PXtZZkJMMyc18o/DN1ZEFOJ2qEGq95IQbVaJFMOXOb0='` | `site.py` | CSP hash of the viewer's one style block |
| HSTS and vendor cache | max-age 31536000 | `site.py` (`headers_file`) | Strict-Transport-Security and the immutable cache of `/static/vendor/*` |
| `--near`, `--far` | #2166ac, #b2182b | `style.css` | LiDAR nearer and farther colors, the same in both themes |
| Breakpoints | 600 px phone, 760 px review grid, 900 px log columns and demo body, 1100 px results layout | `style.css` | Layout widths |
| Touch target | 44 px | `style.css` | Least button height on a touch screen |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `python -m harpor.webapp.demos add SOURCE [--name N] [--title T] [--video MP4] [--glb GLB] [--zip ZIP] [--fact LABEL=VALUE] [--order K] [--out DIR] [--force] [--public-bag]` | The machine that holds the job, in an environment with NumPy, PyAV and Pillow (the web environment) | Makes one demo from a finished job folder |
| `python -m harpor.webapp.demos check [DIR]` | Any Python with the repository | Tests a demos folder and prints the demo count, placeholder count and total size |
| `python -m harpor.webapp.site build [--out DIR] [--demos DIR]` | Any Python with the repository | Builds the static gallery site |
| `python -m harpor.webapp.site build [--out DIR] --no-demos` | Any Python with the repository | Builds an empty gallery, also over a build with demos |
| `python -m http.server --directory site 8000` | Any Python | Previews the built site |
| `openssl dgst -sha384 -binary FILE`, piped to `base64` | The owner's shell | Prints the SHA-384 digest for the `VENDOR` table |

## Terms

| Term | Meaning |
|---|---|
| Demo | A finished job that the site's owner picked, kept as a folder in the demos folder |
| Demos folder | The folder of the demos, from `WEBAPP_DEMOS` or the `--demos` and `--out` options |
| Placeholder | A title in `placeholders.json` that shows as a "Coming soon" card that opens nothing |
| Card | The gallery's link to one demo, with the poster, the title and two short facts |
| Private guard | The tests that keep private names, key shapes and machine paths out of a demo |
| Key shape | Text that looks like an API key: `sk-` and a long run of key characters |
| Machine path | An absolute path under a home, scratch, storage or temporary folder |
| Clean zip | The job's `results.zip` packed again with key shapes and machine paths taken out of its text members |
| Waiting panel | A panel above the tabs that waits for the user: camera topic, review, part list, LiDAR failure |
| Phase | The status group that the tabs follow; analyzing, queued and running count as one |
| First tab | The tab that a status shows when the user picked none |
| Stale scale | A done LiDAR scale whose calibration or estimator is no longer current (`lidar_current` false) |
| Mesh fit | The Inputs toggle that shows `run/overlay_<i>.png` in place of each view's photo |
| Comparison set | The `diff` and `da3` nodes of a LiDAR points file, for Compare with DA3 |
| Token gate | The server middleware that sets and tests the login cookie |
| Key field | The second API key field that shows next to the button that needs the key |

## README and code differences

- The README (README.md:1275-1277) says that the legend under the top view names only the dot, the star and the object. The caption in index.html:78 names all six marks: picked, always use, available, left out, view 0 and the object.
- The README (README.md:1291-1292) says that the viewers are the posed mesh and the refined mesh. It also says that a job with the agent off has one viewer. The code (app.js:1474-1480) also shows "Split parts" (`run/parts.glb`) for an articulated job. An articulated job with the agent off therefore has two viewers.
- The help page (help.html:106-107) says that the queued badge can give the job's place in the queue, such as "queued (2nd)". A comment at app.js:579 says the same. The code (app.js:572-575) shows "Waiting for GPU", and the server sends no queue position (server.py:398-402, 605-634).
- The comment at app.js:279 says that the Delete button is disabled while the job runs or uploads. The code (app.js:269-271) draws no button at all then. The help page (help.html:937-938) matches the code.
- The README (README.md:1255-1257) says that Downloads shows "Files show when the build stops." while a job runs. The code (app.js:1678) shows that text only for queued and running jobs. An analyzing job shows "No files yet".
- The help page (help.html:423-427) describes the job setting `lidar_geometry`. The start form has no control for it, and the start body never holds it (app.js:1116-1123). A browser job therefore keeps its stored mode, which is `inspect` for a new job (jobs.py:165).
- The README (README.md:1435-1436) says that with `--no-demos` "the demo checks and the private-data checks still apply". With `--no-demos`, site.py:146 passes no folder, so no demo is loaded or tested.
- The docstring at tests/test_help_page.py:270-272 says that tests/test_site.py compares the headers of the three pages. tests/test_site.py has no such comparison.

## Open questions

- Which bundled library carries the five BSD-3-Clause license comments (Copyright 2017 and 2019 Google LLC) in `model-viewer-4.4.0.min.js`. The folder `vendor/licenses/` holds only the Apache 2.0 and MIT texts.
- Why `add` reads a `lidar.json` at the job folder's root (demos.py:501). A job folder holds `pool/lidar.json`, and only `results.zip` has `lidar.json` at its root.
- Whether `clean_zip` keeps each member's compression method. The code (demos.py:475) writes each member with the source member's ZipInfo. The ZIP_DEFLATED default of the new zip then likely applies to no member. Nobody ran this case.
- The help page says that an edited part list keeps the VLM's range for a part with the same name and joint. The page sends only the axis hint (app.js:1409-1416). The range comes from `propose.confirm` and `reconcile`, which agent H describes.
- Whether a browser closes the event stream for good on a 401 after a server restart. The code (app.js:707-709) shows "live log lost" only when the `EventSource` reaches the closed state.
