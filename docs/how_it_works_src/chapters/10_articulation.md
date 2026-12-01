# Articulated objects

## What an articulated job is

An **articulated object** has parts that move relative to its main body. A box with a lid and a cart with wheels are
examples. An **articulated job** builds such an object from the same input as a rigid job. The job lists the parts,
splits the Stage A mesh into one mesh per part, and lets the agent give each moving part a joint. The physics exports
then hold one link per part. A rigid job runs none of the steps in this chapter, and its stages and outputs stay as
they are.

Three outside tools do most of the work. The job's own **vision-language model (VLM)** lists the parts from one photo.
**Segment Anything Model 3 (SAM 3)** finds each part in each selected photo. Blender splits the mesh inside the agent's
sandbox image. The sandbox image is a **Singularity Image Format (SIF)** file under Apptainer, or a docker image.

An articulated job adds two stages, `propose` and `parts`, between `place` and `agent`. The `propose` stage writes the
part list, `run/proposal.json`. The `parts` stage writes the split mesh `run/parts.glb` and its description
`run/parts.json`. The mesh files use the GL Transmission Format (glTF) in its binary form (GLB). The `agent` stage then
runs its session in the articulation mode on `run/parts.glb`. The `align`, `mjcf`, `usd` and `urdf` stages carry the
joints into the simulation models.

| Piece | Module or script | Environment | Host and device |
|---|---|---|---|
| Part list | `harpor.parts.propose` | `envs/sam3d` | GPU machine, on the CPU, with one request to the model's API |
| Part masks | `harpor.stage_a.part_masks` | `envs/sam3seg` | GPU machine, SAM 3 on the GPU |
| Face vote | `harpor.parts.vote` | `envs/sam3d` | GPU machine, on the CPU |
| Split | `harpor/agent/blender/split_parts.py` | Blender of the agent's SIF | sandbox container |
| Finish | `harpor.parts.stage finish` | `envs/sam3d` | GPU machine, on the CPU |
| Joint schema | `harpor.parts.joints` | any Python with numpy | host code and Blender scripts |

The command `python -m harpor.parts.stage` runs the `propose`, `vote`, `whole`, `split` and `finish` steps. Its module
`harpor/parts/stage.py` holds the parent rule and the requirement records. The module `harpor/parts/geometry.py`
computes the boxes and the seams, and `harpor/parts/render.py` draws the face-index maps of the vote.

All steps up to the agent work in **frame W**. Frame W is the OpenCV camera frame of view 0, with x to the right, y down
and z forward. Blender's stock glTF importer maps glTF coordinates to frame W, so Blender's world coordinates are
frame W too. The `align` stage moves the joints to **frame S**, the gravity frame with z up (see the chapter
"Coordinate frames and shared helpers").

The chapter uses these terms. A **part** is one rigid piece of the object. The **base** is the part that does not move.
A **link** is one mesh node of a GLB, and each part becomes one link. A **joint** says how a link moves relative to its
parent link. The link turns (revolute), slides (prismatic) or stays in place (fixed).

## How the user turns articulation on

### The job settings

The settings of a job live in `J/job.json`, where J is the job folder. A new job gets the defaults below from
`jobs.create_job` and `jobs.PARTS`.

| Key | Default | Values | Meaning |
|---|---|---|---|
| `articulated` | `false` | `true` or `false` | `true` builds an articulated object |
| `parts.mode` | `"vlm"` | `vlm`, `vlm_edit`, `user` | who lists the parts |
| `parts.list` | `[]` | a part list | the typed list of mode `user`, in the validated form |
| `parts.confirmed` | `false` | `true` or `false` | `true` after the user confirms the list |
| `parts.split` | absent | `false` | `false` skips the split of the mesh |
| `agent` | `"astra"` | `astra`, `opus`, `fable`, `none` | the job's model, which also lists the parts |
| `effort` | `null` | `low`, `medium`, `high`, `xhigh`, `max` | the effort of the job's model |

The parts mode says who makes the part list (`steps.PARTS_MODES`):

- `vlm`: the job's model lists the parts from the photo of view 0, and the build goes on.
- `vlm_edit`: the job's model lists the parts, and the job stops after `propose` until the user confirms or edits the
  list. The job stops there whatever `auto_continue` says.
- `user`: the user types the list at the start. A job with the agent `none` always runs in mode `user`, because the job has no model to ask (`steps.parts_mode`).

A job that skips the split (`"split": false`) makes one part object of the whole mesh. The agent then cuts every other
part of the list out of that object. The setting needs an articulated job with an agent, because the agent does the
cutting (`steps.split`).

### The Start request of the web page

The route `POST /api/jobs/{id}/start` takes four keys for articulation.

| Key | Default | Meaning |
|---|---|---|
| `articulated` | `false` | build an articulated object |
| `parts_mode` | `vlm` | `vlm`, `vlm_edit` or `user` |
| `parts` | `[]` | the typed list: objects with `name`, `parent`, `joint` and `count` |
| `split` | absent | `false` skips the split |

The route passes the settings through `jobs.parts_settings` before the route tests the API key. A failed rule gives HTTP 400
with the reason, and nothing starts. The browser form that sends these keys is part of the chapter "The browser
interface and the demo gallery".

### The command line

The command `python -m harpor.webapp.run INPUT --prompt NOUN` takes four flags for articulation.

| Flag | Meaning |
|---|---|
| `--articulated` | build an object with moving parts |
| `--parts F` | the part list as a JSON file. On a resume, the file replaces the VLM's list |
| `--edit-parts` | stop after the VLM's part list (mode `vlm_edit`) |
| `--no-split` | skip the split of the mesh. The agent cuts every part of the list |

The file of `--parts` holds a JSON list of parts, or an object with a `parts` list (`run.part_list`). A copy of
`run/proposal.json` is such an object. A file that does not parse, or that has no list, stops the command with exit
code 2.

The command refuses these combinations with exit code 2 before any analysis runs (`run.check_settings`):

- `--parts` or `--edit-parts` without `--articulated`.
- `--parts` together with `--edit-parts`.
- `--no-split` without `--articulated`.
- `--no-split` or `--edit-parts` without `--agent astra`, `opus` or `fable`.
- `--articulated` without an agent and without `--parts`.

The default agent of the command line is `none`. So an articulated job on the command line needs `--agent` or
`--parts`. The command line also runs a typed list through `jobs.parts_settings`, the test of the Start route.

### The settings test

The function `jobs.parts_settings(job)` returns `{"articulated", "parts"}` in the form that the build runs with. The
function applies these rules in order:

1. `articulated` must be a boolean, else "articulated is true or false".
2. `parts` must be an object.
3. The mode comes from `steps.parts_mode`: the value of `parts.mode`, `vlm` when the value is missing, and `user` for a
   job without an agent. An unknown mode fails with "the parts mode is one of vlm, vlm_edit, user".
4. An articulated job in mode `user` must have a list, else "type the parts of the object". A job without an agent
   adds ": without an agent there is no VLM to list them". The list must pass `propose.validate`, and the result keeps
   the validated form.
5. The VLM modes keep no typed list, also when the request sends one.
6. `split` must be a boolean. The value `false` needs an articulated job, else "only an articulated job has a split
   to skip". The value `false` also needs an agent, else "skipping the split needs an agent: it is the agent that
   cuts the parts".
7. The result is `{"mode", "list", "confirmed": false}`, plus `"split": false` only for a job that skips the split. A
   job that splits stores no `split` key, so older jobs read as before.

The server shortens each reason before the answer goes out (`server.part_reason`). Each quoted value longer than 40 characters
keeps its first 37 characters and gets "...". The whole reason is then cut to 200 characters (`server.PART_REASON`).
The limit exists because the reason quotes the user's part names.

### Skips, the API key and the GLB for physics

The job runner applies these rules to an articulated job:

- `steps.skip` skips `propose` and `parts` for a rigid job, with the note "turned off: rigid object".
- `steps.needs_key` gives the `propose` stage the API key only when the job is articulated, has an agent, and its parts
  mode is not `user`.
- The runner writes the key to a private file in `/dev/shm`, for that stage only. The chapter "The web app server,
  the job runner and the command line" describes the key file.
- An articulated job without an agent skips the agent stage. The note reads "turned off: without the agent the parts
  get no joints, and the job makes no physics files".
- A poor Stage A placement (mean mask intersection over union below 0.5) skips the agent too, unless `ignore_low_iou`
  is true. The note then says that physics uses `run/parts.glb`, whose parts get no joints.
- `steps.next_glb` picks the GLB for physics: the agent's deliverable, else `run/parts.glb` for an articulated job,
  else `run/posed.glb`.

## The order of the stages

The steps run in the order below. The web app runs step 1 as the `propose` stage and steps 2 to 5 as one script, the
`parts` stage.

| Step | Command | Writes |
|---|---|---|
| 1. propose | `harpor.parts.stage propose --job J` | `run/proposal.json` |
| 2. part masks | `harpor.stage_a.part_masks --run J/run --proposal ... --out ...` | `run/parts/sam3/` |
| 3. vote, or whole | `harpor.parts.stage vote --job J` | `run/parts/faces.npz`, `run/parts/vote.json` |
| 4. split | `harpor.parts.stage split --job J --sif SIF` | `run/parts.glb`, `run/parts/split_report.json` |
| 5. finish | `harpor.parts.stage finish --job J` | `run/parts.json` |

The `propose` stage runs `$G/envs/sam3d/bin/python -m harpor.parts.stage propose --job "$J"` from the repository root.
G is the HARPOR root, and C is the repository. A stage that needs the key adds `--key-file F --agent A`, and
`--effort E` when the job has an effort. Every stage gets `PYTHONUNBUFFERED=1` and the Stage A environment lines, such
as `HF_HOME` and `OMP_NUM_THREADS` (16 unless the server sets a value).

The `parts` stage runs this script (lines wrapped here):

```bash
set -eo pipefail
rm -f "$J/run/parts.json" "$J/run/parts.glb"
export HF_HOME=$G/.cache/huggingface
cd $C && $G/envs/sam3seg/bin/python -m harpor.stage_a.part_masks --run "$J/run" \
    --proposal "$J/run/proposal.json" --out "$J/run/parts/sam3"
export <the Stage A environment lines>
cd $C && $G/envs/sam3d/bin/python -m harpor.parts.stage vote --job "$J"
cd $C && $G/envs/sam3d/bin/python -m harpor.parts.stage split --job "$J" \
    --sif $G/sif/harpor-agent.sif
cd $C && $G/envs/sam3d/bin/python -m harpor.parts.stage finish --job "$J"
```

A job that skips the split runs no part masks, and the script runs `whole` in the place of `vote`. The `--sif` value is
`HARPOR_SANDBOX` when the server sets that variable, for example `docker:IMAGE`, else `$G/sif/harpor-agent.sif`. The option
`set -eo pipefail` makes the first command that fails end the stage.

The subcommands of `harpor.parts.stage` take these flags.

| Subcommand | Flags | Defaults and rules |
|---|---|---|
| `propose` | `--job J`, `--key-file F`, `--agent A`, `--effort E` | A is `astra`, `opus`, `fable` or `none`, by default the job's agent. E is by default the job's effort, else `high` |
| `vote` | `--job J` | none |
| `whole` | `--job J` | none |
| `split` | `--job J`, `--sif SIF`, `--blender CMD` | one of `--sif` and `--blender` is required |
| `finish` | `--job J` | none |

Before a stage runs again, the runner deletes its old outputs (`jobs.DERIVED`). The `propose` stage loses
`run/proposal.json`. The `parts` stage loses `run/parts`, `run/parts.glb` and `run/parts.json`. The function
`steps.done` counts `propose` as done when `run/proposal.json` exists, and `parts` when `run/parts.json` exists. The
finish step writes `run/parts.json` last, so a stage that stops early leaves no marker.

When a step fails, the job's error reads "<stage>: exit <code>: <last line of the log>". The last line is the message
of the step that failed, such as the reason of a `SystemExit`. The logs are `J/logs/propose.log` and
`J/logs/parts.log`. A job made while the parts stages were out of the code has no record of them, and
`steps.job` reads both stages as pending.

## The part list

### Who makes the list

The function `propose.run(job_dir, key_file, agent, client, effort)` makes the list. The function runs these steps:

1. The function reads `job.json`. The agent is the `--agent` flag, else the job's `agent`. The mode is
   `steps.parts_mode(job)`.
2. The function reads every API key of the key file into memory (`controller.read_keys`), for the scrub below.
3. The function deletes `run/proposal.json`.
4. In mode `user`, or with the agent `none`, the function takes the typed list (`propose_user`).
5. Otherwise the function asks the VLM. The key file must exist, else "the VLM's part list needs --key-file". The file
   must hold the line of the agent's provider, else "the key file has no OPENAI_API_KEY line" (or
   `ANTHROPIC_API_KEY`).
6. The function adds `mode`, replaces every API key in every string, writes `run/proposal.json` and prints the list.

The printed list has one line per moving part, in the form "lid > box body : revolute (hinge on the back edge)". A
count above 1 adds "x3". One line per requirement and one line per warning follow.

### The request to the VLM

The VLM is the job's own model (`tools.MODELS`). The same model later runs the agent session and the judge.

| Agent | Model | Transport | Request |
|---|---|---|---|
| `astra` | GPT-6.2-Astra, `gpt-6.2-astra` | OpenAI Responses API through `urllib`, one request, not streamed | reasoning effort, 64,000 output tokens, photo as a data URL with detail high, timeout 1,200 s |
| `opus` | Claude Opus 5.5, `claude-opus-5-5` | Anthropic software development kit (SDK), streamed beta messages | adaptive thinking (summarized), output effort, 64,000 tokens, server-side refusal fallback, no temperature |
| `fable` | Claude Fable 5.2, `claude-fable-5-2` | same as `opus` | same as `opus` |

The photo is view 0: the first Portable Network Graphics (PNG) file of `run/input/images` in natural order
(`mvsam3d.view_names`). The function `vlm.jpeg` turns the photo into a Joint Photographic Experts Group (JPEG) image.
The JPEG image has at most 1,024 px on its long side (`vlm.IMAGE_SIDE`) and quality 90.

The effort is the `--effort` flag, else the job's `effort`, else `high` (`vlm.EFFORT`). Astra's request turns `max`
into `xhigh` (`vlm.openai_effort`), because the Responses API has no higher level. The model's thinking and answer
share 64,000 tokens (`vlm.CLAUDE_MAX_TOKENS` and `vlm.MAX_TOKENS`). The Claude client has 2 retries for the opening of
a request and a read timeout of 300 s (`vlm.TIMEOUT_S`). A Claude stream that breaks off after the opening gets one more try (`vlm.STREAM_TRIES` is 2). Astra's answer comes only when its reasoning ends, so its one request waits up to
1,200 s (`vlm.ASTRA_TIMEOUT_S`).

The prompt (`propose.PROMPT`) names the object's noun and asks for one JSON object with `base` and `parts`. Each part
has `name`, `parent`, `joint`, `count`, `axis_hint`, `motion` and `range`. The rules of the prompt say:

- A part is the whole rigid piece that moves as one, with every rigid piece that is fixed to the part. Handles, hinges, feet
  and trim are not parts of their own. The seat, backrest and armrests of an office chair form one part.
- Small moving parts count too, such as casters, levers and buttons. An object with no moving part gets an empty list.
- A name has 1 to 4 words that a segmentation model can find in the photo. Names differ from each other and from the
  noun.
- The base is what stays still. Its name must let the segmentation model find the base apart from the parts, such as "chair
  base".
- Identical parts share one entry with a count, such as "drawer" with count 3.
- `revolute` turns about a hinge or axle, `prismatic` slides, and `unknown` means that the model cannot tell.
- A part has one joint. A part that moves about two axes is two parts. A swivel caster is a "caster fork" on the base
  and a "caster wheel" in the fork.
- A fixed caster is one part on the base. A fork holds one wheel, so the count of forks equals the count of swivel
  wheels. The axles of the fixed wheels are parallel.
- `range` is the full travel without units: degrees for a turn and centimetres for a slide, or null.
- The list has at most 11 parts (`MAX_PARTS` − 1).

An answer that does not parse or does not pass the rules gets one more request. The second request repeats the prompt
and adds "Your previous answer could not be used: <reason>. Answer with the JSON object only." The second request does
not include the first answer. A second bad answer stops the stage with "the VLM gave no usable part list twice; the
second time: <reason>".

An API error stops the stage at once, without the second request. The messages report only the kind of error or the
HTTP status, because an error body can quote the key.

| Error | Message |
|---|---|
| Anthropic key refused | "the Anthropic key was rejected" |
| No access to the model | "this key cannot use <model>" |
| HTTP error before the stream opened | "the Anthropic API answered HTTP <code>" |
| No connection to Anthropic | "could not reach the Anthropic API" |
| Two broken streams | "the answer of <model> broke off 2 times" |
| Claude refusal | "<model> declined to answer" |
| Claude token limit | "the answer of <model> stopped at the limit of 64000 tokens" |
| OpenAI HTTP error | "the OpenAI API answered HTTP <code>" |
| No connection to OpenAI | "could not reach api.openai.com: <reason>" |
| OpenAI answer not JSON | "the OpenAI API's answer is not JSON" |
| Incomplete Astra answer | "gpt-6.2-astra's answer is incomplete (<reason>)" |
| Astra refusal | "gpt-6.2-astra declined to answer" |

### Reading the answer

The function `propose_vlm` reads each answer in these steps:

1. `vlm.unescape` writes each JSON escape of a plain printable character as that character. A quote and a backslash
   stay escaped, so the JSON object decodes to the same value.
2. `agent_step.scrub` replaces every API key of the key file with "[redacted API key]". Steps 1 and 2 run before
   anything else reads the answer, so the scrub also replaces a key spelt with escapes.
3. `propose.parse` takes the first JSON object of the text (`vlm.parse`). The parser tries each "{" in turn until one
   decodes to an object. A text without "{" fails with "the answer holds no JSON object". Otherwise a failure gives the
   decode error and the hint "a number such as range takes no units".
4. `propose.from_answer` builds the list from `base` and `parts` (below).
5. `propose.requirements_from` makes the requirements from the same answer.

The function `from_answer(text, noun)` applies these rules:

- `base` must be a string that is not empty, else 'the answer has no "base"' or the decode error.
- `parts` must be a list of objects, else '"parts" is not a list of objects'.
- A base with the slug of the noun becomes "<noun> body", with a warning.
- The function leaves out a part with the slug of the base or of the noun. The warning reads "the part ...
  repeats the base; left out".
- A part without a parent, or with the base or the noun as its parent, hangs from the base.
- More than 12 entries with the base keep the first 11 parts, with a warning.
- A list with the base alone gets the warning "no moving part was listed".
- The result then goes through `validate`.

The proposal stores the scrubbed answer, cut to its first 4,000 characters, as `answer`.

### The rules of a part list

The function `propose.validate(parts, noun)` is the rule for every list: the VLM's, the user's typed list and the
user's edited list. The function returns the list in its normal form, the base first. A list that breaks a rule raises
`ValueError` with the reason.

| Rule | Reason text |
|---|---|
| A list has 1 to 12 parts (`MAX_PARTS`), the base included | "a part list has 1 to 12 parts" |
| Each part is an object | "a part is an object with a name, not ..." |
| Each part has a name that is not empty | "every part needs a name" |
| A cleaned name has at most 40 characters (`MAX_NAME`) | "part name ... is longer than 40 characters" |
| A name has at least one letter or digit | "prompt ... has no letters or digits" |
| The slugs are unique | "parts ... and ... give the same name ..." |
| No slug equals the slug of the noun | "... has the name of the whole object; call its main body '<noun> body'" |
| No slug is `world` | "... is reserved for the world that a fixed base hangs from" |
| A parent is a string or null | "the parent is a part name" |
| A joint is `revolute`, `prismatic`, `fixed` or `unknown`, in any case | "joint is one of revolute, prismatic, fixed, unknown, not ..." |
| A count is a whole number from 1 to 8 (`MAX_COUNT`) | "count is a whole number from 1 to 8" |
| Exactly one part, the base, has no parent | "exactly one part, the base, has no parent; here N have none" |
| Every parent is in the list | "its parent ... is not in the list" |
| No part is its own parent | "... is its own parent" |
| The parents form no loop | "the parents of ... form a loop" |

The normal form follows these rules:

- A missing joint is `unknown`, and a missing count is 1. A float count with a whole value becomes an integer, and a
  boolean count fails.
- The function strips the outer spaces of the joint and writes the joint in lowercase.
- The function cleans `axis_hint` and cuts the hint to 120 characters (`MAX_HINT`). A missing hint becomes null.
- The function writes each parent as the listed name of its part, found by slug.
- The base gets `joint` `fixed` and `count` 1, whatever the list says.
- The result holds only `name`, `parent`, `joint`, `count` and `axis_hint`, because the round trip of the web page
  carries no other keys.

### Names, slugs and words

The **slug** of a name comes from `sam3_masks.slug`. The function writes the name in lowercase. Each run of characters
other than a to z and 0 to 9 becomes one "_", and a leading or trailing "_" goes. For example, "Glass door" becomes
`glass_door`, and "Top-drawer" becomes `top_drawer`. A name with no letter or digit fails. A letter with an accent also becomes "_", because only a to z count.

The word cleanup `propose._words` drops each character that is neither printable nor white space. A terminal escape
and a right-to-left mark are such characters. The cleanup then joins the words with single spaces on one line. Names,
hints and motion texts get this cleanup, because the stage log prints them.

The slugs matter in these places:

- The uniqueness rule and the parent match use slugs, so "Lid" and "lid" name the same part.
- The output folder of a part's masks is its slug (`run/parts/sam3/<slug>/`).
- The vote names each found part after its slug, and that name becomes the link name.
- The link name of the base is the slug of the base.
- `world` is reserved (`joints.WORLD`), because `world` is the parent of a fixed base.

### The requirements of the part list

A **requirement** says what a moving part must do in the built model. The proposal holds one requirement per part
whose joint is not `fixed`, so the base has none.

| Key | Meaning |
|---|---|
| `part` | the name of the part |
| `joint` | `revolute`, `prismatic` or `unknown` |
| `text` | a few words on the motion |
| `range` | the full travel in degrees (revolute) or centimetres (prismatic), or null |
| `source` | `vlm` or `default` |

The function cleans the VLM's `motion` and cuts the text to 120 characters. A missing motion gives the default text of the joint (`propose.TEXT`). The default texts are "turns about
its hinge or axle" (revolute) and "slides along its track" (prismatic). The default text of `unknown` is "moves
relative to its parent".

The function `_range` keeps `range` only for a finite number above 0 and at most
720 (`MAX_RANGE`). A string, a boolean, a list, not-a-number (NaN) and infinity give null. The answer's items match the parts by their
cleaned names.

A list without the VLM's fields gets `default_requirements`: the default text, no range and the source `default`. A
requirement of joint `unknown` accepts either moving joint in the host check.

### The user's own list

The function `propose_user(job)` reads the list from `job.json` `parts.list`. An empty list stops the stage with "the
job has no part list; type the parts". A list that breaks a rule stops the stage with "the part list: <reason>". The
proposal of a user list has the source `user`, the model null, the default requirements, no warnings and 0.0 s. A user
list needs no API key.

### The keys of run/proposal.json

| Key | Present | Content |
|---|---|---|
| `source` | always | `vlm` or `user` |
| `agent` | always | the job's agent: `astra`, `opus`, `fable` or `none` |
| `model` | always | the model name, or null for a user list |
| `effort` | VLM list | the effort of the request |
| `noun` | always | the object's noun, the job's prompt |
| `base` | always | the name of the base |
| `parts` | always | the list in normal form: `name`, `parent`, `joint`, `count`, `axis_hint` |
| `requirements` | always | the requirements: `part`, `joint`, `text`, `range`, `source` |
| `warnings` | always | the warnings of the answer, empty for a user list |
| `seconds` | always | the time of the request, 0.0 for a user list |
| `attempts` | VLM list | 1 or 2 |
| `answer` | VLM list | the scrubbed answer, at most 4,000 characters |
| `mode` | always | the parts mode that the job ran in |
| `confirmed` | after a confirmation | `true` |
| `edited` | after a confirmation | `true` when the confirmed list differs from the VLM's |

### The confirmation by the user

Before the `propose` stage runs, the runner sets `parts.confirmed` in `job.json` to `false`. After the stage, the
function `steps.pause_after` decides whether the job stops. The job stops when `run/proposal.json` has the source
`vlm`, the mode `vlm_edit`, and no `confirmed: true`. The job then waits with the status `review`. The proposal decides,
not the job's agent at that time, so a change of agent cannot skip the confirmation.

The user answers in one of these ways:

- `GET /api/jobs/{id}/parts` returns the proposal, the job's parts settings and `waiting`. The answer also holds the
  SAM 3 check image of the frame of view 0 (`photo`) and the check images of the part masks (`checks`).
- `POST /api/jobs/{id}/parts` with `{parts, api_key?}` takes an edited list. The list must pass `validate`, else HTTP
  400 with the reason. A job that does not wait for its list answers HTTP 409.
- `POST /api/jobs/{id}/continue` without `from` confirms the VLM's list unchanged.
- On the command line, `--resume ID` accepts the list, and `--resume ID --parts F` replaces the list.

The command line prints the list while the job waits and exits with code 3. Each part prints one line, such as "part:
lid: revolute on box body", with the count and the hint. The command also prints the path of the check image and the
two next commands.

A confirmation calls `Runner.resume` with `confirm_parts`. The runner runs the list through `validate` first, so a bad
list changes nothing. Then `propose.confirm` writes the list into `run/proposal.json`, with `confirmed` and `edited`.
The runner deletes the outputs of `parts` and every later stage, and writes the list and `confirmed: true` into
`job.json`. The build then goes on from the `parts` stage.

The function `propose.reconcile` decides the requirements of the confirmed list. A part keeps the old requirement with
the same slug and the same joint, under the confirmed name. A change of case therefore keeps the requirement. Any
other part gets the default requirement. A proposal written before requirements existed gives every part the default.

The runner adds these rules around the wait:

- A continue from a stage after `propose` fails while the list waits: "the job waits for its part list; confirm or
  edit it first".
- After a cancel or a failure while the list waited, a retry starts again at `propose` and stops at the list again.
- The calibration of a job with light detection and ranging (LiDAR) cannot change while the list waits (HTTP 409).
- A stale LiDAR scale or stale undistorted frames block the confirmation, because a run from those stages would drop
  the list.

### The API key and printed text

The API key goes from the key file into memory only. The stage never prints or stores the key. Every answer passes
through `agent_step.scrub` with every key of the file as soon as the answer arrives. The stored proposal and every
error message pass through the scrub again. The tests verify that no file of the job holds the key or a part of the
key.

## Part masks with SAM 3

### Purpose and command

The module `harpor.stage_a.part_masks` finds every instance of every part in every selected photo. The module runs in
`envs/sam3seg` as the first command of the `parts` stage, with `HF_HOME=$G/.cache/huggingface`.

```bash
python -m harpor.stage_a.part_masks --run J/run --proposal J/run/proposal.json \
    --out J/run/parts/sam3 [--threshold 0.4]
```

| Flag | Default | Meaning |
|---|---|---|
| `--run` | required | the run folder, with `input/images` |
| `--proposal` | required | `run/proposal.json` of the `propose` step |
| `--out` | required | the output folder, `run/parts/sam3` |
| `--threshold` | 0.4 | the lowest instance score (detection times presence) |

### Photos and prompts

The photos are the PNG and JPEG files of `run/input/images`, in natural order, without hidden files. These photos are
the selected views of the job, not the larger pool of candidate frames. A folder without photos stops the step with
"no PNG or JPG photos in <folder>".

The prompts come from `part_prompts(proposal)`: the base first, then the other parts, by their names in the proposal.
The prompt of a part is its name. The step segments the base too, because the vote needs the base masks. The base masks show which faces do not move and
which part masks hold the whole object. A list with the base alone gives no prompt, and the step then
loads no model. Two prompts with the same slug stop the step with "parts ... give the same folder twice".

### The segmenter

The segmenter is `sam3_masks.Segmenter`, the SAM 3 image model `facebook/sam3` of the transformers library. The model
runs on the GPU when one is there, else on the CPU. The segmenter encodes each photo once for all prompts
(`Segmenter.each`). The step keeps instances with a score of at least 0.4 (`--threshold`) and uses a pixel threshold of
0.5 for the masks. The instances of a prompt come sorted by score, highest first.

The step makes no pick, unlike the object masks of Stage A. The vote uses every instance. A part with no instance in
any photo goes into `not_found`, which is not an error.

### Files

| Path | Content |
|---|---|
| `run/parts/sam3/<slug>/<view>_<k>.png` | instance k of the part in that view: a grayscale PNG with the values 0 and 255, at the photo's size. The index k counts from 0 by score |
| `run/parts/sam3/part_masks.json` | every instance per part and view, the parts without instances, and the model record |
| `run/parts/sam3/check/<view>.jpg` | the photo with every instance tinted and outlined in its part's colour, labelled "<slug> <k>: <score>" |

| Key of part_masks.json | Content |
|---|---|
| `model`, `revision` | `facebook/sam3` and the snapshot name of its weights. The value of `model` is null when no model loads |
| `transformers`, `torch`, `device`, `load_seconds` | the versions, the device and the load time |
| `threshold`, `mask_threshold` | 0.4 and 0.5 |
| `seconds`, `peak_gib` | the run time, and the peak GPU memory in gibibytes (null on the CPU) |
| `views`, `size_wh` | the photo names in natural order, and each photo's width and height |
| `parts` | per part: `name`, `slug`, `instances` (the count) and `views` |
| `parts[].views[view][]` | per instance: `index`, `score` (4 decimals), `box_xyxy` (pixels, 1 decimal), `mask_px`, `file` |
| `not_found` | the parts with no instance in any photo |

The check image tints each instance with a weight of 0.35 and draws a 2 px outline in the part's colour. The colours
come from a list of 12, in the order of the parts. The image has at most 1,600 px on its long side. The label size is the image width divided by 60, at least 12 px.

A photo without instances shows "no part instance". The image has
JPEG quality 90. The web page shows these images next to the part list (`GET /api/jobs/{id}/parts`).

The step prints "PROGRESS <fraction>" after each photo, and the runner shows this fraction as the stage's progress.
The step writes all files into the temporary folder `run/parts/.tmp_sam3`. After the last photo, the step writes
`part_masks.json`, deletes the old output folder and renames the temporary folder. So a rerun replaces the folder as a
whole, and a run that stops early leaves the old folder. The step ends with one line per part, such as "'lid': 6 instances in 6 of 6 photos". A last line lists the parts that
no photo shows.

## The face vote

### Purpose and files

The **face vote** decides which part each face of the posed mesh belongs to. The command is
`python -m harpor.parts.stage vote --job J`, in `envs/sam3d` on the CPU. The module docstring of `harpor.parts.vote`
states that every step is deterministic.

| Input | Content |
|---|---|
| `run/posed.glb` | the Stage A mesh, loaded by trimesh with `force="mesh"` and `process=False`, then taken to frame W |
| `run/cameras.json` | per view: `name`, `K`, `w2c`, `width`, `height` and `mask` (see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement") |
| `run/masks/<view>.png` | the object mask of each view, when the file exists |
| `run/proposal.json` | the base and the parts |
| `run/parts/sam3/` | `part_masks.json` and the instance masks |

The vote writes `run/parts/faces.npz` and `run/parts/vote.json`. The face order of `faces.npz` is the order in which
trimesh loads `posed.glb` with `force="mesh"`. The split and the finish step rely on this order.

### Constants

| Name | Value | Base | Meaning |
|---|---|---|---|
| `render.MAX_SIDE` | 768 | px | the long side of each face-index map |
| `DILATE` | 0.01 | long side of the map | the growth of the object mask |
| `MAX_COVER` | 0.8 | object mask | an instance that covers more is the whole object, where the view has no base mask |
| `WHOLE` | 0.8 | base mask | a part instance that holds this much of the base mask is the whole object |
| `INSIDE` | 0.5 | instance pixels | the share for unions and duplicates in one view |
| `MIN_SHARED` | 0.1 | smaller instance area | the least shared area of two instances in one cluster |
| `MIN_IOU` | 0.5 | union area | the least intersection over union (IoU) of two instances in one cluster |
| `SEES` | 0.25 | best view's pixels | a view sees a cluster well with at least this share |
| `MIN_AREA` | 0.003 | surface area | the smallest part |
| `PIECE` | 0.1 | part area | a smaller second piece joins a neighbour |
| `GROW` | 0.1 | box extent | the growth of a part's reach on each side |
| `MIN_GROW` | 0.02 | object diagonal | the least growth of a part's reach |
| `SMOOTH` | 0.004 | object diagonal | the cost of a border per unit of its length |

The **object diagonal** is the length of the diagonal of the mesh's axis-aligned bounding box. A face is **in** an
instance when at least half of its visible pixels in that view lie inside the instance mask.

### Step 1: the mesh and its topology

The function `vote.load_mesh` loads `posed.glb` and maps the vertices to frame W with `frames.gltf_to_w`. A base whose
slug is `world` stops the vote with "the base cannot be called "world"; run propose again". The prompts are the names
of all parts other than the base.

The function `geometry.topology` builds a second mesh with coincident vertices merged. A textured GLB has its vertices
split along the texture seams, so its faces share no edges there. After the merge, face neighbours cross the texture
seams, and face i is still face i. The vote takes the face pairs (`face_adjacency`) and the face areas from this mesh.

### Step 2: the face-index maps

The function `render.face_ids` draws a **face-index map** for each view: an image whose pixels hold the index of the
nearest face, or −1. The map has at most 768 px on its long side (`render.scaled`), with the camera matrix K scaled to
match. The function projects the vertices with the OpenCV camera of the view. The function sorts the faces by mean depth and draws the farthest face first with `ImageDraw.polygon`. This painter's
algorithm leaves the nearest face on top.

The function skips a face with a vertex at a depth of 10^-6 or less, and a face outside the image. The function also
skips a face whose projected box is at least 8 times the image's long side. Faces with the same depth keep their order, so the face with
the higher index ends on top. A face counts as visible when the face holds at least one pixel. A face smaller than a pixel can hold none.

The function `vote.view_maps` then limits each map to the object. The object mask is `run/masks/<view>.png`, or the
mesh's own silhouette in the map when the file is missing. The vote grows the mask by 1% of the map's long side
(`DILATE`, at least 1 px), which is 8 px at 768 px. Pixels outside the grown mask become −1. The **visible pixels** of a
face are its pixels in the limited map.

### Step 3: the instances and the cover rules

The function `vote.instances` reads `part_masks.json` and resizes each instance mask to the size of the map. The mask is
then limited to the grown object mask. The function handles the base first. The kept base instances of a view form
that view's **base mask**, their union.

The function drops an instance for one of these reasons:

- The view is not in `cameras.json`: "the view is not in cameras.json".
- The limited mask has no pixel: "outside the object".
- A part instance holds at least 80% of the view's base mask (`WHOLE`): "holds N% of the base". Such an instance is the
  whole object.
- In a view without a base mask, an instance covers more than 80% of the object mask (`MAX_COVER`): "covers N% of the
  object". This rule also applies to every base instance.

In a view with a base mask, a part instance can cover most of the object and still pass. This rule serves a part
that is most of the object, such as the seat and backrest of a chair above its base.

### Step 4: unions and duplicates

The function `vote.overlaps` looks at the instances of one prompt in one view. The function measures, for each pair,
the share of the first instance's pixels that lie inside the second instance. The instances go in order of score,
highest first.

1. **Unions** come first. An instance is a union when the instance holds at least half (`INSIDE`) of each of two or
   more other instances. Those other instances must not be duplicates of each other. The reason reads "the union of instances [1, 2]".
2. **Duplicates** come next. In order of score, an instance is a duplicate when at least half of its pixels lie inside
   a kept instance of a higher score. The reason reads "a duplicate of instance 0".

A mask over two drawers is thus a union, even with the best score. Two masks of one drawer are one part, and the mask
with the lower score goes. The vote lists each dropped instance in `dropped_instances` with `prompt`, `view`, `index`
and `why`.

For each kept part instance, the function counts the face pixels inside the mask (`render.inside_pixels`). The
instance's **held faces** are the faces that have at least half of their visible pixels in that view inside the mask.

### Step 5: clusters across views

The function `vote.cluster` joins instances of one prompt from different views into **clusters**. Each cluster stands
for one physical part, such as one of three drawers. For each pair of instances of the same prompt from different
views, the function keeps only the held faces that both views see. The function then measures two overlaps:

- The IoU: the area of the shared faces over the area of their union.
- The shared share: the area of the shared faces over the smaller instance's full held area.

A pair joins when the shared share is at least 0.1 (`MIN_SHARED`) and the IoU is at least 0.5 (`MIN_IOU`). The
function merges the pairs in order of IoU, highest first, with a union-find. A merge never puts two instances of one
view into one cluster. The clusters keep the order of their first instance.

### Step 6: agreement and the cluster status

For each cluster, the vote takes the union of the held faces of its instances. The **support** of a cluster is the
area of these faces over the whole surface area. The function `vote.agreement` counts the views that see the cluster
well. These views are among the views that found the prompt at all. A view sees the cluster well when its visible
pixels of those faces reach at least 25% (`SEES`) of the best view's count.

A cluster gets one of three statuses:

- `dropped_small`: its faces hold less than 0.3% of the surface (`MIN_AREA`). The reason reads "its instances hold
  0.12% of the surface, less than 0.3%".
- `unconfirmed`: fewer than half of the views that see the cluster well hold one of its instances. The reason reads "only 1 of
  the 3 views that see its faces well and found 'lid' hold it".
- `found`: every other cluster.

The vote sorts the clusters by the order of their prompt in the proposal. Ties go to more views, then to more support,
then to the first instance. This order numbers the found parts.

### Step 7: the shares of each face

The vote makes one column per label: column 0 for the base and one column per found cluster. For each face and label,
the **share** is the face's pixels inside the label's masks over the face's visible pixels in the label's views.

- The base column counts the pixels inside the base masks, over the visible pixels of the views that have a base mask.
- A cluster's column counts the pixels inside its instances, over the visible pixels of every view that found its
  prompt. A view that found the prompt but holds no instance of this cluster thus counts against the cluster.

When a prompt has several found clusters, each face keeps the share of the cluster with the highest share only. A tie
goes to the cluster that comes first, which has more views. A face with no visible pixel in the views of a label has
the share 0 for that label.

### Step 8: the probabilities

The vote turns the shares into probabilities, least area first. The labels go in order of their support, smallest first. The base's support counts the faces that hold at least half
of their pixels in the base masks. Each label takes its share of the rest. The rest then goes to the base.

Let s_j be the share of label j and r the rest, which starts at 1. Each label in turn takes p_j = s_j × r, and then r
becomes r × (1 − s_j).

### Step 9: the first labels, the reach and the propagation

Each face that some view sees takes the label of its highest probability. A face that no view sees gets no label yet,
and the count of such faces is `unseen`.

The **reach** of a part limits the faces that the part can take without a view. The reach holds the faces whose
centroid lies in the oriented box of the part's labelled faces, grown on every side. Each half extent grows by 10% of
the box's extent along that axis (`GROW`), and by at least 2% of the object diagonal (`MIN_GROW`). The base reaches
every face. A label without faces reaches none.

The function `vote.propagate` then labels the unseen faces ring by ring. Each unlabelled face next to a labelled face
takes the most common label among its labelled neighbours, among the labels whose reach holds the face. A tie goes to
the lowest label. A face that never gets a label becomes the base. The count of faces labelled this way is
`propagated`.

The test of an unseen bottom shows the effect. The bottom of a box that no camera sees stays with the base, also where
a door touches the bottom.

### Step 10: regions by graph cuts

The function `vote.regions` turns speckled labels into whole regions. The function looks for the labels with the least
total cost, starting from the propagated labels.

- The **data cost** of a face is its area times (1 − its probability for the label). A face that no view sees has the
  data cost 0 for every label.
- The **border cost** of two neighbour faces with different labels is `SMOOTH` × the object diagonal × the length of
  their shared edge (`vote.edge_lengths`).
- Both costs are areas, so a border of length l costs as much as a strip of width 0.004 × diagonal.
- A seen face can now take any label. An unseen face keeps the limits of the reach.

The method is **alpha-expansion**. The method visits each label alpha in turn, and a minimum cut decides which faces
switch to alpha in one move. A move stays only when the move lowers the total cost by more than 10^-9 of that cost. One
cycle visits every label, and the method runs at most 5 cycles. The method stops after a cycle without a kept move.

A face outside the reach of alpha gets an extra cost for alpha. The extra cost is four times the sum of the weights of the face's pairs, plus the spread of its data costs. This extra
cost exceeds any saving of a switch. A switch to a label
outside the reach is undone after the cut. The count of faces whose label changed is `relabelled`.

Each move splits the cost of a pair (a, b) into node costs and one graph edge. Let A be the pair's current border cost,
B the cost when only face b switches, and C the cost when only face a switches. With x = 1 for a face that switches, the pair cost is `A + (C - A) x_a - C x_b + (B + C - A)(1 - x_a) x_b`. The edge
weight `B + C - A` is never negative, because the border cost is the same for any two different labels. Such a border
cost is a Potts cost.

The function `vote.min_cut` solves each move with scipy's `maximum_flow` and Dinic's method. The graph has one node per
face, a source and a sink. The function scales the capacities to integers so that every flow stays below 2^31. The reason is that scipy
stores flows as 32-bit integers. The faces that the residual graph cannot reach from the source switch to alpha.

### Step 11: small pieces

A **piece** is a connected set of faces of one label, joined through shared edges. The function `vote.cleanup` moves
each piece that is not the largest piece of its label and holds less than 10% of the label's area (`PIECE`). The piece
joins the neighbour label that the piece shares the most edges with. A piece with no neighbour of another label keeps its
label. The cleanup runs once. The count of moved faces is `absorbed`.

### Step 12: parts left too small

After the cleanup, the vote drops each part with less than 0.3% of the surface area. Its cluster gets the status `dropped_small`. The reason names the share that the vote left and the share that its
instances hold. The faces of the part lose their label and take their neighbours' labels by propagation, without the limits of
the reach. These faces add to `absorbed`.

### Step 13: scores, numbers and names

The **score** of a face is the probability of its final label, and 0 for a face that no view sees. The vote then
numbers the found parts 1, 2 and so on in the cluster order, with the base as 0. The function `vote.names_for` names
them:

- A prompt with one found cluster gives its slug, such as `lid`.
- A prompt with several found clusters gives `<slug>_1`, `<slug>_2` and so on.
- A name that the base, another part or `world` already has gets `_2`, `_3` and so on. A part named like the base
  "box" becomes `box_2`, and a part "World" becomes `world_2`.

A warning says when a prompt has found clusters, but not as many as the proposal's count: "part 'drawer': 2
found, the proposal says 3". Another warning names a prompt that `part_masks.json` lacks.

### The file faces.npz

| Array | Type and shape | Content |
|---|---|---|
| `part` | int32, (F,) | the part number of each face, 0 for the base |
| `names` | string, (P,) | the link name of each part number, the base first |
| `centroids` | float64, (F, 3) | each face's centroid in frame W, for the split in Blender |
| `score` | float32, (F,) | the probability of the face's part, 0 for unseen faces |

F is the face count of `posed.glb`, and P is the number of found parts with the base. The vote writes the file under a
temporary name and then renames the file, so a vote that stops early leaves the old file whole.

### The file vote.json

| Key | Content |
|---|---|
| `base` | the link name of the base |
| `names` | the link names, the base first |
| `clusters` | the cluster records, in the order below |
| `dropped_instances` | the dropped instances: `prompt`, `view`, `index`, `why` |
| `views` | per view: `name`, `size_wh`, `visible_faces`, `object_px` |
| `counts` | `faces`, `instances` (kept), `unseen`, `propagated`, `relabelled`, `absorbed` |
| `settings` | the constants of the run, from `max_side` to `smooth` |
| `warnings` | the warnings |
| `seconds` | the run time |

The `clusters` list holds four kinds of record, in this order:

1. The base: `name`, `role` `base`, `prompt`, `slug`, `status` `found`, `faces`, `area_share`, `confidence`,
   `visibility`, `views` (the views with a base mask) and `support_share`.
2. Each found part: the same keys with `role` `part`, plus `instances` (the instance indices per view).
3. Each cluster that was not found: `name` null, `status`, `why`, `faces` 0, `views`, `instances` and `support_share`.
4. Each prompt without any cluster: `name` null, `status` `not_found` and `faces` 0.

The `area_share` of a part is its share of the surface area, with 5 decimals. The `confidence` is the area-weighted mean
score of its faces, with 4 decimals. The `visibility` gives, per view, the share of the part's area that the view sees.

The stage prints one summary line, such as "vote: 768 faces, 2 parts (box_body, lid) in 1.2 s". The part count
includes the base. One line per found part gives its faces, its share of the surface and its confidence. One line per
prompt with lost clusters counts them by status, such as "'knob': 1 dropped_small".

## The whole step

The command `python -m harpor.parts.stage whole --job J` replaces the part masks and the vote for a job that skips the
split (`parts.split` false). The function `vote.whole` puts every face of `posed.glb` into the base and reads no part
mask. A base whose slug is `world` stops the step, as in the vote.

The step writes the same two files as the vote:

- `run/parts/faces.npz`: `part` all 0, `names` with the base alone, the face centroids, and `score` all 1.
- `run/parts/vote.json`: the base with all faces, `area_share` 1.0, `confidence` 1.0, empty `visibility` and `views`,
  and `support_share` 1.0. Every other part of the list has the status `not_found` and the reason "the split was
  skipped: the agent cuts the parts". The counts are 0 except `faces`, `settings` is `{"split": false}`, and the
  reason is the one warning.

The stage prints a line such as "whole: 768 faces, all in box_body; the split is skipped, and the agent cuts lid". The
split and the finish step then run unchanged. So `parts.glb` holds one object, the base, and `parts.json` has no seam.
Each moving part of the list gets a requirement with a reserve, which the agent cuts out with `add_part`.

## The split into parts.glb

### The command and the container

The command `python -m harpor.parts.stage split --job J --sif SIF [--blender CMD]` runs the Blender script
`harpor/agent/blender/split_parts.py`. The step needs `--sif` or `--blender`, else "split needs --sif or --blender".
The function `stage.split_command` builds the container with `controller.sif_blender`. The container sees only
`J/run`, read-write at its host path, and the Blender scripts, read-only at their host path. A docker sandbox also gets
no network.

The flag `--blender CMD` replaces the container and Blender with a command, split like a shell. The tests
pass the fake Blender of `harpor.agent.fake_agent` this way.

The step runs Blender without a window, with the four paths in `J/run`:

```bash
blender -b --factory-startup --python-exit-code 1 --python split_parts.py -- \
    POSED.glb FACES.npz OUT.glb REPORT.json
```

The step runs these actions:

1. The step deletes `run/parts.glb`, `run/parts.json` and `run/parts/split_report.json`.
2. The step runs the Blender command above.
3. Blender's output goes to `run/parts/split.log`. The run has at most 600 s (`SPLIT_TIMEOUT_S`) and its own process
   group.
4. A timeout, or a Blender that does not start, stops the step with "split failed: <error>; see <log>". The step kills
   the whole process group, because Blender can run inside Apptainer.
5. An exit code other than 0, or a missing report, stops the step with "split failed (exit N); see <log>".
6. The step reads the report and prints one line per part, with its faces, cap faces, holes and open seam edges.

The command line installs a handler for SIGTERM, so a Cancel in the web app also kills Blender's process group.

### What Blender produces

The script `split_parts.py` imports `posed.glb` with Blender's stock glTF importer, so Blender's world coordinates are
frame W. The script uses only `bpy`, `bmesh`, `mathutils` and numpy, because the Blender of the SIF has no trimesh. The
script runs these steps (see the chapter "The agent's helper commands and Blender scripts" for each line):

1. The script bakes each object's transform into its mesh, removes every other object and joins the meshes into one.
2. The script finds the part of each polygon. When the polygon count and the centroids match `faces.npz` within
   10^-4 of the centroids' diagonal, the mapping is `order`. Otherwise each polygon takes the part of the nearest
   centroid (`nearest`), and a polygon without a centroid within that distance goes to the base.
3. The script clears custom split normals and welds coincident vertices within 10^-6 of the diagonal. The script marks
   each edge between two parts as a cut edge, with sharp shading.
4. For each part, the script copies the mesh, deletes the faces of the other parts and closes the cut holes with caps
   (`cutting.cap`). The script leaves out a part without faces, with a warning.
5. The script exports the objects as a GLB, imports the GLB again and compares the mesh object names with the parts. The script writes the report before this comparison, so the report exists also when the names differ.

A **cap face** closes a cut hole. The fill tries `edgeloop_fill`, then `holes_fill`, then a fan of triangles from a new
vertex at the centre of each closed loop. The script turns each cap face against its neighbour. Each cap face gets material 0, flat
shading and one mean texture coordinate (UV) for all its corners. A cap with more than 3 corners becomes a fan from its centre,
because Blender's triangulation of a bent loop left slivers without area. The surface check of the agent tells a cap
from the object's own surface by these marks.

The resulting `run/parts.glb` holds one mesh object per found part, named with the link name. Each object is a root
node without a transform, and its vertices keep the coordinates of the posed mesh.

### The file split_report.json

| Key | Content |
|---|---|
| `faces_in`, `faces_npz` | the polygons of the import and the faces of `faces.npz` |
| `mapping` | `order` or `nearest` |
| `unmatched` | the polygons that went to the base without a matching centroid |
| `welded_vertices` | the vertices that the weld merged |
| `custom_normals_cleared` | `true` when the script cleared the custom split normals |
| `parts` | per part: `name`, `faces`, `cap_faces`, `holes`, `open_seam_edges`, `fill` (the fill methods) |
| `names_again` | the mesh object names after the import of the new GLB |
| `warnings`, `seconds` | the warnings and the run time |

The count `holes` is the number of faces that the fill made before the fans. The count `open_seam_edges` is the number
of cut edges that stay open after the fill.

## The finish step and run/parts.json

### The steps of finish

The command `python -m harpor.parts.stage finish --job J` writes `run/parts.json`, the done marker of the `parts`
stage. The function `stage.finish` runs these steps:

1. The function reads `run/parts/vote.json`, `run/proposal.json`, `run/parts/split_report.json` and the arrays `part` and
   `names` of `run/parts/faces.npz`. The function deletes an old `run/parts.json`.
2. `parts.glb` must pass `controller.check_glb`, else "parts.glb: <reason>". The function `check_glb` covers parsing, a new import, finite vertices, materials, node trees and
   image sizes. A GLB with joints must also hold a valid joint tree.
3. The mesh node names of `parts.glb` must be the found parts, else "parts.glb has the mesh nodes [...], not the parts
   [...]". An unnamed node counts as "None".
4. Every mesh node must be a root node without a transform, else "parts.glb: the nodes [...] are not flat root nodes
   without a transform". A transform is any matrix, translation, rotation or scale other than the identity.
5. The face count of `posed.glb` must equal the length of `part`, else "faces.npz has N faces, posed.glb M; run vote
   again".
6. The function computes the seams (`geometry.seams`) and the pieces (`geometry.pieces`) on the welded topology of the
   posed mesh, with the vote's labels.
7. The function finds the parent of each found part (below), builds the part entries and the requirement records, and
   writes `run/parts.json`.

### The parent of a found part

The function `stage.parents` gives each found part its parent link. The base has none. The parent is the link of the
part's proposal parent. When the proposal parent has several found links, such as two drawers, the link with the
longest seam to the part wins. A tie goes to the link that comes first. When the vote found no link of the proposal parent, the rule moves up to that parent's own parent, up to the base.

### The requirement records

The function `stage.requirements` expands the proposal's requirements to the found links. A proposal without the key
`requirements` gets `propose.default_requirements`. For each requirement, let c be the part's count and f the number of its found links. The function makes max(c, f)
records, numbered `r1`, `r2` and so on:

- One record per found link, in the vote's order, with the status `found`.
- Then one record with the status `not_found` and `part` null for each missing copy.
- The first c records are required. A found link beyond the count is not required, so an agent that joins a fragment to
  its part does not miss a required link.
- A dropped or unconfirmed cluster makes no record of its own.

A record with the status `not_found` gets a **reserve**: the link name that the agent can create for the part with
`add_part`. The reserve is the slug of the part when the requirement has one record, else `<slug>_<k>` for record k.
The function `stage._free` adds `_2`, `_3` and so on until the name differs from every link and every other reserve.
For example, one of two drawers found as `drawer` leaves the reserve `drawer_2`. When a found part "drawer 2" already
has the link `drawer_2`, the reserve becomes `drawer_2_2`.

The parent of each record is a link that can carry the part (`stage._parent_links`). The candidates are the found
links of the proposal parent in the vote's order, then the reserves of that parent. A parent with neither moves up to
its own parent, up to the base. A fixed part without a found link has no requirement and so no reserve, and its
children move up past that part.

- A found record keeps the parent from the seam rule when that parent is a candidate, else the record takes the first candidate.
- A missing record takes the candidate of its own index when the counts match, else the first candidate. Five missing
  caster wheels thus hang on five caster forks, one each.
- When the parent part has more than one link, the record lists all of them as `parents`. The host check accepts a
  joint on any of them.

Each record also gets the fields of Equation 2 of the paper (`stage.eq2_fields`). The part and its parent come first,
then the action, the observation, the test and the scope:

| Key | Value |
|---|---|
| `kind` | `joint` |
| `joint` | `revolute`, `prismatic` or `unknown`. The value `unknown` accepts either moving joint |
| `text` | the requirement's text. A prismatic range adds " (full travel about 40 cm)" |
| `action` | `{"type": "sweep", "directions": ["lower", "upper"]}` |
| `observe` | `{"type": "joint_range", "relative_to": "parent"}` |
| `test` | `{"min_span": <range in radians, 3 decimals>}` for a revolute range, else empty |
| `scope` | `{"start": "mesh pose, every joint at 0", "base": "fixed", "gravity": false}` |

A revolute range of 90 degrees gives `min_span` 1.571, and 360 degrees gives 6.283. A prismatic range goes into the text
only, because a length depends on the scale, which is an estimate without LiDAR. The host check grades a span against
`min_span` (see the chapter "Host checks, the judge and LiDAR geometry").

### The keys of run/parts.json

| Key | Content |
|---|---|
| `version`, `frame` | 1 and `"W"` |
| `glb`, `glb_sha256` | `"parts.glb"` and the Secure Hash Algorithm 256 (SHA-256) hash of its bytes |
| `noun`, `base` | the object's noun and the link name of the base |
| `source`, `agent`, `model` | from the proposal |
| `parts` | the part entries: the found parts, the base first, then the lost parts |
| `requirements` | the requirement records |
| `seams` | the seam entries |
| `split` | `mapping`, `unmatched`, `welded_vertices` and `custom_normals_cleared` of the split report |
| `warnings` | the warnings of the proposal, the vote and the split |

| Key of a found part | Content |
|---|---|
| `name`, `role`, `prompt` | the link name, `base` or `part`, and the name in the proposal |
| `parent` | the parent link, null for the base |
| `joint_guess` | `fixed` for the base, else the proposal's joint or `unknown` |
| `axis_hint` | the proposal's hint, or null |
| `faces`, `area_share`, `confidence` | the face count, the share of the surface and the mean score |
| `status` | `found` |
| `aabb` | the axis-aligned box: `min`, `max`, `center`, `extent` |
| `obb` | the oriented box: `center`, `axes`, `extents`, `corners` |
| `visibility`, `views` | the share of the part's area that each view sees, and the views of its instances |
| `cap_faces`, `open_seam_edges` | from the split report, or null |
| `pieces`, `largest_piece` | the connected pieces of the part and the area share of the largest, 4 decimals |

A part with two sizeable pieces often holds the surfaces of two things. The agent can then move faces with
`move_faces`. A lost part has `name` null, `role` `part`, its `prompt` and `faces` 0. Its `parent` is the name of its proposal
parent, not a link. The entry also holds `joint_guess`, `axis_hint`, `status` and `why`. The status is `not_found`,
`dropped_small` or `unconfirmed`.

| Key of a requirement record | Content |
|---|---|
| `id` | `r1`, `r2`, ... |
| `part`, `prompt` | the link, or null when not found, and the name in the proposal |
| `parent`, `parents` | the parent link, and all candidate links when there are several |
| `kind` to `scope` | the fields of Equation 2 above |
| `source` | `vlm` or `default` |
| `status`, `required` | `found` or `not_found`, and `true` for the first c records |
| `reserve` | the link name to create, only for a `not_found` record |

The stage prints one line per moving part, such as "lid > box_body : revolute, confidence 0.97". A part in several
pieces adds the share of its largest piece. One line per requirement follows, such as "r1 'lid': joint revolute,
found". One line per seam gives its edges, its length, its line count and the first fitted line.

## Seams, boxes and hinge-axis candidates

The module `harpor.parts.geometry` describes the parts of a split mesh in frame W. The finish step uses all of its
functions.

- `topology(vertices, faces)` builds a trimesh mesh with coincident vertices merged. Face neighbours then cross the
  texture seams, and the face order stays the same.
- `pieces(mesh, label, n)` counts, per label, the connected pieces of its faces through shared edges, and the area
  share of the largest piece. A label without faces gives (0, 0.0).
- `aabb(points)` gives `min`, `max`, `center` and `extent` of the points.
- `obb(points)` gives the oriented box of `trimesh.bounds.oriented_bounds`: `center`, `axes` (rows, longest first),
  `extents` and the 8 `corners`. The function falls back to the axis-aligned box when trimesh fails or gives values that
  are not finite. Too few points or flat points can cause such a failure.

The axes of an oriented box are unit rows in the order of their extents, longest first. Each axis points so that its
largest component is positive. When the three rows form a left-handed set, the third axis turns around. The corners
are the centre plus every sign combination of the half extents along the axes.

A **seam** is the set of mesh edges where two parts meet. The function `seams(mesh, part_ids, names)` lists one entry
per pair of parts that share edges, sorted by the pair. The base, part 0, thus comes first in each of its pairs.

| Key of a seam | Content |
|---|---|
| `parts` | the two link names |
| `edges` | the number of shared edges, each counted once |
| `length` | the total edge length, in the units of the posed mesh |
| `center` | the length-weighted mean of the edge midpoints |
| `lines` | up to 4 straight lines: `p0`, `p1`, `direction`, `length`, `inlier_share`, `normals` |
| `normals` | per side, the area-weighted mean normal of the faces along the seam |

The **seam lines** are the hinge-axis candidates of the agent. The function `fit_lines` finds them by a greedy random
sample consensus (RANSAC) on the seam edges:

1. The tolerance is the larger of 2% of the edges' bounding diagonal and half the median edge length.
2. A line holds an edge when both ends of the edge lie within the tolerance of the line.
3. A line scores the held length, each edge weighted by `1 - (d / tol)^2`. Here d is the distance of the edge's farther
   end from the line, and tol is the tolerance.
   This weighting is the M-estimator sample consensus (MSAC). A line that runs along the edges thus beats a slanted
   line that holds a few more.
4. The candidate lines run through the midpoints of two edges. With 30 edges or fewer, the function tries every pair.
   With more edges, the function tries 400 random pairs from a generator with seed 0, so the result is deterministic.
5. The function refines the best line by principal component analysis (PCA) of the held endpoints, weighted by edge
   length. The
   line always takes the refined direction. The line keeps the refined line's held edges when the refined line scores
   at least as high, else the first line's.
6. The function removes the held edges and looks for the next line. The search stops at 4 lines, or when the edges
   left, or the next line's edges, hold less than 5% of the total length.

Each line runs from `p0` to `p1`, the extreme projections of its held endpoints on the line. The `direction` is a unit
vector whose largest component is positive. The `inlier_share` is the line's share of the seam length, with 4 decimals.
Each line's `normals` give the mean normal of each side along that line only. Along a closed seam, such as a lid's, the
seam's own mean normals cancel out, so the line normals tell the sides apart better. A normal sum shorter than 10^-12
gives [0, 0, 0].

A lid cut at three quarters of a box's height gives one seam with four lines, one per side of the box. Each line has an
inlier share of 0.25, and its normals point out of that side.

## The joint schema

### Where a joint lives

The module `harpor.parts.joints` defines the **joint spec** of an articulated GLB. A part's joint lives on the part's
glTF node as `extras.harpor_joint`, a JSON string. Blender exports string custom properties as extras reliably, and
readers accept a dict too. The node's name is the child. The module uses only numpy, json and math, so a Blender script can import the module.

```json
{"version": 1, "frame": "W", "parent": "box_body", "type": "revolute",
 "origin": [0.0, -0.3, 0.2], "axis": [-1.0, 0.0, 0.0], "lower": 0.0, "upper": 1.5}
```

| Key | Rule | When the joint is fixed |
|---|---|---|
| `version` | must be 1 | required |
| `frame` | `W` or `S`. All joints of a GLB share one frame | required |
| `parent` | a mesh node name, or `world` for a fixed base | required |
| `type` | `revolute`, `prismatic` or `fixed` | required |
| `origin` | 3 finite numbers, a point of the frame | optional, default [0, 0, 0] |
| `axis` | 3 finite numbers, unit length within 10^-6 | optional, default [1, 0, 0] |
| `lower`, `upper` | finite numbers with lower ≤ 0 ≤ upper | optional, default 0 and 0 |

### Frames, the pose and the limits

The `origin` and the `axis` are coordinates of the frame, not of the node. Frame W is the camera frame of view 0, which
is Blender's world. Frame S is the gravity frame of `harpor.physics.align`. The mesh in its stored shape is the pose q = 0, so
every range holds 0. The limits are in radians for a revolute joint and in metres for a prismatic joint.

The schema has only these three types. A revolute joint turns about the axis line through the origin. A prismatic joint
slides along the axis. A fixed joint has no joint coordinate (`STATIC`). A moving joint needs lower < upper, because
MuJoCo (Multi-Joint dynamics with Contact) refuses a range of zero. A part that cannot move must use the type `fixed`.

A **full turn** is a revolute joint whose range, upper − lower, is at least 2 pi − 0.01 rad (`FULL_TURN_TOL` is
0.01 rad). A wheel and a
caster's swivel are full turns (`joints.full_turn`). The physics exports give a full turn no limit.

### The validation rules

The function `joints.validate(joints, node_names)` returns the problems as sentences. An empty list is a valid tree,
and an empty joint set is valid too. The problems are:

- A mesh node has no name, two mesh nodes share a name, or a mesh node is named `world`.
- A joint is not an object, or its child names no mesh node.
- `version` is not 1, `frame` is not `W` or `S`, or `type` is not one of the three types.
- The part is its own parent, a joint other than `fixed` has the parent `world`, or the parent is not a mesh node.
- `origin` or `axis` is not 3 finite numbers, or `axis` is not a unit vector. A moving joint needs both. The rules test a fixed joint only on the keys that the
  joint gives.
- `lower` and `upper` are not finite numbers, the range does not hold 0, or a moving joint has lower = upper. A fixed
  joint with either key needs both.
- The joints mix the frames W and S.
- The parent chains form a cycle, reported once per cycle, such as "lid -> drawer -> lid".
- The joints have more than one root.

The **root** of a child is the first link of its parent chain that has no joint, or that hangs from `world`. A link
other than the root that has no joint is **loose**. A loose link is valid. The physics export welds the loose link to another link. The function `controller.check_glb` runs `validate` on every GLB that holds joints, so a candidate with a bad
joint tree fails.

### The tree, loose links and welds

The module offers these helpers for the exports and the host:

- `tree(joints, links)` returns the root, the jointed children of every link in link order, and whether the base is
  fixed (`parent` `world` on the root). Without joints, the root is the first link. A cycle or several roots raise
  `ValueError`.
- `loose(joints, links, root)` lists the links that are neither the root nor jointed.
- `parents(doc)` maps each glTF node to its parent node, and raises `ValueError` for a cycle, which glTF forbids.
- `holders(doc)` maps each mesh node to its nearest ancestor node that holds a mesh.
- `welds(joints, links, root, held)` maps each loose link to its holder, else to the root. A tray parented to a drawer
  in Blender thus moves with the drawer.
- `read_joints(doc)` and `write_joints(doc, joints)` read and write the extras. The writer removes `harpor_joint` from
  every other node, and refuses a child that names no node. `load(path)` reads both the joints and the mesh node names
  of a GLB file.

### The transforms

The function `transform(joints, T, frame)` moves joints by a rigid 4 × 4 matrix T. The origin moves as a point, R o + t,
and the axis as a direction, R a, normalized again. The result has the new frame and the defaults of a fixed joint
filled in. The `align` stage uses this function to move the joints from W to S.

The function `joint_transform(joint, q)` gives the 4 × 4 motion of the child at the joint value q. A revolute joint
turns by q radians about the axis line through the origin: the rotation R and the shift o − R o. The rotation follows the Rodrigues formula `R = I + sin(q) K + (1 - cos(q)) K^2`. K is the cross-product matrix of
the unit axis. A prismatic
joint shifts by q a, and a fixed joint gives the identity.

The function `axis_rotation(axis)` gives the unit quaternion (w, x, y, z) of the shortest turn from +x onto the axis.
The quaternion is (1 + a_x, 0, −a_z, a_y), normalized. Its scalar part is one plus the dot product of +x and the axis
a. Its vector part is the cross product of +x and a. When 1 + a_x is below 10^-9, the axis points along −x, and the result is a half turn about z,
(0, 0, 0, 1). The export to the Universal Scene Description (USD) uses this quaternion, because USD joints turn about or slide along
their local x axis.

## What the articulation session receives

The `agent` stage runs an articulation when the job is articulated and `run/parts.glb` exists (`agent_step.mode`).
The stage stops with "no .../run/parts.json; the parts stage did not finish" when the description is missing.
`HARPOR_MUJOCO` must name the Python of `envs/mujoco`, else the stage stops before the session runs. The runner exports
this variable for the agent stage of an articulated job.

The function `controller.prepare_session` writes the session folder S, which is `J/agent/s`:

- `S/original.glb` and `S/work/original/original.glb`: copies of `run/parts.glb`.
- `S/work/input/parts.json`: a copy of `run/parts.json` for the agent.
- `S/control/parts.json`: the copy that the host check reads, out of the agent's reach.
- `S/work/input/manifest.json`: `mode` `articulation`, `parts` `input/parts.json`, and a source line. The source line ends with "split into parts by SAM 3 part masks (input/parts.json)". A job that skips the split
  gets "not split: one part object, and input/parts.json lists the parts to cut out of it" instead.

The build round of an articulation has 1,500 s (`agent_step.ARTICULATED_BUDGET_S`). Two office chair runs needed more
than 900 s (1,031 and 1,152 counted seconds), and the owner chose 1,500 s on 2026-11-25.

The agent has five more
helpers: `set_joint`, `add_part`, `move_faces`, `review_articulation` and `simulate`. The helper `add_part` accepts only
a reserve of `S/control/parts.json`, and its source defaults to the requirement's parent. The host check reports
`part_missing` until a mesh object with the reserve's name exists.

The chapter "Stage B: the agent session" describes the rounds. The helpers are part of the chapter "The agent's
helper commands and Blender scripts". The host check is part of the chapter "Host checks, the judge and LiDAR
geometry".

## Exports with one link per part

The deliverable of an articulation is a GLB with joints in frame W. The `align` stage tests the joints, refuses joints
that are not in frame W, and moves them to frame S with `joints.transform`. The `align` stage of an articulated job also
writes one GLB per link into `J/physics/links`. The material transfer then voxelizes each link on its own grid. Each voxel takes the materials of the nearest voxels
that the `vomp` stage predicted on the whole object.

The simulation models then hold one link per part:

- The MuJoCo XML format (MJCF) has one body per link, nested under its parent, with a hinge or slide at the joint's
  origin and axis. The MJCF welds a loose link to its holder, else to the
  root.
- The Unified Robot Description Format (URDF) has one link per part and one joint per jointed part. A full turn
  becomes a continuous joint.
- The USD file has an articulation root with one rigid body per link, and one joint per link from its parent.
- In all three models, a full turn has no limit, and a link without a joint gets a fixed joint or a weld.

The chapter "Physical properties and simulation models" describes these exports, the wheels and the masses of the
links.

## Tests

The tests run without SAM 3, Blender or an API. The tests use stand-ins for the segmenter, the VLM clients and
Blender.

- `tests/test_parts_stage.py` builds a job of a 40 × 30 × 30 cm box seen from six cameras. A stand-in segmenter finds
  the lid, and the fake Blender splits the mesh. The file verifies the whole step and the full chain of vote, split
  and finish. The file also verifies the keys of `parts.json`, the proposal's requirements or the defaults, and the
  refusal of a GLB without the part nodes. Further tests cover the log of a failed split, the container binds and the
  parent rule. Other tests cover the record counts, the reserves, and copies of a part on copies of its parent.
- `tests/test_parts_vote.py` builds run folders of a textured box with rendered masks. Its cases cover a lid seen in
  every view, two drawers listed in either order, and a small knob that the vote drops. Further cases cover an unseen
  bottom that stays with the base, and a part that SAM 3 never found. Unit tests cover the clustering, the
  propagation, the cleanup, the min cut against brute force and the graph-cut regions. Other tests cover the names,
  an unconfirmed cluster, unions and duplicates, the base masks, the grown object mask and the reserved name `world`.
- `tests/test_parts_geometry.py` verifies that the topology merges texture seams and keeps the face order. A box cut
  at 75% of its height gives one seam with four lines. Three labels give the seam pairs that touch. A jagged seam
  still gives its line, and a turned block gives both boxes, with the fallback for flat points.
- `tests/test_parts_render.py` verifies the near side and the silhouette of a box, occlusion and the skipped faces.
  The file also verifies a turned camera and the scaled camera matrix. A speed test draws 327,680 faces in six views
  in less than 30 s.
- `tests/test_propose.py` verifies the normal form, each rule of `validate`, the fixed base, the parser and
  `from_answer`. The file verifies the requests of Opus, Fable and Astra, the retry and the range limits. Other cases
  cover the default requirements, the scrub of keys, also of keys spelt with escapes, and the removal of control
  characters. The last cases cover the API error messages, a user list without a key, `confirm` and `reconcile`.
- `tests/test_joints.py` verifies the round trip of joints through a GLB and each rule of `validate`. The file also
  verifies the refusal of a soft joint, the tree, loose links and welds to the nearest mesh ancestor. Further cases
  cover the refusal of node cycles, `transform`, `full`, `joint_transform` and `axis_rotation`.
- `tests/test_part_masks.py` verifies that the step writes every instance of every part, in natural
  order, with the threshold 0.4. The file also verifies that a rerun replaces the whole folder and that a list with the base alone
  loads no model. Further cases cover bad input, and the base as the first prompt of the command line.

Three other files test the settings around these steps. `tests/test_webapp_jobs.py` covers the skip of the split, the
pause after `propose` and old jobs without the parts stages. The same file runs a fake articulated build in each
parts mode. `tests/test_webapp_server.py` covers the articulated settings of the Start route and the part list
routes. `tests/test_webapp_run.py` covers `--edit-parts` with an accepted or a replaced list, and a typed list
without an agent.
