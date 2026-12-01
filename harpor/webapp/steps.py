"""The stages of a web-app job, the command that runs each one on the GPU machine, and when each one is done.

Every stage is one subprocess, `bash -c SCRIPT`, so the server itself needs only envs/web. The
scripts are those of our runs on the GPU machine: the same interpreters by full path and the same environment
lines, with G the root (HARPOR_ROOT, by default ~/harpor), C the repo (Config.code) and the job folder J under
G/webapp_runs (or WEBAPP_RUNS). "The SIF" below is the agent's sandbox: G/sif/harpor-agent.sif under Apptainer, or
"docker:IMAGE" from HARPOR_SANDBOX, whose containers run beside HARPOR's own docker container (controller.container):

  topics   envs/web     video topics            frames/topics.json (rosbag input; skipped for a video and
                                                a Stray Scanner capture)
  frames   envs/web     video analyze           frames/meta.json
  extract  envs/web     video extract           every pool frame in scene/images; with job.json "undistort",
                                                pinhole frames and frames/undistort.json of the job's
                                                calibration (a new calibration makes it stale)
  masks    envs/sam3seg sam3_masks              scene/sam3_<slug>/sam3.json, >= 2 frames masked
  prep     envs/sam3d   mvsam3d prep            pool/prep.json
  da3      envs/da3     mvsam3d da3             pool/da3_output.npz with every pool view
  lidar    envs/web     lidar scale             pool/lidar.json "ok", made with the job's calibration and
                                                its source's lidar_scale.VERSIONS (skipped without LiDAR); the
                                                metric scale from LiDAR, which select applies
  select   envs/web     views select            selection.json "ok" and run/da3_output.npz
           (the job pauses here for review unless auto_continue)
  sam3d    envs/sam3d   mvsam3d sam3d           run/pose.json
  vomp     envs/vomp11  physics/vomp_run.py     run/vomp/summary.json (whole canonical object)
  place    envs/sam3d   mvsam3d place           run/placement.json
  propose  envs/sam3d   parts.stage propose     run/proposal.json (skipped for a rigid object); it takes
                                                the job's key unless the parts mode is "user"
           (a "vlm_edit" job pauses here for review until the user confirms the list, whatever
           auto_continue says; a retry after a cancel stops here again)
  parts    envs/sam3seg part_masks, then        run/parts.json, written last (skipped for a rigid object);
           envs/sam3d   parts.stage vote, split a job that skips the split runs "whole" in place of the
                        (Blender in the SIF)    part masks and the vote
                        and finish
  agent    envs/sam3d   agent_step --agent A    agent/result.json (skipped below 0.5 mask IoU, or when
                        --lidar-geometry M
                                                the job's agent is "none"); it refines posed.glb (BUDGET_S),
                                                or gives the parts of an articulated job their joints
                                                (ARTICULATED_BUDGET_S), with repair rounds after the host's
                                                check of each candidate (harpor.agent.validate; for joints it
                                                runs MuJoCo in envs/mujoco: HARPOR_MUJOCO, and the judge)
  align    envs/sam3d   physics_auto align      physics/aligned.json and physics/summary.json: the final
                                                mesh upright, in frame S, and VoMP's materials moved onto
                                                it (onto each link of an articulated object) for the mass,
                                                the COM and the inertia
  estimate envs/sam3d   estimate_step           "estimate" in physics/summary.json, and
                        --agent A               physics/estimate_views.jpg: the job's model gives the
                                                friction in one request
  mjcf     envs/mujoco  physics.mjcf            physics/mjcf/mjcf.json with "compiled"
  usd      envs/mujoco  physics.usd             physics/usd/usd.json with "checked"
  urdf     envs/mujoco  physics.urdf            physics/urdf/urdf.json with "checked"
           (estimate, mjcf, usd and urdf are skipped when the job's agent is "none": NO_KEY_SKIP)
  turntable                                     turntable/turntable.json, written last (skipped unless
           envs/sam3d   turntable render        job.json "turntable"): a 360 video of the GLB that
                        (Blender in the SIF),   physics used, turned upright. Its failure warns and
           envs/web     turntable encode        does not fail the job (OPTIONAL)
  package  envs/web     jobs package            results.zip
"""

import json
import os
import shlex
from dataclasses import dataclass
from pathlib import Path

from harpor.fileio import read_json

NAMES = ["topics", "frames", "extract", "masks", "prep", "da3", "lidar", "select", "sam3d", "vomp", "place",
         "propose", "parts", "agent", "align", "estimate", "mjcf", "usd", "urdf", "turntable", "package"]
GPU = ("masks", "da3", "sam3d", "vomp", "parts", "agent", "turntable")
# The stages whose failure leaves the job usable, each with the words that start its warning: the build goes on.
OPTIONAL = {"turntable": "360 video"}
REVIEW_AFTER = "select"
PARTS_AFTER = "propose"  # an unconfirmed "vlm_edit" part list pauses the job here (pause_after)
STAGES = [{"name": n, "gpu": n in GPU} for n in NAMES]
CODE = Path(__file__).resolve().parents[2]  # the repo root, which Config.code defaults to

# Copied from the cluster run scripts of Stage A and of VoMP, with two differences. OMP_NUM_THREADS is 16 unless the
# server's environment sets it. No stage sets TORCH_CUDA_ARCH_LIST: nvdiffrast, which builds its plugin at run time,
# clears it and builds for the visible GPUs.
STAGE_A_ENV = ('HF_HOME=$G/.cache/huggingface TORCH_HOME=$G/.cache/torch TORCH_EXTENSIONS_DIR=$G/.cache/torch_extensions '
               'OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} CONDA_PREFIX=$G/envs/sam3d '
               'CPATH=$G/envs/sam3d/targets/x86_64-linux/include '
               'LIBRARY_PATH=$G/envs/sam3d/targets/x86_64-linux/lib:$G/envs/sam3d/lib PATH=$G/envs/sam3d/bin:$PATH')
SAM3_ENV = "HF_HOME=$G/.cache/huggingface"
MUJOCO_ENV = "HARPOR_MUJOCO=$G/envs/mujoco/bin/python"  # the interpreter of the host's MuJoCo check of a joint
VOMP_ACTIVATE = 'eval "$($G/tools/micromamba shell hook -s bash)"; micromamba activate $G/envs/vomp11'
VOMP_ENV = ('CUDA_HOME=$CONDA_PREFIX HF_HOME=$G/.cache/huggingface TORCH_HOME=$G/.cache/torch '
            'TORCH_EXTENSIONS_DIR=$G/.cache/torch_extensions_vomp11 OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} '
            'CPATH=$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib')
MARKERS = {"topics": "frames/topics.json", "frames": "frames/meta.json", "prep": "pool/prep.json",
           "sam3d": "run/pose.json", "place": "run/placement.json", "propose": "run/proposal.json",
           "parts": "run/parts.json", "agent": "agent/result.json",
           "align": "physics/aligned.json", "vomp": "run/vomp/summary.json", "turntable": "turntable/turntable.json",
           "package": "results.zip"}
MIN_IOU = 0.5
# job.json "agent": GPT-6.2-Astra (Codex CLI), Claude Opus 5.5 or Claude Fable 5.2 (claude_agent), or no agent stage.
# The same model gives the friction in the estimate stage.
AGENTS = ("astra", "opus", "fable", "none")
KEYED = ("agent", "estimate")  # the stages that take the API key of the job's agent (needs_key)
NO_KEY_SKIP = "turned off: the friction needs the job's model and API key"
STAGE = {"status": "pending", "started": None, "ended": None, "returncode": None, "note": None}  # a stage not yet run
ADDED = ("propose", "parts")  # the stages that came back after jobs without them were made (job)
NO_KEY_SKIPPED = ("estimate", "mjcf", "usd", "urdf")  # the stages that a job without an agent skips (NO_KEY_SKIP)
PROVIDER = {"astra": "OpenAI", "opus": "Anthropic", "fable": "Anthropic"}  # whose API key each agent takes
KEY_VAR = {"astra": "OPENAI_API_KEY", "opus": "ANTHROPIC_API_KEY", "fable": "ANTHROPIC_API_KEY"}  # the key file's line
# job.json "parts" "mode": the job's VLM lists the parts, the VLM proposes and the user edits, or the user types them
PARTS_MODES = ("vlm", "vlm_edit", "user")
EFFORTS = ("low", "medium", "high", "xhigh", "max")  # = harpor.agent.tools.EFFORTS, Claude's effort levels


@dataclass
class Config:
    G: Path            # HARPOR_ROOT, by default ~/harpor: envs/, sif/, the model clones
    runs: Path         # the job folders
    demos: Path | None = None  # the demos folder (WEBAPP_DEMOS), shown at /demos.html (demos.py)
    code: Path = CODE  # the repo that the real stages run from
    sandbox: str | None = None  # HARPOR_SANDBOX: "docker:IMAGE" for docker containers, else G/sif/harpor-agent.sif


def config_from_env():
    G = Path(os.environ.get("HARPOR_ROOT") or Path("~/harpor").expanduser())
    demos = os.environ.get("WEBAPP_DEMOS")
    return Config(G=G, runs=Path(os.environ.get("WEBAPP_RUNS") or G / "webapp_runs"),
                  demos=Path(demos).expanduser() if demos else None, sandbox=os.environ.get("HARPOR_SANDBOX") or None)


def job(job_dir):
    """job.json of the job folder. A job made while the parts stages were out of the code (from commit f6e72c4 to
    2026-11-25) has no record of them (ADDED), and they read as pending. Any other missing record stays an error."""
    j = json.loads((Path(job_dir) / "job.json").read_text())
    if isinstance(j.get("stages"), dict):
        for name in ADDED:
            j["stages"].setdefault(name, dict(STAGE))
    return j


def _json(path):
    return read_json(path) or {}


def agent(job):
    """job.json's "agent": astra, opus, fable or none. ValueError for anything else."""
    a = job.get("agent")
    if isinstance(a, str) and a in AGENTS:
        return a
    raise ValueError(f"agent is one of {', '.join(AGENTS)}")


GEOMETRY_MODES = ("off", "inspect", "sculpt")  # = harpor.agent.lidar_geometry.MODES (envs/web has no trimesh)
GEOMETRY_DEFAULT = "inspect"  # job.json lidar_geometry of a record without it (= lidar_geometry.DEFAULT_MODE)


def articulated(job):
    """True when the job builds an articulated object (job.json "articulated"). A run folder without job.json
    gives {} here (physics_auto) and is not articulated."""
    return job.get("articulated") is True


def parts_mode(job):
    """Who lists the parts (job.json "parts" "mode", PARTS_MODES; default "vlm"). A job without an agent
    has no VLM, so its mode is "user". ValueError for an unknown mode."""
    mode = (job.get("parts") or {}).get("mode") or "vlm"
    if mode not in PARTS_MODES:
        raise ValueError(f"the parts mode is one of {', '.join(PARTS_MODES)}")
    return "user" if agent(job) == "none" else mode


def split(job):
    """False when the job skips the split of the mesh into parts (job.json "parts" "split" false): the parts
    stage then makes one part object of the whole mesh, and the agent cuts every part of the list itself."""
    return (job.get("parts") or {}).get("split", True) is not False


def effort(job):
    """job.json's "effort": None, each model's own (agent_step.EFFORT for a Claude session, xhigh for Codex, and
    harpor.agent.vlm.EFFORT for one request), or one of EFFORTS. The agent session, the part list, the friction
    estimate and the judge take it; a Codex session runs at xhigh whatever it says (codex/config.toml). ValueError
    for anything else."""
    e = job.get("effort")
    if e is None or (isinstance(e, str) and e in EFFORTS):
        return e
    raise ValueError(f"effort is one of {', '.join(EFFORTS)}")


def lidar_geometry(job):
    """job.json's "lidar_geometry": off, inspect or sculpt, GEOMETRY_DEFAULT for an older record without it.
    ValueError for anything else."""
    m = job.get("lidar_geometry", GEOMETRY_DEFAULT)
    if m is None:
        return GEOMETRY_DEFAULT
    if isinstance(m, str) and m in GEOMETRY_MODES:
        return m
    raise ValueError(f"lidar_geometry is one of {', '.join(GEOMETRY_MODES)}")


def turntable(job):
    """True when the job asks for the 360 video (job.json "turntable")."""
    return job["turntable"] is True


UNDISTORT_VERSION = 1  # of frames/undistort.json (video extract)


def undistort(job):
    """True when the extract stage undistorts the pool frames with the calibration's K, D and distortion model
    (job.json "undistort"; false for an older record without it)."""
    return job.get("undistort") is True


def needs_key(stage, job):
    """True when the stage takes the API key of the job's agent: the agent and estimate stages (KEYED), and the
    propose stage of an articulated job whose VLM lists the parts; never when the job has no agent."""
    if agent(job) == "none":
        return False
    return stage in KEYED or (stage == "propose" and articulated(job) and parts_mode(job) != "user")


def command(stage, job, cfg, key_file=None):
    """(argv, cwd, env additions) for stage of job (the job.json dict). key_file: the env file with the
    API key of the job's agent, for the stages that need it (needs_key); only its path goes on the
    command line."""
    if stage not in NAMES:
        raise ValueError(f"unknown stage {stage!r}")
    key = needs_key(stage, job)
    if key and key_file is None:
        raise ValueError(f"the {stage} stage needs the key file")
    q = shlex.quote
    env = {"PYTHONUNBUFFERED": "1"}  # so PROGRESS lines reach the log as they are printed
    lines = ["set -eo pipefail", f"G={q(str(cfg.G))}", f"J={q(str(Path(cfg.runs) / job['id']))}",
             f"C={q(str(cfg.code))}"]
    run = "cd $C && "
    # The agent's sandbox, which also runs Blender: an Apptainer SIF, or docker:IMAGE (controller.container).
    sif = f" --sif {q(cfg.sandbox)}" if cfg.sandbox else " --sif $G/sif/harpor-agent.sif"
    if stage in ("topics", "frames", "extract", "lidar", "select", "package"):
        module = {"topics": "harpor.webapp.video topics", "frames": "harpor.webapp.video analyze",
                  "extract": "harpor.webapp.video extract", "lidar": "harpor.webapp.lidar scale",
                  "select": "harpor.webapp.views select", "package": "harpor.webapp.jobs package"}[stage]
        lines.append(run + f'$G/envs/web/bin/python -m {module} --job "$J"')
    elif stage == "masks":
        # The rm removes the masks stage's marker (sam3.json), so that a run that fails does not look done.
        # --prompt=NOUN in one word, so that a noun such as "-cup" is not read as an option.
        picks = "".join(f" --pick {q(f'{n}={k}')}" for n, k in sorted(job["overrides"].get("instance", {}).items()))
        lines += [f"export {SAM3_ENV}", f'rm -f "$J/scene/sam3_{job["slug"]}/sam3.json"',
                  run + '$G/envs/sam3seg/bin/python -m harpor.stage_a.sam3_masks --scene "$J/scene" '
                        f"--prompt={q(job['prompt'])}{picks}"]
    elif stage == "vomp":
        # VoMP runs on the first generated mesh, before placement and agent edits.
        lines += ['rm -rf "$J/run/vomp"', VOMP_ACTIVATE, f"export {VOMP_ENV}",
                  'cd $G/VoMP && python $C/harpor/physics/vomp_run.py '
                  '--glb "$J/run/canonical.glb" --out "$J/run/vomp" --opaque-input']
    elif stage in ("mjcf", "usd", "urdf"):
        from harpor.webapp.physics_auto import sim_name

        common = f'$G/envs/mujoco/bin/python -m harpor.physics.{stage} --glb "$J/physics/aligned.glb" ' \
                 f'--summary "$J/physics/summary.json" --name {q(sim_name(job["prompt"]))}'
        if stage == "mjcf":
            lines += ['rm -rf "$J/physics/mjcf"', run + common + ' --out "$J/physics/mjcf"']
        else:
            lines.append(run + common + f' --mjcf "$J/physics/mjcf" --out "$J/physics/{stage}"')
    elif stage == "turntable":
        # Blender renders the frames in the agent's SIF (envs/sam3d), and PyAV encodes them in envs/web.
        step = run + '$G/envs/{}/bin/python -m harpor.webapp.turntable {} --job "$J"'
        lines += ['rm -rf "$J/turntable"', f"export {STAGE_A_ENV}",
                  step.format("sam3d", "render") + sif, step.format("web", "encode")]
    elif stage == "parts":
        # One script in two envs: SAM 3 part masks in envs/sam3seg, then the vote, the split (Blender in the
        # agent's SIF) and parts.json, the done marker, in envs/sam3d. The old marker is removed first.
        # A job that skips the split (split) runs no part masks and no vote: whole makes the mesh one part.
        stage_cmd = run + '$G/envs/sam3d/bin/python -m harpor.parts.stage {} --job "$J"'
        lines.append('rm -f "$J/run/parts.json" "$J/run/parts.glb"')
        if split(job):
            lines += [f"export {SAM3_ENV}",
                      run + '$G/envs/sam3seg/bin/python -m harpor.stage_a.part_masks --run "$J/run" '
                            '--proposal "$J/run/proposal.json" --out "$J/run/parts/sam3"']
        lines += [f"export {STAGE_A_ENV}", stage_cmd.format("vote" if split(job) else "whole"),
                  stage_cmd.format("split") + sif, stage_cmd.format("finish")]
    else:
        lines.append(f"export {STAGE_A_ENV}")
        py = "$G/envs/da3/bin/python" if stage == "da3" else "$G/envs/sam3d/bin/python"
        keyed = f" --key-file {q(str(key_file))} --agent {agent(job)}" if key else ""
        keyed += f" --effort {effort(job)}" if key and effort(job) else ""
        args = {"prep": f'-m harpor.stage_a.mvsam3d prep --scene "$J/scene" --mask-prompt sam3_{job["slug"]} --out "$J/pool"',
                "da3": '-m harpor.stage_a.mvsam3d da3 --da3-root $G/Depth-Anything-3 --out "$J/pool"',
                "sam3d": '-m harpor.stage_a.mvsam3d sam3d --mv-root $G/MV-SAM3D --sam3d-root $G/sam-3d-objects --out "$J/run"',
                "place": '-m harpor.stage_a.mvsam3d place --out "$J/run"',
                "propose": '-m harpor.parts.stage propose --job "$J"' + keyed,
                "agent": '-m harpor.webapp.agent_step --job "$J"' + sif + keyed
                         + f" --lidar-geometry {lidar_geometry(job)}",
                "align": '-m harpor.webapp.physics_auto align --job "$J"',
                "estimate": '-m harpor.webapp.estimate_step --job "$J"' + keyed}[stage]
        if stage == "prep":  # a view that lost its mask must not stay in the pool from an earlier prep
            lines.append('rm -rf "$J/pool/input" "$J/pool/masks" "$J/pool/prep.json"')
        if stage == "agent" and articulated(job):  # the host's check of a joint runs MuJoCo (harpor.agent.validate)
            lines.append(f"export {MUJOCO_ENV}")
        lines.append(run + f"{py} {args}")
    return ["bash", "-c", "\n".join(lines)], str(cfg.code), env


def done(stage, job_dir):
    """True when the stage's outputs are all there (see the module docstring)."""
    J = Path(job_dir)
    if stage == "align":  # the summary of VoMP's materials on the final mesh too
        return (J / MARKERS[stage]).is_file() and (J / "physics/summary.json").is_file()
    if stage == "estimate":  # align's summary has no "estimate" until this stage adds it
        rec = read_json(J / "physics" / "summary.json")  # None when it does not parse: not done
        return isinstance(rec, dict) and "estimate" in rec and (J / "physics" / "estimate_views.jpg").is_file()
    if stage in MARKERS:
        return (J / MARKERS[stage]).is_file()
    if stage == "extract":  # undistorted frames are stale after an upload or delete of the calibration
        names = (_json(J / "frames" / "pool.json").get("names") or {}).values()
        if not (bool(names) and all((J / "scene" / "images" / f"{n}.png").is_file() for n in names)):
            return False
        meta = _json(J / "job.json")
        if not undistort(meta):
            return True
        rec = _json(J / "frames" / "undistort.json")
        return rec.get("version") == UNDISTORT_VERSION and \
            rec.get("calibration_sha256") == (meta.get("calibration") or {}).get("sha256")
    if stage == "masks":
        return (J / "scene" / f"sam3_{job(J)['slug']}" / "sam3.json").is_file()
    if stage == "da3":  # kept across mask changes, so it must still cover every view prep made
        import numpy as np

        f = J / "pool" / "da3_output.npz"
        if not f.is_file():
            return False
        with np.load(f) as da:
            seen = {Path(str(p)).stem for p in da["image_files"]}
        return {p.stem for p in (J / "pool" / "input" / "images").glob("*.png")} <= seen
    if stage == "lidar":  # an upload or delete of the calibration since the record, or an older estimator, makes it stale
        from harpor.stage_a.lidar_scale import VERSIONS

        rec = read_json(J / "pool" / "lidar.json")  # None when it does not parse: not done
        if not isinstance(rec, dict) or rec.get("ok") is not True:
            return False
        meta = _json(J / "job.json")
        kind = meta["lidar"].get("kind") if isinstance(meta.get("lidar"), dict) else None  # each source has its version
        if not isinstance(kind, str) or kind not in VERSIONS or rec.get("version") != VERSIONS[kind]:
            return False
        cal = meta.get("calibration") or {}
        return (rec.get("extrinsic") or {}).get("calibration_sha256") == cal.get("sha256")
    if stage == "select":
        return _json(J / "selection.json").get("ok") is True and (J / "run" / "da3_output.npz").is_file()
    if stage == "mjcf":
        return "compiled" in _json(J / "physics" / "mjcf" / "mjcf.json")
    if stage in ("usd", "urdf"):
        return "checked" in _json(J / "physics" / stage / f"{stage}.json")
    raise ValueError(f"unknown stage {stage!r}")


def source(job):
    """job.json's "source": {"kind": "video", "rosbag" or "stray", "topic"}."""
    return job["source"]


def lidar(job):
    """job.json's "lidar": None (no LiDAR), {"kind": "rosbag", "topic": T}, a LiDAR topic of the job's bag, or
    {"kind": "stray"}, the depth of a Stray Scanner capture. ValueError for anything else."""
    v = job["lidar"]
    if v is None:
        return None
    if isinstance(v, dict) and v.get("kind") == "rosbag" and isinstance(v.get("topic"), str) and v["topic"]:
        return {"kind": "rosbag", "topic": v["topic"]}
    if isinstance(v, dict) and v.get("kind") == "stray":
        return {"kind": "stray"}
    raise ValueError('lidar is null, {"kind": "rosbag", "topic": T} or {"kind": "stray"}')


def guard(stage, job_dir):
    """The reason a stage that ran (or failed) leaves the job unusable, else None."""
    J = Path(job_dir)
    if stage == "lidar":
        rec = read_json(J / "pool" / "lidar.json")  # None when it does not parse
        if not isinstance(rec, dict) or not rec or rec.get("ok") is True:
            return None
        return f"LiDAR scale: {rec.get('reason') or 'no reason given'}"
    if stage == "topics":
        found = _json(J / "frames" / "topics.json")
        if not found or found.get("topics"):
            return None
        left = ", ".join(f"{s['topic']} ({s['why']})" for s in found.get("skipped", []))
        return "no camera image topics in the bag" + (f"; not usable: {left}" if left else "")
    if stage != "masks":
        return None
    j = job(J)
    rec = _json(J / "scene" / f"sam3_{j['slug']}" / "sam3.json")
    if not rec:
        return None
    k = sum(v.get("mask") is not None for v in rec["views"])
    return f"SAM 3 found {j['prompt']} in only {k} frames; try another noun" if k < 2 else None


def skip(stage, job_dir):
    """The reason to skip a stage, else None: topics for a video and a Stray Scanner capture, lidar without
    LiDAR, propose and parts for a rigid object, the agent when the job has none or on a poor Stage A placement
    (unless job.json has ignore_low_iou true, which lets the agent repair a poor mesh),
    estimate, mjcf, usd and urdf when the job has no agent (NO_KEY_SKIP: the friction comes from the job's model),
    and turntable unless the job asks for the 360 video."""
    job = _json(Path(job_dir) / "job.json")
    if stage == "topics":
        return {"rosbag": None, "stray": "Stray Scanner capture"}.get(source(job)["kind"], "video input")
    if stage == "lidar":
        return None if lidar(job) else "turned off: no LiDAR"
    if stage in ("propose", "parts"):
        return None if articulated(job) else "turned off: rigid object"
    if stage == "turntable":
        return None if turntable(job) else "turned off"
    if stage in NO_KEY_SKIPPED:
        return NO_KEY_SKIP if agent(job) == "none" else None
    if stage != "agent":
        return None
    if agent(job) == "none":
        return ("turned off: without the agent the parts get no joints, and the job makes no physics files"
                if articulated(job) else "turned off: physics uses the Stage A mesh")
    iou = _json(Path(job_dir) / "run" / "placement.json").get("check", {}).get("mean_mask_iou")
    if iou is not None and iou < MIN_IOU and not job.get("ignore_low_iou"):
        return f"Stage A mean mask IoU {iou:.2f} is below {MIN_IOU}; physics uses " + \
            ("run/parts.glb, whose parts get no joints" if articulated(job) else "run/posed.glb")
    return None


def pause_after(stage, job_dir):
    """True when the job stops for review after the stage: after propose, while run/proposal.json holds the
    VLM's list from mode "vlm_edit" (its "source" and "mode") and the user has not confirmed it yet. The
    proposal decides, not the job's agent now, so a change of agent cannot skip the check; auto_continue
    does not matter either."""
    J = Path(job_dir)
    if stage != PARTS_AFTER or not articulated(_json(J / "job.json")):
        return False
    p = _json(J / MARKERS[stage])
    return p.get("source") == "vlm" and p.get("mode") == "vlm_edit" and p.get("confirmed") is not True


def waits_for_parts(job_dir, job=None):
    """True while the job waits in review for the user to confirm or edit the VLM's part list
    (pause_after propose). job: job.json's dict, if the caller has read it."""
    job = job if job is not None else _json(Path(job_dir) / "job.json")
    return job.get("status") == "review" and job["stages"][PARTS_AFTER]["status"] == "done" \
        and pause_after(PARTS_AFTER, job_dir)


def agent_glb(job_dir):
    """The agent's deliverable when it gave one, else None.

    A fallback verdict, a missing file, a symlink or a file that holds the API key (result
    key_found_in) all mean None.
    """
    J = Path(job_dir)
    r = _json(J / "agent" / "result.json")
    glb = r.get("glb")
    if r.get("source") and r.get("verdict") not in (None, "fallback_original") and glb \
            and glb not in (r.get("key_found_in") or []):
        p = J / "agent" / "s" / glb
        if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to((J / "agent" / "s").resolve()):
            return p
    return None


def next_glb(job_dir):
    """The GLB for physics: the agent's deliverable (agent_glb), else run/parts.glb for an articulated
    job whose parts stage made it (its parts have no joints), else run/posed.glb."""
    J = Path(job_dir)
    glb = agent_glb(J)
    if glb is not None:
        return glb
    if articulated(_json(J / "job.json")) and (J / "run" / "parts.glb").is_file():
        return J / "run" / "parts.glb"
    return J / "run" / "posed.glb"
