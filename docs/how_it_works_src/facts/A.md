# Facts of agent A: installation, deployment, frames and shared helpers

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `$G/tools/micromamba` | `setup/common.sh` (latest linux-64 build, not pinned) | every setup script, the `vomp` stage command | the micromamba binary |
| `$G/micromamba/` | micromamba (`MAMBA_ROOT_PREFIX`) | micromamba | package cache; the docker build removes `pkgs/` |
| `$G/envs/web/`, `sam3d/`, `da3/`, `sam3seg/`, `vomp11/`, `mujoco/` | the setup scripts | `steps.command`, `start_slurm.sh`, `entrypoint.sh` | the six environments (five micromamba, `da3` a venv) |
| `$G/sam-3d-objects/` | `setup/sam3d.sh` (clone at f91db41) | `sam3d` stage (`--sam3d-root`) | SAM 3D Objects code and `environments/default.yml` |
| `$G/sam-3d-objects/checkpoints/hf/pipeline.yaml` | `setup/weights.sh` | `setup/weights.sh` skip test, SAM 3D | marker of the SAM 3D Objects weights (13.2 GB) |
| `$G/MV-SAM3D/` | `setup/mvsam3d.sh` (clone at abb04b5) | `sam3d` stage (`--mv-root`) | MV-SAM3D code, not installed |
| `$G/Depth-Anything-3/` | `setup/mvsam3d.sh` (clone at 3d835ec) | `envs/da3` (editable), `da3` stage (`--da3-root`) | DA3 code |
| `$G/VoMP/` | `setup/vomp11.sh` (clone at 641a22d) | `envs/vomp11` (editable), `vomp` stage (cwd) | VoMP code |
| `$G/VoMP/weights/vomp_1_1/inference.json` | `setup/weights.sh` | `setup/weights.sh` final listing, `vomp` stage | marker of the VoMP v1.1 weights |
| `$G/.cache/huggingface/token` | `setup/weights.sh` (umask 077) | huggingface_hub in the stages | Hugging Face Read token, no newline, mode 0600 |
| `$G/.cache/huggingface/` (hub cache) | `setup/weights.sh`, first SAM 3D run | `masks`, `parts`, `da3`, SAM 3D | SAM 3 and DA3 weights, MoGe and DINOv2 |
| `$G/.cache/torch/`, `torch_extensions/`, `torch_extensions_vomp11/` | the stages | the stages | `TORCH_HOME` and the run-time extension builds (nvdiffrast plugin, VoMP) |
| `$G/sif/harpor-agent.sif` | `setup/agent.sh` | `steps.command` (`--sif`), `controller.container` | agent image: Node.js 24.21.0, Codex CLI 0.171.0, Blender 5.2.2, python3 |
| `$G/webapp_runs/server.log` | `start_slurm.sh` (redirect of the server, umask 077) | `start_slurm.sh` (last 20 lines on failure), the user | server output, holds the login token |
| `$HARPOR_DATA/cache/` | weights and stages through `/opt/harpor/.cache` | the stages | caches and `huggingface/token` (docker) |
| `$HARPOR_DATA/weights/sam-3d-objects/`, `weights/vomp/` | `setup/weights.sh` through the image links | `sam3d`, `vomp` | weights (docker) |
| `$HARPOR_DATA/runs/` | the web app (`WEBAPP_RUNS=/data/runs`) | the web app | job folders (docker) |
| `$HARPOR_DATA/tmp/` | `TMPDIR=/data/tmp` | tool server, sibling containers | socket folders (docker) |
| `$HARPOR_DATA/home/.config/harpor/` | server, the user | `run.local_key` | `webapp.json`, `openai.env`, `anthropic.env` (docker, `HOME=/data/home`) |
| `J/run/canonical.glb` | `mvsam3d.sam3d` | `vomp`, `place` | MV-SAM3D mesh, canonical z up turned to glTF y up by SAM 3D's `to_glb` |
| `J/run/pose.json` | `mvsam3d.sam3d` | `place` | `rotation_wxyz`, `translation`, `scale`, `frame` ("canonical -> view 0 camera, PyTorch3D axes, row vectors (note 1), UNITS"), `views`, `view0`, `seed` |
| `J/run/cameras.json` | `mvsam3d.cameras` (in `place`) | parts, agent, LiDAR code | per view `name`, `K` (3x3 at image size), `w2c` (4x4, relative to view 0), `width`, `height`, `image`, `mask` |
| `J/run/posed.glb` | `mvsam3d.place` | agent, align, parts | vertices `frames.w_to_gltf(x_W)`, pose baked, no node transform |
| `J/run/placement.json` (frame keys) | `mvsam3d.place` | agent step, UI | `frame_W`, `glb_axes`, `units`, `metric_scale`, `pose`, `pose_mvsam3d`, `posed_extent_W`, `posed_center_W` |
| `J/run/overlay_<view>.png` | `mvsam3d.place` | the user | posed mesh over each view, for the first-run inspection of note 1 |
| `J/physics/aligned.glb`, `J/physics/aligned.json` | `physics.align` | mjcf, usd, urdf, material transfer | frame S copy, node `gravity_align` with `gltf_matrix(T_s_from_w)`, and `T_s_from_w` in the JSON |
| `S/work/input/manifest.json` (frame keys) | `controller.prepare_session` | the agent | `frame`, `glb_axes`, `w_from_gltf` (= `W_FROM_GLTF`), `cameras`, `units` ("meters" or "relative: one unknown scale shared by all views"), `views` |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_ROOT` | `~/harpor` (`/opt/harpor` in the image) | `setup/common.sh`, `steps.config_from_env`, `start_slurm.sh`, `entrypoint.sh` | the root `G` with envs, clones, SIF, caches, `webapp_runs` |
| `HARPOR_SKIP_AGENT` | unset | `setup/install.sh` | `1` skips `setup/agent.sh` (the docker build sets it) |
| `HARPOR_SKIP_WEIGHTS` | unset | `setup/install.sh` | `1` skips `setup/weights.sh` (the docker build sets it) |
| `TORCH_CUDA_ARCH_LIST` | from `nvidia-smi` in `cuda_arch`; Dockerfile ARG `8.0;8.6;8.9;9.0` | `setup/common.sh` (`cuda_arch`), CUDA builds of `sam3d.sh`, `vomp11.sh` | GPU capabilities to build for; a value above 9.0 stops the build; no stage sets it at run time |
| `MAX_JOBS` | `nproc` (Dockerfile ARG 16) | `setup/sam3d.sh`, `setup/vomp11.sh` | parallel compile jobs |
| `MAMBA_ROOT_PREFIX` | set to `$G/micromamba` | micromamba | package cache |
| `PIP_CACHE_DIR` | set to `$G/.cache/pip` | pip | pip cache |
| `HF_HOME` | set to `$G/.cache/huggingface` | huggingface_hub, `setup/weights.sh`, the stage commands | Hugging Face cache and token file |
| `PIP_CONFIG_FILE` | set to `/dev/null` | pip | skips the user's `pip.conf` (ICE's NVIDIA PyIndex adds an index that does not resolve) |
| `CUDA_HOME`, `FORCE_CUDA` | `$CONDA_PREFIX`, `1` | builds in `sam3d.sh`, `vomp11.sh` | CUDA extension builds |
| `PIP_EXTRA_INDEX_URL` | `https://download.pytorch.org/whl/cu121` | pip in `sam3d.sh` | torch cu121 wheels |
| `PIP_FIND_LINKS` | kaolin page for torch 2.5.1 cu121 | pip, `inference` extra of SAM 3D | kaolin wheels |
| `HF_TOKEN` | unset | `setup/weights.sh`, `harpor-docker` (passed by name with `-e HF_TOKEN`) | Hugging Face Read token with access to `facebook/sam3` and `facebook/sam-3d-objects` |
| `HF_TOKEN_PATH` | `$HF_HOME/token` | `setup/weights.sh` | a token file to use when `HF_TOKEN` is unset |
| `APPTAINER_TMPDIR` | `$TMPDIR`, else `/tmp` | `setup/agent.sh`, apptainer | build temp folder |
| `APPTAINER_CACHEDIR` | `$APPTAINER_TMPDIR/apptainer_cache` | `setup/agent.sh`, apptainer | build cache |
| `HARPOR_IMAGE` | `harpor:0.1` | `containers/harpor-docker`, Dockerfile ARG | the image tag; also the sibling image |
| `HARPOR_DATA` | `~/harpor-data` (harpor-docker), `/data` in the image | `harpor-docker`, `entrypoint.sh`, `controller._docker_source` | the data folder |
| `HARPOR_HOST_DATA` | set by `harpor-docker` to the physical host path | `entrypoint.sh check`, `controller._docker_source` | host path of the data folder; unset means HARPOR runs outside a container |
| `HARPOR_SANDBOX` | unset (then `$G/sif/harpor-agent.sif`); `docker:harpor:0.1` in the image; `docker:IMAGE` from harpor-docker | `steps.config_from_env`, `entrypoint.sh check` | the agent sandbox passed as `--sif` |
| `WEBAPP_RUNS` | `$G/webapp_runs` (`/data/runs` in the image) | `steps.config_from_env` | runs folder |
| `WEBAPP_DEMOS` | none | `steps.config_from_env` | demos folder for `/demos.html` |
| `HOME` | the user's (`/data/home` in the image) | `fileio.config_dir`, `open_slurm.sh` | home of `~/.config/harpor` |
| `TMPDIR` | system (`/data/tmp` in the image) | `setup/agent.sh`, tool server | temp files and socket folders |
| `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES` | `all` (image) | NVIDIA Container Toolkit | GPUs and driver capabilities |
| `PATH` | image: `/opt/codex/bin`, `/opt/node/bin`, `/opt/blender` first | the agent tools | Codex, Node.js, Blender |
| `HARPOR_SSH_HOST` | required | `open_slurm.sh` | `user@login-node` |
| `HARPOR_REMOTE_CODE` | required | `open_slurm.sh` | repository on the login node (quote a `~`) |
| `HARPOR_SSH_SOCKET` | `~/.ssh/cm-harpor` | `open_slurm.sh` | ControlMaster socket |
| `SLURM_JOB_ID`, `SLURMD_NODENAME` | set by Slurm | `server.main` | written to `webapp.json` as `slurm_job`, `slurm_node` (reuse rule) |
| `OMP_NUM_THREADS` | 16 unless set | stage commands (`steps.py`) | threads of the GPU stages |
| `TORCH_HOME`, `TORCH_EXTENSIONS_DIR`, `CONDA_PREFIX`, `CPATH`, `LIBRARY_PATH` | set by the stage commands | `envs/sam3d`, `envs/da3`, `envs/vomp11` stages | caches and CUDA headers for run-time builds |
| `HARPOR_MUJOCO` | `$G/envs/mujoco/bin/python` | agent stage of an articulated job | interpreter of the host's MuJoCo joint test |
| `PYTHONUNBUFFERED`, `PYTHONPATH` | `1`, the repo | `fake_steps.command` | stand-in stage processes in tests |
| `STUB_LOG`, `GPUS` | test values | `tests/test_setup_scripts.py` stubs | call log, fake GPU list (default `8.6`) |
| `DOCKER_LOG`, `RUN_SLEEP` | test values | `tests/test_docker_sandbox.py` fake docker | call log, sleep of a fake `docker run` |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `~/.config/harpor/` | 0700 required by `fileio.private_folder` (no group or other bits, owned by the user, not a link); created 0700 by `server.write_info` and `open_slurm.sh` when missing | the private files |
| `~/.config/harpor/webapp.json` | 0600 (`write_json(private=True, indent=1)`) | `node` (fqdn), `port`, `token`, `url_path` (`/?token=T`), `slurm_job`, `slurm_node`; deleted by the server on stop if its token still matches |
| `~/.config/harpor/openai.env` | 0600 (test: no group or other bits) | `OPENAI_API_KEY=...` for `--agent astra` of the terminal command, and for a hand-run Codex session |
| `~/.config/harpor/anthropic.env` | 0600 | `ANTHROPIC_API_KEY=...` for `opus` and `fable` |
| `~/.config/harpor/webapp_forward_<port>` | user umask | `LOCAL_PORT:NODE:PORT` of the last forward of `open_slurm.sh` |
| `$G/.cache/huggingface/token` | 0600 (umask 077) | the Hugging Face Read token |
| `$G/webapp_runs/server.log` | 0600 by umask 077 of `start_slurm.sh` | server output with the token |
| `/dev/shm/harpor-webapp-<uid>/<job_id>.env` | folder 0700, file 0600 | the key line during a keyed stage, deleted when the stage ends (`jobs.default_key_dir`; temp dir on macOS) |
| `$HARPOR_DATA/home/.config/harpor/` | as above | the same files in the docker route |
| `$HARPOR_DATA/cache/huggingface/token` | 0600 | the token in the docker route |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `W_FROM_GLTF` | [[1, 0, 0], [0, 0, -1], [0, 1, 0]] | `harpor/frames.py` | (x, y, z)_W = (x, -z, y)_glTF, Prompt 2 and Blender's stock glTF import; +90 deg about x |
| `GLTF_FROM_W` | transpose of `W_FROM_GLTF` | `harpor/frames.py` | (x, y, z)_W to (x, z, -y)_glTF |
| `GLB_TURN` | same numbers as `W_FROM_GLTF` | `harpor/stage_a/place.py` | SAM 3D `to_glb` turn z up to y up, V = v @ GLB_TURN; undo v = V @ GLB_TURN.T |
| `P3D_TO_CV` | (-1, -1, 1) | `harpor/stage_a/place.py` | PyTorch3D camera (x left, y up) to OpenCV (x right, y down); its own inverse |
| pixel convention | centers at integers, pixel (0, 0) covers [-0.5, 0.5]^2 | `harpor/frames.py` | resize u' = (u + 0.5) s - 0.5 |
| crop box convention | edge units, pixel i covers [i, i + 1) | `frames.crop_intrinsics` | box (0, 0, W, H) is the whole image |
| maximum compute capability | 9.0 | `setup/common.sh` | `cuda_arch` stops above it (Blackwell 10.0, 12.0) |
| `TORCH_CUDA_ARCH_LIST` default | `8.0;8.6;8.9;9.0` | `containers/Dockerfile` | Ampere, Ada, Hopper |
| `MAX_JOBS` default | 16 | `containers/Dockerfile` | parallel compile jobs of the image build |
| `HARPOR_IMAGE` default | `harpor:0.1` | `containers/Dockerfile`, `containers/harpor-docker` | image tag |
| SAM 3D Objects commit | `f91db411c50efee93d8db7aeb323885650f6f722` | `setup/sam3d.sh` | pinned clone |
| MV-SAM3D commit | `abb04b5e8af5bc33b0265bdf19937e76bbb6bcdd` | `setup/mvsam3d.sh` | pinned clone |
| Depth Anything 3 commit | `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4` | `setup/mvsam3d.sh` | pinned clone |
| VoMP commit | `641a22d958054b8f4644aaddd4b1cba2a0d45491` | `setup/vomp11.sh` | pinned clone (v1.1) |
| nvdiffrast | v0.3.3 | `setup/sam3d.sh` | texture baking |
| torch versions | 2.5.1 cu121 (sam3d, asserted), 2.4.0 cu121 (vomp11, asserted), 2.14.1 (da3), 2.14.1 cu130 (sam3seg) | setup scripts | pinned torch |
| envs/web pins | fastapi 0.143.2, uvicorn 0.54.0, av 19.0.1, rosbags 0.11.8, anthropic 1.15.0, httpx 0.28.1, trimesh 5.1.1, numpy 2.5.4, scipy 1.18.1, pillow 12.3.0 | `setup/web.sh` | Python 3.12 |
| envs/sam3seg pins | torch 2.14.1, torchvision 0.29.1 (cu130), transformers 5.20.0, scipy 1.18.1, pillow 12.3.0 | `setup/sam3seg.sh` | Python 3.12 |
| envs/vomp11 pins | cuda 12.1.1 and 12.1.105 packages, torch 2.4.0, torchvision 0.19.0, xformers 0.0.27.post2, flash-attn 2.5.9.post1, spconv-cu121 2.3.8, kaolin 0.18.0 | `setup/vomp11.sh` | Python 3.11 |
| envs/mujoco pins | mujoco 4.0.0, coacd 1.0.14, trimesh 5.1.1, usd-core 26.8, numpy 2.4.6, scipy 1.17.1, pillow 12.3.0 | `setup/mujoco.sh` | Python 3.11 |
| envs/sam3d additions | huggingface-hub[cli] < 1.0, anthropic 1.15.0, trimesh 5.1.1 | `setup/sam3d.sh` | on top of SAM 3D's default.yml |
| agent tool versions | Node.js 24.21.0, Codex CLI 0.171.0, Blender 5.2.2 | `containers/harpor-agent.def`, `containers/Dockerfile` | same in both images |
| docker CLI | 27.5.1 (static) | `containers/Dockerfile` | starts the sibling containers |
| base images | `ubuntu:22.04` (docker), `ubuntu:24.04` (SIF) | Dockerfile, harpor-agent.def | |
| MuJoCo settle test | half size 0.05 m, mass 0.5 kg, start z 0.2 m, 1500 steps, tolerance 2e-3 m, no warnings | `setup/mujoco.sh` | install verification |
| container port | 8765 | `containers/entrypoint.sh` | `serve` listens on 0.0.0.0:8765 |
| local port | 8765 | `harpor-docker serve`, `open_slurm.sh` | default; harpor-docker publishes on 127.0.0.1 only |
| server host and port | `127.0.0.1`, 0 (free port) | `harpor/webapp/server.py` | defaults of `python -m harpor.webapp` |
| `--shm-size` | 16g | `containers/harpor-docker` | shared memory of the container |
| start wait | 90 rounds of 2 s (180 s) | `start_slurm.sh` | wait for `webapp.json` |
| answer wait | 30 rounds of 1 s; curl limit 5 s | `start_slurm.sh` | alive test |
| alive answer | HTTP 401 on `/api/jobs` | `start_slurm.sh` | the token gate refuses a request without the cookie |
| log tail | 20 lines | `start_slurm.sh` | printed on a failed start |
| login token | `secrets.token_urlsafe(32)` (43 characters) | `harpor/webapp/server.py` | the URL `?token=` and the cookie value |
| `COOKIE` | `harpor_webapp` | `harpor/webapp/server.py` | HttpOnly, SameSite=Strict login cookie |
| `TokenGate.OPEN` | `/help.html`, `/static/style.css` | `harpor/webapp/server.py` | paths without the cookie |
| key format | `[A-Za-z0-9_-]{1,512}` (`jobs.KEY`) | `harpor/webapp/run.py`, `jobs.py` | one word, from the key file line |
| guard name | `harpor-` + 12 hex digits; `docker rm -f` timeout 120 s | `harpor/agent/docker_guard.py` | sibling container cleanup |
| `DOCKER_RUN` | `docker run --rm --init --entrypoint= --gpus all --label harpor.sandbox=1` | `harpor/agent/controller.py` | base of every sibling container |
| `parts.render.MAX_SIDE` | 768 px | `harpor/parts/render.py` | long side of the face-id maps (uses `crop_intrinsics`) |
| face-id near limit | z > 1e-6 | `parts.render.face_ids` | faces behind the camera are skipped after `frames.project` |
| Blender sensor | 36 mm, horizontal fit, lens = fx * 36 / width | `harpor/agent/blender/render_common.py` | OpenCV camera to Blender; world = inv(w2c) @ diag(1, -1, -1, 1) |
| `BOX_LO`, `BOX_HI` | (-0.15, -0.2, -0.1), (0.15, 0.0, 0.1) m | `tests/fake_steps.py` | synthetic box, world y down, floor y = 0 |
| `TARGET`, `RADIUS`, `HEIGHT`, `SWEEP`, `FAR` | (0, -0.1, 0) m, 1.0 m, 0.5 m, 1.5 pi rad, 4.0 m | `tests/fake_steps.py` | circling camera and depth limit |
| `FOCAL`, `DELAY` | 0.9 x image width, 0.05 s | `tests/fake_steps.py` | fake intrinsics, PROGRESS pace |
| `FAKE_DA3_SCALE` | 0.8 | `tests/fake_steps.py` | lidar stage must find 1.25 |
| `CUT_Y` | -0.15 m (75% of the box height) | `tests/fake_steps.py` | fake parts cut |
| fake stage sizes | masks at most 480 px wide, prep 1024 px, DA3 504 px, overlays 512 px, VoMP grid 12^3 | `tests/fake_steps.py` | |
| fake VoMP material | 600 kg/m^3, 2.0e9 Pa, 0.3 | `tests/fake_steps.py` | softwood |
| `ESTIMATE` | cardboard, friction 0.4 (0.3 to 0.5) | `tests/fake_steps.py` | fake model answer |
| fake hinge | revolute, limits 0 to 1.5 rad, about world -x at the back top edge | `tests/fake_steps.py` | fake agent joint |
| fake MJCF | friction "f 0.005 0.0001", start 5 mm above the floor | `tests/fake_steps.py` | rigid box body |
| LiDAR fixture box | 0.36 x 0.18 x 0.24 m, yaw 20 deg | `tests/lidar_fixture.py` | known geometry |
| LiDAR fixture cameras | 8 views, ring radius 1.0 m, elevation 30 deg, 320 x 240 px, focal 300 px, a ray every 2 px | `tests/lidar_fixture.py` | |
| LiDAR fixture damage | offset view 5 by 0.08 m, panel grid 0.02 m, bow 0.020 m, dent 0.025 m (sigma 0.12), shift 0.012 m, see-through 0.30 m | `tests/lidar_fixture.py` | |
| xdist groups | `agent_controller`, `webapp_demos`, `lidar_geometry` | tests | files kept on one worker |
| pytest options | `-n auto --dist loadgroup`, testpaths `tests`, pythonpath `.` | `pyproject.toml` | |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `HF_TOKEN=hf_... bash setup/install.sh` | the GPU machine, or the docker build with both skips | builds web, sam3d, mvsam3d (da3), sam3seg, vomp11, mujoco, then agent and weights; prints `INSTALL_OK` |
| `bash setup/web.sh` | any Linux x86_64 machine | builds `envs/web` (about a minute) |
| `bash setup/sam3d.sh` | GPU machine, or any machine with `TORCH_CUDA_ARCH_LIST` set | builds `envs/sam3d` (about an hour) |
| `bash setup/mvsam3d.sh` | after `setup/sam3d.sh` | clones MV-SAM3D and DA3, builds `envs/da3` (about 10 min) |
| `bash setup/sam3seg.sh` | any Linux x86_64 machine | builds `envs/sam3seg` (a few minutes) |
| `bash setup/vomp11.sh` | GPU machine, or with `TORCH_CUDA_ARCH_LIST` | builds `envs/vomp11` |
| `nohup setsid srun --jobid=<job> --overlap --ntasks=1 bash setup/vomp11.sh > output.log 2>&1 &` | login node, in the repo | runs the VoMP build as a step of a Slurm job |
| `bash setup/mujoco.sh` | any Linux x86_64 machine | builds `envs/mujoco` and runs the settle test |
| `bash setup/agent.sh` | machine with Apptainer | builds `sif/harpor-agent.sif` with `--fakeroot` and prints the tool versions |
| `apptainer build --fakeroot sif/harpor-agent.sif containers/harpor-agent.def` | machine with Apptainer | the image build that `setup/agent.sh` runs |
| `HF_TOKEN=hf_... bash setup/weights.sh` | after the envs | downloads SAM 3D Objects, SAM 3, DA3 and VoMP weights (about 30 GB) |
| `docker build -f containers/Dockerfile -t harpor:0.1 .` | Linux x86_64, repo root, no GPU | builds the image (about 2 h, 60 GB) |
| `containers/harpor-docker check` | the docker host | GPU, docker versions and a sibling sandbox probe |
| `HF_TOKEN=hf_... containers/harpor-docker weights` | the docker host | weights into `$HARPOR_DATA` |
| `containers/harpor-docker serve [PORT [ARGS]]` | the docker host | web app on `127.0.0.1:PORT` (default 8765) |
| `containers/harpor-docker run INPUT ARGS` | the docker host | one terminal job; INPUT mounted read-only at `/input`; `--resume ID` has no input |
| `containers/harpor-docker bash` | the docker host | a shell in the container; any other command runs as given |
| `entrypoint.sh serve`, `run`, `weights`, `check` or a command | the container | server on 0.0.0.0:8765, terminal job, weights, sandbox test, or the command |
| `$HARPOR_ROOT/envs/web/bin/python -m harpor.webapp [--runs DIR] [--host 127.0.0.1] [--port 0] [--demos DIR]` | the repo folder, `envs/web` | the web app server |
| `ssh -M -S ~/.ssh/cm-harpor user@login-node` | laptop | opens the ControlMaster that `open_slurm.sh` needs |
| `bash harpor/webapp/open_slurm.sh JOBID [LOCAL_PORT]` | laptop | runs `start_slurm.sh`, forwards the port, opens the login URL |
| `bash harpor/webapp/start_slurm.sh JOBID [PORT]` | login node | starts or reuses the server in a Slurm job; prints `NODE=`, `PORT=`, `TOKEN=` |
| `rsync -a --exclude .git --filter=':- .gitignore' ./ <user>@<login node>:scratch/gator/HARPOR/` | laptop | copies the code to ICE (README note 3) |
| `.venv/bin/python -m pytest -q tests` | any machine, no GPU | runs the suite in parallel (`-n 0` runs serially) |
| `python tests/fake_steps.py STAGE --job J [--key-file F] [--agent A]` | tests | runs the stand-in of one stage |
| `python tests/fake_launch.py MODULE [ARGS]` | tests | runs a HARPOR module as a process with the stand-in stages |
| `python harpor/agent/docker_guard.py DOCKER run [options] IMAGE [command]` | HARPOR's container or host | runs one `docker run` whose container cannot outlive it |

## Terms

| Term | Meaning |
|---|---|
| frame W | the OpenCV camera frame of input view 0: x right, y down, z forward, origin at its optical center, in DA3 units treated as meters |
| glTF axes | the y-up axes of a GLB file; (x, y, z)_W = (x, -z, y)_glTF |
| Prompt 2 convention | the glTF-to-W rule of the GATOR paper's Prompt 2, also Blender's stock glTF import |
| frame S | the gravity-aligned frame of `harpor.physics.align`: z up, footprint centered, bottom at z = 0, long side on x |
| canonical frame | the z-up frame of the mesh that SAM 3D and MV-SAM3D generate |
| PyTorch3D camera axes | x left, y up, z forward; times (-1, -1, 1) gives OpenCV axes |
| `w2c` | OpenCV world-to-camera 4x4 matrix acting on column vectors, p_cam = R p_W + t |
| row vectors | point arrays of shape (..., 3); a rotation applies as P @ R.T |
| pixel center convention | pixel centers at integer coordinates; an image of width w spans -0.5 to w - 0.5 |
| edge coordinates | the crop box units of `crop_intrinsics`, in which pixel i covers [i, i + 1) |
| `G`, root folder | `HARPOR_ROOT`, by default `~/harpor`: envs, clones, weights, SIF, caches, job folders |
| data folder | `HARPOR_DATA` on the docker host, mounted at `/data`: caches, weights, runs, tmp, home |
| sibling container | a sandbox container that HARPOR's own docker container starts through the host's docker socket, from the same image |
| sandbox | the container of the agent and of Blender: an Apptainer SIF or `docker:IMAGE` |
| SIF | Singularity Image Format, the Apptainer image file `sif/harpor-agent.sif` |
| ControlMaster | an SSH master connection that later ssh commands reuse through a socket file |
| login token | 32 random bytes in URL-safe text; `/?token=T` turns it into the login cookie |
| reuse rule | `start_slurm.sh` reuses a server only when `webapp.json` names the job and one of its nodes and the server answers 401 |
| stand-in stage | the synthetic replacement of a stage in `tests/fake_steps.py` |
| xdist group | a pytest-xdist mark that keeps a test file on one worker under `--dist loadgroup` |
| compute capability | the NVIDIA GPU generation number; HARPOR supports 8.0 to 9.0 |
| gated model | a Hugging Face model that needs granted access and a token: `facebook/sam3`, `facebook/sam-3d-objects` |
| research-only | the status that the SAM License and the CC BY-NC 4.0 DA3 weights give HARPOR |

## README and code differences

- README note 8 "Security" (README.md:1444-1447) says the API key goes to the agent and estimate stages (`steps.KEYED`). The code also gives it to the `propose` stage of an articulated job whose model lists the parts (harpor/webapp/steps.py:210-215, harpor/webapp/jobs.py:59-63).
- README note 1 (README.md:239-240) names MV-SAM3D's `params.npz` as a source of the pose and says `pose.json` comes "from note 3". No HARPOR code reads `params.npz`. `mvsam3d.sam3d` writes `run/pose.json` from the pipeline's returned rotation, translation and scale (harpor/stage_a/mvsam3d.py:194-200), which is note 4's stage.
- README note 3 (README.md:324) runs `./patching/hydra`. setup/sam3d.sh:20 runs `python patching/hydra`.
- README note 6 (README.md:909-910) says `setup/common.sh` sets `TORCH_CUDA_ARCH_LIST` from the machine's GPUs. Only the function `cuda_arch` does so (setup/common.sh:20-33), and only setup/sam3d.sh:8 and setup/vomp11.sh:11 call it.
- README note 6 table (README.md:897-903) lists fewer packages than the scripts install: `envs/web` also gets httpx 0.28.1, trimesh 5.1.1, numpy 2.5.4, scipy 1.18.1 and pillow 12.3.0 (setup/web.sh:7-8). `envs/mujoco` also gets usd-core 26.8, numpy 2.4.6, scipy 1.17.1 and pillow 12.3.0 (setup/mujoco.sh:11). `envs/sam3d` also gets trimesh 5.1.1 and huggingface-hub[cli]<1.0 (setup/sam3d.sh:21,26).
- README note 5 sandbox (README.md:780) gives the sibling command as `docker run --rm --init --gpus all --user UID:GID`. The code also passes `--entrypoint=` and `--label harpor.sandbox=1` (harpor/agent/controller.py:108).
- containers/harpor-agent.def:4 says the docker image installs the same tools at the same versions, and README note 6 (README.md:917) says the same. The SIF installs `python3` from apt (containers/harpor-agent.def:12). The Dockerfile apt list has no `python3` (containers/Dockerfile:19-23), while the helper wrappers in harpor/agent/bin start `python3`.
- setup/weights.sh:2-3 (header comment) says each download is skipped when its files are there. Only SAM 3D's `pipeline.yaml` is tested (setup/weights.sh:32). The SAM 3, DA3 and VoMP steps call `snapshot_download` on every run (setup/weights.sh:44, 47, 51-53).
- harpor/webapp/start_slurm.sh:18 prints the usage name `start_ice.sh`, a leftover name of the script.
- README "Status" (README.md:184) says the 360 video has not run on ICE. results/ice_runs.md (note 6 section, lines 82-86) records a rigid "globe" job with the 360 video in which every stage passed, with Blender in the new Apptainer image.
- README "Tests" (README.md:122) lists the packages of the test venv. The list has no rtree, mujoco, usd-core, coacd, torch or transformers, so the files and tests that import them skip (for example tests/test_validate.py:29, tests/test_lidar_geometry.py:17, tests/test_wheel_check.py:16, tests/test_sim_check.py:16-17). The repo's local `.venv` has rtree, mujoco 4.0.0, coacd 1.0.14 and usd-core 26.8, plus newer fastapi 0.154.0, pillow 13.0.0 and rosbags 0.11.9.
- README note 8 (README.md:1080-1081) lists the GPU stages as masks, da3, sam3d, vomp, agent and turntable. `steps.GPU` also holds `parts` (harpor/webapp/steps.py:69).
- In docker, the server prints the forward line `ssh -L PORT:NODE:PORT <login node>` with the container's host name, because the entrypoint passes `--host 0.0.0.0` (harpor/webapp/server.py:1106-1107, containers/entrypoint.sh:30). The harpor-docker header gives `ssh -L PORT:localhost:PORT` (containers/harpor-docker:19).
- The harpor/fileio.py:50 comment names "the session file" among the private files of `~/.config/harpor`. No code reads a session file through `config_dir` or `read_private`. Only harpor/webapp/run.py (key files) and harpor/webapp/server.py (`webapp.json`) use `config_dir`.

## Open questions

- The Python version of `envs/sam3d` comes from `sam-3d-objects/environments/default.yml`, which is not in the repository. `envs/da3` is a venv made with that Python, so its version is unknown too.
- README note 6 says `envs/da3` has torch 2.14.1+cu130. setup/mvsam3d.sh:19 installs `torch==2.14.1` from the default index without naming a CUDA build.
- The download sizes of the SAM 3, DA3 and VoMP weights are not stated. Only SAM 3D Objects (13.2 GB, README note 3) and the total (about 30 GB) are given. MoGe and DINOv2 sizes are not given either.
- The repository does not show that the docker sibling containers can run the helper client. The Dockerfile installs no system `python3`, and its `PATH` has no `/opt/harpor-agent/bin`. `controller.HELPER_ENV` (harpor/agent/controller.py:97) passes `PREPEND_PATH=/opt/harpor-agent/bin`, a variable that Apptainer applies to `PATH` but docker passes as a plain variable. Not verified, because the docker build has not run (README Status).
- The licenses of VoMP, MuJoCo, CoACD, usd-core, transformers and torch are not in the README's dependency table.
- start_slurm.sh:17 says that `umask 077` keeps the job folders private. Whether srun carries that umask to the server step is not stated in the repository.
- `start_slurm.sh` reads `HARPOR_ROOT` from its own environment. `open_slurm.sh` runs it through `ssh HOST "bash ..."`, which reads no login profile, so a `HARPOR_ROOT` set only in the login profile can be missing there. The script comment (start_slurm.sh:14-15) asks for the login shell's profile.
- README note 3 says nvdiffrast failed with `cuda_runtime.h: No such file` on "lunarL40S" without `CPATH` and `LIBRARY_PATH`. The repository does not say whether lunarL40S is an ICE node or another machine.
- MoGe and DINOv2: the cache folders that SAM 3D uses for them on its first run are not named in the repository.

## Measured runs

Summary of results/ice_runs.md (not in git, because `results/` is in `.gitignore`). The chapters do not describe these runs.

| Run | Date | Settings | Result | Cost and time |
|---|---|---|---|---|
| Teddy frame test (note 1) | 2026-10-14 | ICE, SAM 3D's own camera, K fitted to `pointmap.npy` | posed silhouette IoU 0.86 with the mask; masked pointmap a median 1.7% of the mesh diagonal from the surface, 54% within 2% | not given |
| SAM 3D environment test (note 3) | not given | after `module purge`, ICE L40S | torch `2.5.1+cu121`, CUDA 12.1; Warp found the L40S (driver 13.4) | not given |
| MV-SAM3D example (note 4) | not given | ICE L40S, 8 views | scale 11% too large, cameras and depth right; scale fit raised mean IoU 0.753 to 0.888 | `sam3d` 294 s at 18.7 GiB; `place` 2 to 4 min |
| Round table (note 4) | not given | ICE | tabletop 17 cm from DA3's, fixed by `fit_pose`; DA3 could not register the views by the background alone | not given |
| Box job 20261030-115120-5529a9 (note 4) | 2026-11-01 | view sets over 5 and 8 seeds | face-on picks long-to-short 1.03 to 1.22, corner views 1.29 to 1.69 (true 1.5); full rebuilds within about 3%, mean IoU 0.91 to 0.93 against 0.81 | not given |
| Agent launcher test (note 5) | not given | scripted agent, teddy | `/storage` and `/scratch` missing inside, helper folder read-only; review IoU 0.87 against 0.865 of `place.py` | not given |
| GPT-6-Astra sessions (note 5) | not given | teddy, MV-SAM3D toy, round table, office chair, five tabletop objects | teddy extents changed under 1.5%; mean mask IoU moved at most about 0.02 | 215 to 633 s wall time |
| Sandbox and GPU render test (note 5) | 2026-10-14, then ICE job 6710815 | Apptainer, then `--no-mount bind-paths` | paths missing, L40S visible, HTTPS request got 401, `--bind` and `--network none` work | OptiX frame saved in 11 s |
| Claude Opus 5.5 against GPT-6-Astra (note 5) | not given | same Stage A meshes; table sessions at effort max | Opus faster, stops sooner, calls more results complete; unused time cut from 402 to 421 s to a median of 280 s | not given |
| Fresh install (note 6) | not given | ICE L40S node, 16 cores, empty root on local disk, `CUDA_VISIBLE_DEVICES=`, arch list `8.0;8.6;8.9;9.0` | every step passed; envs/sam3d 20 min, envs/vomp11 5, SIF 3, weights 1; trimesh came out 5.2.0, so sam3d.sh now pins 5.1.1 | 34 min |
| Globe job on the fresh install (note 6) | not given | image-like layout, 1.3 MB phone video, no agent, 360 video | every stage passed, Blender in the new SIF, nothing written into the root; first try stopped at `masks` (token), fixed by the token file | 10 min |
| VoMP batch of eight objects (note 7) | not given | table, chair, pan, knife, fork, glass, coffee cup, plate | VoMP v1.1 gives about 4 GPa and 1,000 kg/m^3 to almost every object; masses not reliable; models never simulated | not given |
| Phase 0 scale equivariance (note 9) | 2026-10-21, job 6432672 | office chair, 5 views, DA3 output times 1, 1.25 and 2 | MV-SAM3D exactly scale-equivariant (ratios 2.0000, 1.2498 and 1.2501; rotation 0.000 and 0.008 deg); placed extents 0.954 to 0.983 times s | about 170 s per MV-SAM3D run |
| `lidar_sculpt.py` in real Blender (LiDAR geometry) | 2026-11-22, job 7236231 | synthetic box cases, Blender 5.2.2 of the SIF | bowed panel 19.75 to 0.08 mm off plane; host score 11.03 to 0.016 mm on reserved view 3; dent 4.83 to 1.41 mm | not given |
| Live GPT-6.2-Astra sculpt | 2026-11-22, job 7236231 | `agent_step --agent astra --lidar-geometry sculpt`, bowed box | one round, delivered v01; L1 11.03 to 0.016 mm, coverage 1.0 | 280 s, 3 exports, 3 reviews, about 1.43 M input tokens (1.38 M cached), 9.8 k output, about $1.48 |
| Livox range noise | 2026-11-22 | 11/20 box, cage and pallet scans, two largest planes per frame | 1.4826 MAD 10.5 mm over 278,805 returns in 173 planes, 95% within 25 mm; became `PROFILES["livox"]` (10 mm, 25 mm) | not given |
| Real rerun, box | 2026-11-22, jobs 7236231 (Astra) and 7225755 (Fable xhigh) | sculpt from the agent stage | Astra 2 rounds, repair passed; Fable 1 round, texture from photos, geometry unchanged | Astra 21 min, about $6.67; Fable 11 min, $1.67 |
| Real rerun, cage | 2026-11-22, same jobs | sculpt | Astra 3 rounds all worse, original delivered; Fable round 2 reverted to a material change | Astra 25 min, about $9.70; Fable 12 min, $2.73 |
| Real rerun, pallet | 2026-11-22, same jobs | sculpt | L1 on reserved view 3 from 69.6 to 43.2 mm (Astra) and 41.9 mm (Fable) | Astra 26 min, about $9.68; Fable 17 min, $3.91 |
| Real reruns, mass and friction | 2026-11-22 | box, cage, pallet | box 1.03 and 1.12 kg, cage 111 kg, pallet 83.4 and 80.0 kg; friction 0.45, 0.4 and 0.3 for both agents | not given |
| Cage rerun with the see-through rule | 2026-11-22, 11:58 to 12:32 EST, job 7236231 | sculpt, Livox profile, both agents in parallel | Astra round 3 delivered (a tie on reserved returns); Fable round 2 reverted; mass 114.7 and 111.0 kg, friction 0.4 | Astra 24 min, about $8.38; Fable 12 min, $2.65 |
| Bent-face test | 2026-11-22, jobs 7236231 and 7241803 | 24 runs, 40 and 50 mm domes, Astra and Fable at xhigh, LiDAR off or sculpt | box repaired to 85 to 98% in most runs (Fable 40 mm off: -0%); cage bend stayed in LiDAR runs; pallet band rebuilt at deck height | not given |
| Bent-face schedule fault | 2026-11-22 | two servers on one runs folder | servers failed each other's jobs and shared one key folder; fixed with one runs folder per run | two Astra runs repeated |
