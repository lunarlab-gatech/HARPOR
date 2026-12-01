# Environment variables and private files

This appendix lists the environment variables that HARPOR reads and the private files that hold keys, tokens and settings. The chapters give the context of each one.

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `ANTHROPIC_*`, `OPENAI_*`, `CODEX_*` | removed | `ContainerShell.environment` | never passed to the Claude shell |
| `ANTHROPIC_API_KEY` | from the key file | `claude_agent.read_key`, `controller.read_keys` | key of the `opus` and `fable` agents |
| `APPTAINER_CACHEDIR` | `$APPTAINER_TMPDIR/apptainer_cache` | `setup/agent.sh`, apptainer | build cache |
| `APPTAINER_TMPDIR` | `$TMPDIR`, else `/tmp` | `setup/agent.sh`, apptainer | build temp folder |
| `BASH_ENV`, `ENV` | removed | `ContainerShell.environment` | never passed to the Claude shell |
| `CODEX_API_KEY` | copied from `OPENAI_API_KEY` by the key wrapper | Codex CLI | the only variable from which `codex exec` reads its key |
| `CODEX_HOME` | `/session/codex_home`, set by the controller | Codex CLI | folder of `config.toml` |
| `CONDA_PREFIX` | `$G/envs/sam3d` in the scripts, else `sys.prefix` (`mvsam3d.sam3d`) | SAM 3D `notebook/inference.py` | read at import |
| `CONDA_PREFIX`, `CPATH`, `LIBRARY_PATH`, `PATH` | of `$G/envs/sam3d` | set by `STAGE_A_ENV` | the Stage A toolchain |
| `CPATH` | `$G/envs/sam3d/targets/x86_64-linux/include` | the nvdiffrast build, `vomp` stage | header search path |
| `CUDA_HOME` | `$CONDA_PREFIX` of `envs/vomp11` | `vomp` stage, set by `VOMP_ENV` | CUDA of the VoMP environment |
| `CUDA_HOME`, `FORCE_CUDA` | `$CONDA_PREFIX`, `1` | builds in `sam3d.sh`, `vomp11.sh` | CUDA extension builds |
| `DOCKER_LOG`, `RUN_SLEEP` | test values | `tests/test_docker_sandbox.py` fake docker | call log, sleep of a fake `docker run` |
| `HARPOR_BLENDER` | `blender`; the tool server sets the helper Blender command | `tools.main` | Blender command prefix, split like a shell line; the tool server sets the `blender_command` container |
| `HARPOR_CONTROL` | `HARPOR_WORK/../control`; the tool server sets `S/control` | `tools.main` | the control folder, resolved; the tool server sets `S/control` |
| `HARPOR_DATA` | `~/harpor-data` (harpor-docker), `/data` in the image | `harpor-docker`, `entrypoint.sh`, `controller._docker_source` | the data folder inside HARPOR's docker container |
| `HARPOR_FAKE_GLB_SCENE` | unset | `fake_agent` | tests: the fake Blender keeps the scene as a GLB |
| `HARPOR_FAKE_SIM` | `{}` | `fake_agent.fake_sim` | tests: per link a finding code, or `{"error": text}` |
| `HARPOR_HOST_DATA` | set by `harpor-docker` to the physical host path | `entrypoint.sh check`, `controller._docker_source` | host path of the data folder; unset means HARPOR runs outside a container |
| `HARPOR_HULL_CACHE` | set by the host to `S/control/hulls` | `sim_check` and `supervise` subprocesses, `mjcf.convex_parts` | folder of cached CoACD hulls; `validate` and `physics_review` set `S/control/hulls` |
| `HARPOR_IMAGE` | `harpor:0.1` | `containers/harpor-docker`, Dockerfile ARG | the image tag; also the sibling image |
| `HARPOR_MUJOCO` | `$G/envs/mujoco/bin/python`, exported by `steps.command` for the agent stage of an articulated job | agent stage of an articulated job, `agent_step.check_mujoco`, `validate`, `harpor.agent.validate` (through `simulate`), `validate.run_sim`, `physics_review.check`, `agent_step.check_mujoco`, `harpor.agent.validate`, set for the agent stage of an articulated job | the `envs/mujoco` interpreter, split like a shell; `steps.MUJOCO_ENV` sets `$G/envs/mujoco/bin/python` for an articulated job's agent stage |
| `HARPOR_REMOTE_CODE` | none, required | `open_slurm.sh` | repository on the login node (quote a `~`) |
| `HARPOR_ROOT` | `~/harpor` (`/opt/harpor` in the image) | `setup/common.sh`, `steps.config_from_env`, `start_slurm.sh`, `entrypoint.sh`, `steps.config_from_env` (server, `run.py`) | the root `G` with envs, clones, SIF, caches, `webapp_runs` |
| `HARPOR_SANDBOX` | unset (then `$G/sif/harpor-agent.sif`); `docker:harpor:0.1` in the image; `docker:IMAGE` from harpor-docker | `steps.config_from_env`, `entrypoint.sh check`, web app configuration, `steps.config_from_env`, `steps.command` (`--sif` of split) | `docker:IMAGE` sandbox for the agent and Blender |
| `HARPOR_SKIP_AGENT` | unset | `setup/install.sh` | `1` skips `setup/agent.sh` (the docker build sets it) |
| `HARPOR_SKIP_WEIGHTS` | unset | `setup/install.sh` | `1` skips `setup/weights.sh` (the docker build sets it) |
| `HARPOR_SSH_HOST` | none, required | `open_slurm.sh` | user@login-node of the cluster |
| `HARPOR_SSH_SOCKET` | `~/.ssh/cm-harpor` | `open_slurm.sh` | the SSH ControlMaster socket |
| `HARPOR_TOOL_SOCKET` | `/opt/harpor-agent/sock/tools.sock` | `harpor_tool.py`, `harpor/agent/bin/harpor_tool.py` | Unix socket of the tool server; the controller sets it in the agent's containers (`HELPER_ENV`) |
| `HARPOR_WORK` | `/work`; the tool server sets `S/work` | `tools.main` | the work folder on the host, resolved; the tool server sets `S/work` |
| `HF_HOME` | `$G/.cache/huggingface` (set by `steps.command` for part_masks and in the Stage A lines) | huggingface_hub, `setup/weights.sh`, the stage commands, transformers in `masks`, DA3 and SAM 3D, transformers (SAM 3), `vomp` stage, set by the stage scripts | the Hugging Face cache with the weights |
| `HF_TOKEN` | unset | `setup/weights.sh`, `harpor-docker` (passed by name with `-e HF_TOKEN`) | Hugging Face Read token with access to `facebook/sam3` and `facebook/sam-3d-objects` |
| `HF_TOKEN_PATH` | `$HF_HOME/token` | `setup/weights.sh` | a token file to use when `HF_TOKEN` is unset |
| `HOME` | the user's (`/data/home` in the image) | `fileio.config_dir`, `open_slurm.sh`, `fileio.config_dir` (read at each call) | where `~/.config/harpor` is |
| `HOME`, `TMPDIR` | `/tmp`, set in each docker sandbox | the sandbox | home and temporary folder in a docker container |
| `LIBRARY_PATH` | `$G/envs/sam3d/targets/x86_64-linux/lib:$G/envs/sam3d/lib` | the nvdiffrast build, `vomp` stage | library search path |
| `MAMBA_ROOT_PREFIX` | set to `$G/micromamba` | micromamba | package cache |
| `MAX_JOBS` | `nproc` (Dockerfile ARG 16) | `setup/sam3d.sh`, `setup/vomp11.sh` | parallel compile jobs |
| `MUJOCO_GL` | `egl` on Linux when unset, set by `physics_review.check` | `supervise` subprocess, MuJoCo's renderer in `supervise.py` | headless rendering backend |
| `NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES` | `all` (image) | NVIDIA Container Toolkit | GPUs and driver capabilities |
| `OMP_NUM_THREADS` | 16 unless the server sets it (Stage A lines) | stage commands (`steps.py`), numeric libraries, numpy and friends, `vomp`, `align` and `estimate` stages, `STAGE_A_ENV`, `VOMP_ENV` | thread count of the vote, split and finish steps |
| `OPENAI_API_KEY` | from the key file | key wrapper, `controller.read_keys` | key of the `astra` agent |
| `PATH` | image: `/opt/codex/bin`, `/opt/node/bin`, `/opt/blender` first | the agent tools, the Stage A scripts | the tools of `envs/sam3d` |
| `PIP_CACHE_DIR` | set to `$G/.cache/pip` | pip | pip cache |
| `PIP_CONFIG_FILE` | set to `/dev/null` | pip | skips the user's `pip.conf` (ICE's NVIDIA PyIndex adds an index that does not resolve) |
| `PIP_EXTRA_INDEX_URL` | `https://download.pytorch.org/whl/cu121` | pip in `sam3d.sh` | torch cu121 wheels |
| `PIP_FIND_LINKS` | kaolin page for torch 2.5.1 cu121 | pip, `inference` extra of SAM 3D | kaolin wheels |
| `PREPEND_PATH` | `/opt/harpor-agent/bin` (set by `controller.HELPER_ENV`) | Apptainer | puts the helper commands first on `PATH` in the container |
| `PYTHONPATH` | the repository, for the MuJoCo subprocesses | python, the helper process, MuJoCo subprocesses, Python | lets `python -m harpor.agent.tools` import the repository |
| `PYTHONSAFEPATH` | `1` for the MuJoCo subprocesses | python, the helper process, MuJoCo subprocesses, Python | keeps the starting folder off `sys.path` |
| `PYTHONUNBUFFERED` | `1`, from `steps.command` for every stage | every stage, Python, every stage process (`steps.command`) | printed lines reach the stage log at once |
| `PYTHONUNBUFFERED`, `PYTHONPATH` | `1`, the repo | `fake_steps.command` | stand-in stage processes in tests |
| `SLURM_JOB_ID` | none | `server.main` (webapp.json `slurm_job`), `Runner._claim` | the Slurm job of the server |
| `SLURM_JOB_ID`, `SLURMD_NODENAME` | set by Slurm | `server.main` | written to `webapp.json` as `slurm_job`, `slurm_node` (reuse rule) |
| `SLURMD_NODENAME` | none | `server.main` (webapp.json `slurm_node`) | the node of the server |
| `STUB_LOG`, `GPUS` | test values | `tests/test_setup_scripts.py` stubs | call log, fake GPU list (default `8.6`) |
| `TMPDIR` | system (`/data/tmp` in the image) | `setup/agent.sh`, tool server | temp files and socket folders |
| `TMPDIR` (host)` | the system's | `tempfile.mkdtemp` in `run_container_session` | parent of the socket folder; in the docker image it is in the data folder |
| `TORCH_CUDA_ARCH_LIST` | from `nvidia-smi` in `cuda_arch`; Dockerfile ARG `8.0;8.6;8.9;9.0` | `setup/common.sh` (`cuda_arch`), CUDA builds of `sam3d.sh`, `vomp11.sh`, nvdiffrast, which clears it, nvdiffrast clears it | GPU capabilities to build for; a value above 9.0 stops the build; no stage sets it at run time |
| `TORCH_EXTENSIONS_DIR` | `$G/.cache/torch_extensions`, VoMP `$G/.cache/torch_extensions_vomp11` | the nvdiffrast plugin build, `vomp` stage, set by the stage scripts | keeps the build out of the home folder |
| `TORCH_HOME` | `$G/.cache/torch` | torch in `prep`, `da3`, `sam3d`, `place`, `vomp` stage, set by `STAGE_A_ENV`, `VOMP_ENV` | the torch cache |
| `TORCH_HOME`, `TORCH_EXTENSIONS_DIR`, `CONDA_PREFIX`, `CPATH`, `LIBRARY_PATH` | set by the stage commands | `envs/sam3d`, `envs/da3`, `envs/vomp11` stages | caches and CUDA headers for run-time builds |
| `WEBAPP_DEMOS` | none | `steps.config_from_env`, `steps.config_from_env` (server only, `run.py` sets none), `steps.config_from_env` (server), `demos.py` (`add --out`, `check DIR`), `site.py build` (`--demos`) | The demos folder. The server shows it at `/demos.html`, and the commands use it when no folder is given |
| `WEBAPP_RUNS` | `$G/webapp_runs` (`/data/runs` in the image) | `steps.config_from_env` | the folder of the job folders |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `$G/.cache/huggingface/token` | 0600 (umask 077) | the Hugging Face Read token |
| `$G/webapp_runs/server.log` | 0600 (umask 077 of `start_slurm.sh`) | the server output, with the login token |
| `$HARPOR_DATA/cache/huggingface/token` | 0600 | the token in the docker route |
| `$HARPOR_DATA/home/.config/harpor/` | as above | the same files in the docker route |
| `/dev/shm/harpor-webapp-<uid>-run-<12 hex>/` | 0700 | the key folder of `run.py` for one runs folder (SHA-256 of its path) |
| `/dev/shm/harpor-webapp-<uid>/` | 0700 | folder of the stage's key file (system temporary folder on macOS) |
| `/dev/shm/harpor-webapp-<uid>/<job_id>.env` | folder 0700, file 0600 | OPENAI_API_KEY=... (astra) or ANTHROPIC_API_KEY=... (opus, fable) for the `propose` stage when the VLM lists the parts; deleted when the stage ends |
| `J/`, `J/video/`, `J/logs/` | 0700 | the job folder |
| `J/frames/`, `J/frames/thumbs/`, `J/frames/topic_previews/` | 0700 | created by `video.py` |
| `J/job.json`, `J/video/<name>` | 0600 | the job state, the input |
| `J/lidar/` | 0700 (server chmod; `cache_write` mkdir mode) | the LiDAR outputs and the calibration |
| `J/lidar/`, `J/lidar/calibration/` | 0700 | the calibration folder |
| `J/lidar/calibration/` | 0700 | the one uploaded calibration file |
| `J/lidar/calibration/<name>` | 0600 | the uploaded calibration |
| `J/lidar/cloud/` | 0700 (mkdir mode) | the clouds of the Inputs tab |
| `J/lidar/geometry/` | 0700 (mkdir mode) | measured returns per pool view |
| `J/physics/` | 0700 when `align_job` creates it | the physics outputs |
| `J/scene/images/` | 0700 | created by `video extract` |
| `J/video/<name>` | 0600 | the upload, created as `<name>.part` with mode 0600 |
| `J/video/stray/` | 0700 | the unpack folder, created by `stray.unpack` |
| `J/video/stray/.tmp/` | 0700 | the members while they stream |
| `J/video/stray/export/` files` | 0600 | each extracted member, created with `O_EXCL`; its folders 0700 |
| `RUNS/.runner.json` | 0600 | the holder of the runs folder |
| `S/control/` | never mounted in an agent container | events, clock record, manifest and parts copies, host copies of exports, staging |
| `S/control/candidates/vNN/candidate.glb` | 0444 | read-only stored candidate |
| `S/control/exports/` | read-only for the helpers' Blender container, invisible to the agent | host copies of exports |
| `S/control/lidar/` | default, not mounted in the agent's containers | authoritative returns, split, settings, mask copies, scores and baseline |
| `S/control/physics/config.json` | no mode set by this code | holds `key_file`, the path of the key file, not the key |
| `S/control/physics_checks/<sha16>/answer_N.txt` | default, host-only | raw model answers, after `scrub` of every key of the key file |
| `S/control/staging/` | read-write only for the helpers' Blender container | staged exports and reports |
| `S/control/validate/` | default, host-only | host copies of candidates and cached reports |
| `S/work/checkpoints/NNN-<receipt>.glb` | 0444 | read-only checkpoint, written by the `checkpoint` helper |
| `socket folder `harpor-*` (`tempfile.mkdtemp`)` | 0700 on the host, bound read-only at `/opt/harpor-agent/sock` | `tools.sock` |
| `the key file named in `config.json` | as the web app keeps it | `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`, read by `physics_review.judge` |
| `the key file of `--key-file` (estimate stage)` | 0600, written and deleted by the job runner | one line `OPENAI_API_KEY=...` or `ANTHROPIC_API_KEY=...`; `estimate_step` reads it into memory only |
| `~/.config/harpor/` | 0700 when `write_info` creates it, an existing folder keeps its mode | webapp.json and the key files of `run.py` |
| `~/.config/harpor/anthropic.env` | 0600, folder 0700, no symbolic link | `ANTHROPIC_API_KEY=<key>` for `run.py --agent opus` or `fable` |
| `~/.config/harpor/openai.env` | 0600 (test: no group or other bits) | `OPENAI_API_KEY=...` for `--agent astra` of the terminal command, and for a hand-run Codex session |
| `~/.config/harpor/webapp.json` | 0600 (`write_json(private=True, indent=1)`) | `node` (fqdn), `port`, `token`, `url_path` (`/?token=T`), `slurm_job`, `slurm_node`; deleted by the server on stop if its token still matches |
| `~/.config/harpor/webapp_forward_<port>` | user umask | `LOCAL_PORT:NODE:PORT` of the last forward of `open_slurm.sh` |
