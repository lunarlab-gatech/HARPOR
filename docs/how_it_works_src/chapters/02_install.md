# Installation, environments and deployment

This chapter describes the machine that HARPOR needs and the scripts that build its software. The chapter also
describes the docker image, the two ways to start the web app and the security rules of a deployment. The last
sections describe the licenses and the test suite, which runs whole jobs without a GPU.

The chapter names the models that HARPOR runs. Segment Anything Model 3 (SAM 3) makes the object masks. SAM 3D
Objects and its multi-view variant MV-SAM3D build the textured mesh. Depth Anything 3 (DA3) gives the cameras and the
depth. VoMP v1.1 predicts material properties for each voxel of the mesh.

The last stages write the MuJoCo model format (MJCF), Universal Scene Description (USD) and Unified Robot Description
Format (URDF) files. MuJoCo (Multi-Joint dynamics with Contact) is the simulator that tests the models.

## Requirements and their reasons

### GPU and driver

HARPOR runs on a Linux x86_64 machine with an NVIDIA GPU. The GPU must have a compute capability from 8.0 to 9.0.
This range covers the Ampere, Ada and Hopper generations. The README names RTX 30xx and RTX 40xx cards, the A100, the
A6000, the L40S, the H100 and the H200.

Blackwell GPUs do not work. A Blackwell GPU, such as an RTX 50xx or a B200, has a compute capability of 10.0 or 12.0.
The limit comes from two pinned PyTorch versions. Torch 2.5.1 in `envs/sam3d` and torch 2.4.0 in `envs/vomp11` build
Compute Unified Device Architecture (CUDA) extensions for no GPU newer than 9.0. For this reason, `setup/common.sh`
stops a build when its GPU list holds a value above 9.0.

The machine needs an NVIDIA driver for CUDA 13.0 or newer. `setup/sam3seg.sh` installs the cu130 build of torch
2.14.1. The header of that script names the driver branch: R580 or newer. The README states that `envs/da3` also uses
a cu130 build of torch. `envs/sam3d` and `envs/vomp11` bring their own CUDA 12.1 toolkits and compilers. The machine
therefore needs the driver but no system CUDA toolkit.

### Programs on the machine

The setup scripts need a few programs on the machine itself. Blender and the `bpy` module need the X Window System and
OpenGL (X and GL) libraries. The table lists each program and its reason.

| Program | Used by | Reason |
|---|---|---|
| curl | `setup/common.sh` | downloads micromamba |
| git | the scripts that clone a model | clones SAM 3D Objects, MV-SAM3D, DA3 and VoMP |
| bzip2 | `setup/common.sh` | unpacks the micromamba archive with `tar -xj` |
| X and GL libraries | Blender, `bpy` in `envs/vomp11` | the list in `containers/Dockerfile` and in VoMP's `install_env.sh` |
| Apptainer | `setup/agent.sh`, the agent stage | builds and runs the agent's sandbox on a machine without docker |
| docker, NVIDIA Container Toolkit | `containers/harpor-docker` | runs the docker image with the GPUs |
| `squeue`, `scontrol`, `srun` | `harpor/webapp/start_slurm.sh` | start the web app inside a Slurm job |
| `module` (optional) | `setup/common.sh`, `start_slurm.sh` | clears the default modules of a cluster |

### Hugging Face access

SAM 3 and SAM 3D Objects are gated models on Hugging Face. The user requests access to `facebook/sam3` and
`facebook/sam-3d-objects` with one Hugging Face account. The user then creates a Read token for that account, and
`setup/weights.sh` takes the token from `HF_TOKEN`.

The stages need the token at run time too. Each load of a gated model asks the hub with the token, also from the
cache. For this reason, `setup/weights.sh` keeps the token in `$HF_HOME/token`, where the stages find it.

### API keys

The agent stage and the friction estimate need an API key of the job's model provider. The agent `astra` is
GPT-6.2-Astra, which runs through the Codex command-line interface (CLI). The agent `astra` needs an OpenAI key. The
agents `opus` (Claude Opus 5.5) and `fable` (Claude Fable 5.2) need an Anthropic key. A job with the agent `none`
needs no key. Such a job skips the `estimate`, `mjcf`, `usd` and `urdf` stages.

The browser sends the key with the start of a job. The terminal command reads the key from a key file in
`~/.config/harpor`. The chapter "Stage B: the agent session" describes how the key reaches the agent.

### Time and disk

ICE is the Slurm cluster where the project runs its jobs. The README and the script headers give these times and
sizes.

| Task | Time | Disk | Source |
|---|---|---|---|
| `setup/install.sh` with the weights | one to two hours | about 90 GB | script header, README note 6 |
| `setup/weights.sh` | not given | about 30 GB | script header |
| the SAM 3D Objects weights alone | about a minute on ICE | 13.2 GB | README note 3 |
| the docker build | about two hours | about 60 GB | `containers/Dockerfile` header |
| a fresh `setup/install.sh` on an ICE L40S node | 34 minutes | not given | README note 6 |

The docker build needs no GPU. The Dockerfile header asks for plenty of memory. The build runs 16 compile jobs in
parallel by default (`MAX_JOBS=16`).

## The root folder

The **root folder** holds everything that the setup scripts build. `setup/common.sh` sets the shell variable `G` to
`HARPOR_ROOT`, or to `~/harpor` when `HARPOR_ROOT` is empty. The web app reads the same root in
`steps.config_from_env`. `harpor/webapp/start_slurm.sh` reads the root with the same default. This chapter calls the
root folder `G`, as the code does.

```
$HARPOR_ROOT/                       G, by default ~/harpor
  tools/micromamba                  the micromamba binary
  micromamba/                       MAMBA_ROOT_PREFIX, micromamba's package cache
  envs/web/                         the server's environment
  envs/sam3d/                       SAM 3D Objects, MV-SAM3D, the agent controller
  envs/da3/                         Depth Anything 3 (a venv)
  envs/sam3seg/                     SAM 3 masks
  envs/vomp11/                      VoMP v1.1
  envs/mujoco/                      MJCF, USD and URDF export
  .cache/pip/                       PIP_CACHE_DIR during the install
  .cache/huggingface/               HF_HOME: the token, the SAM 3 and DA3 weights
  .cache/torch/                     TORCH_HOME of the stages
  .cache/torch_extensions/          the nvdiffrast plugin build of envs/sam3d
  .cache/torch_extensions_vomp11/   the extension builds of envs/vomp11
  sam-3d-objects/                   clone at f91db41, weights in checkpoints/hf/
  MV-SAM3D/                         clone at abb04b5
  Depth-Anything-3/                 clone at 3d835ec
  VoMP/                             clone at 641a22d, weights in weights/vomp_1_1/
  sif/harpor-agent.sif              the agent's Apptainer image
  webapp_runs/                      the job folders and server.log
```

The repository can live anywhere. In the docker image, the repository is `/opt/harpor/code`. On ICE, the README sets
`G=$(readlink -f ~/scratch)/gator` and keeps the repository in `$G/HARPOR`.

No setup script installs the `harpor` package into an environment. Each stage command changes to the repository
folder and runs `python -m` there. Python then finds the package in the current folder. The `vomp` stage differs,
because that stage runs `harpor/physics/vomp_run.py` by its path from the VoMP clone.

`WEBAPP_RUNS` moves the job folders out of `$G/webapp_runs`. The chapter "The web app server, the job runner and the
command line" describes the job folders.

## The environments

HARPOR runs in six environments under `G` and in one Apptainer image. Five environments are micromamba environments,
and `envs/da3` is a Python venv. The table gives the type, the builder and the users of each one.

| Environment | Type and Python | Built by | What runs in it |
|---|---|---|---|
| `envs/web` | micromamba, Python 3.12 | `setup/web.sh` | the server, the terminal command, the stages `topics`, `frames`, `extract`, `lidar`, `select` and `package`, the video encoding of `turntable` |
| `envs/sam3d` | micromamba, the Python of SAM 3D's `default.yml` | `setup/sam3d.sh` | the stages `prep`, `sam3d`, `place`, `propose`, `agent`, `align` and `estimate`, the vote and split of `parts`, the frames of `turntable` |
| `envs/da3` | venv on the Python of `envs/sam3d` | `setup/mvsam3d.sh` | the stage `da3` |
| `envs/sam3seg` | micromamba, Python 3.12 | `setup/sam3seg.sh` | the stage `masks` and the part masks of `parts` |
| `envs/vomp11` | micromamba, Python 3.11 | `setup/vomp11.sh` | the stage `vomp` |
| `envs/mujoco` | micromamba, Python 3.11 | `setup/mujoco.sh` | the stages `mjcf`, `usd` and `urdf`, the MuJoCo test of joints in `agent` |
| `sif/harpor-agent.sif` | Apptainer image on Ubuntu 24.04 | `setup/agent.sh` | the Codex CLI, the Claude shell and every Blender run |

`envs/sam3d` takes its Python version from `environments/default.yml` in the SAM 3D Objects clone. The repository does
not name that version. `envs/da3` uses the same Python, because `setup/mvsam3d.sh` creates the venv with the
interpreter of `envs/sam3d`.

### Why the environments are separate

- `envs/sam3seg` cannot share `envs/sam3d`. Transformers 5.20 needs torch 2.6 or newer, and `envs/sam3d` has torch
  2.5.1.
- DA3 gets a venv of its own. DA3 leaves its dependencies unpinned, and an install into `envs/sam3d` can change torch
  there. DA3 also runs as a stage of its own.
- MV-SAM3D has no environment of its own. Its requirement files are byte-identical to those of SAM 3D Objects. The
  stage puts the MV-SAM3D code first on `sys.path`.
- The server needs only `envs/web`. Every stage runs as a subprocess with the interpreter of its own environment.
- The agent controller and the Claude loop run in `envs/sam3d`, with the controller's interpreter. For this reason,
  `setup/sam3d.sh` adds anthropic 1.15.0 to `envs/sam3d`. The web app tests an Anthropic key with the anthropic
  package of `envs/web`.

### Run-time variables of the stages

The stage commands of `harpor/webapp/steps.py` set variables for each environment. The chapter "The web app server,
the job runner and the command line" gives the full commands. The table lists the variables that belong to the
environments.

| Environment | Variables | Note |
|---|---|---|
| `envs/sam3d`, also for `da3` | `HF_HOME`, `TORCH_HOME`, `TORCH_EXTENSIONS_DIR=$G/.cache/torch_extensions`, `OMP_NUM_THREADS` | `OMP_NUM_THREADS` is 16 unless the server's environment sets it |
| `envs/sam3d`, also for `da3` | `CONDA_PREFIX=$G/envs/sam3d`, `CPATH`, `LIBRARY_PATH`, `PATH` with `envs/sam3d/bin` first | the CUDA headers and libraries of the environment |
| `envs/sam3seg` | `HF_HOME=$G/.cache/huggingface` | the SAM 3 weights and the token |
| `envs/vomp11` | micromamba activation, then `CUDA_HOME`, `HF_HOME`, `TORCH_HOME`, `TORCH_EXTENSIONS_DIR`, `OMP_NUM_THREADS`, `CPATH`, `LIBRARY_PATH` | the extension folder is `$G/.cache/torch_extensions_vomp11` |
| `envs/mujoco` | `HARPOR_MUJOCO=$G/envs/mujoco/bin/python` | set for the `agent` stage of an articulated job |

README note 3 gives the reasons for the `envs/sam3d` variables. SAM 3D's `notebook/inference.py` reads `CONDA_PREFIX`
at import. The nvdiffrast library compiles its plugin on first use. That build needs `CPATH` and `LIBRARY_PATH` to find
the CUDA headers and libraries of the environment. README note 3 records that the build failed without them, with the
error `cuda_runtime.h: No such file`. `TORCH_EXTENSIONS_DIR` keeps that build out of the home folder, which has 30 GB
on ICE.

No stage sets `TORCH_CUDA_ARCH_LIST`. The nvdiffrast library clears the variable before its build. Torch then builds
the plugin for the visible GPUs with Parallel Thread Execution (PTX) code. The first SAM 3D run downloads MoGe and
DINOv2 into the caches.

## The setup scripts

### Shared behavior

Every setup script works under `G`. Every script except `setup/install.sh` sources `setup/common.sh` first. Every
script stops at the first failed command, because each one sets `-e` and `pipefail`. The scripts `web.sh`, `sam3d.sh`,
`sam3seg.sh`, `vomp11.sh` and `mujoco.sh` also set `-x` and print each command.

A script skips what is already built. A script creates an environment only when its folder is missing. A script clones
a repository only when its folder is missing. The script then sets the clone to the pinned commit with `git checkout`
on every run. The pip installs also run on every call, and pip finds the pinned versions in place. The user therefore
runs a script again after a fix, and each script also runs on its own.

Each script ends with a marker line.

| Script | Last line |
|---|---|
| `install.sh` | `==== INSTALL_OK HH:MM:SS` |
| `web.sh`, `sam3d.sh`, `sam3seg.sh`, `vomp11.sh`, `mujoco.sh`, `agent.sh` | `SETUP_OK` |
| `mvsam3d.sh` | `== done HH:MM:SS` |
| `weights.sh` | `WEIGHTS_OK` |

### setup/common.sh

`setup/common.sh` runs five steps in this order.

1. The file runs `module purge` when the `module` command exists. A machine without environment modules skips this
   step. README note 3 gives the reason. On ICE, the default modules broke the conda C++ compiler with the error
   `cannot execute 'cc1plus'`. The same builds passed after `module purge` and a new activation of the environment.
   The purge also clears conda's `CC` and `CXX`.
2. The file sets `G=${HARPOR_ROOT:-$HOME/harpor}`.
3. The file creates `$G/tools`, `$G/envs` and `$G/.cache`, and it changes to `$G`.
4. The file exports four variables (see the table below).
5. The file downloads micromamba into `tools/micromamba` when that file is not executable.

```bash
[ -x tools/micromamba ] || curl -Ls \
  https://micro.mamba.pm/api/micromamba/linux-64/latest \
  | tar -xj -C tools --strip-components=1 bin/micromamba
```

The URL names the latest build. The scripts therefore pin no micromamba version.

| Variable | Value | Reason |
|---|---|---|
| `MAMBA_ROOT_PREFIX` | `$G/micromamba` | micromamba keeps its package cache under `G` |
| `PIP_CACHE_DIR` | `$G/.cache/pip` | pip keeps its cache under `G` |
| `HF_HOME` | `$G/.cache/huggingface` | the Hugging Face cache and token, which the stages read too |
| `PIP_CONFIG_FILE` | `/dev/null` | pip skips the user's `pip.conf` |

README note 6 gives the reason for `PIP_CONFIG_FILE`. A user's `pip.conf` can add an extra index that does not
resolve. pip then retries that index for every package. On ICE, the file `~/.config/pip/pip.conf` from NVIDIA PyIndex
adds `pypi.ngc.nvidia.com`, which does not resolve. The scripts leave the user's file as it is.

#### The function cuda_arch

`setup/sam3d.sh` and `setup/vomp11.sh` call `cuda_arch` before they build CUDA extensions. The function sets
`TORCH_CUDA_ARCH_LIST`, the list of GPU compute capabilities that the extensions target. A build for the wrong GPU does
not run. The function runs four steps.

1. When `TORCH_CUDA_ARCH_LIST` is empty, the function asks `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`.
   The function sorts the answers, drops duplicates and joins them with `;`. For example, GPUs of capability 9.0, 8.9
   and 9.0 give `8.9;9.0`.
2. When `nvidia-smi` fails, the script stops with
   `nvidia-smi found no GPU: run this on a GPU machine, or set TORCH_CUDA_ARCH_LIST`.
3. The function removes a `+PTX` suffix from each entry and compares the number with 9.0. An entry above 9.0 stops the
   script with `TORCH_CUDA_ARCH_LIST has X: HARPOR's torch versions build for 9.0 (Hopper) at most`.
4. The function exports `TORCH_CUDA_ARCH_LIST`.

The user sets the list by hand in two cases. A machine without a GPU, such as a docker build, has no GPU to ask. A
cluster with mixed GPUs needs every kind, also the kinds that the build node does not see. ICE mixes L40S nodes (8.9)
with H100 and H200 nodes (9.0), so the README recipe uses `8.9;9.0`. A change of the list means a new build of the
environment (README note 3).

#### The function check_imports

`check_imports MODULE...` imports each module with the `python` on `PATH`, which belongs to the active environment.
An `ImportError` whose text names `libcuda.so` gives a note and does not stop the script. The note reads
`MODULE: not imported, as this machine has no NVIDIA driver (ERROR)`. Every other import error stops the script. The reason is
the docker build: the build machine has no NVIDIA driver, and some modules load `libcuda.so.1` on import. The function
ends with the line `imports checked:` and the module names.

### setup/install.sh

`setup/install.sh` builds everything under `G`: the six environments, the agent's Apptainer image and the weights. The
script runs the other scripts in order, each one as `bash setup/<step>.sh`. The docker image runs this script itself,
with both skip variables set.

| Variable | Effect |
|---|---|
| `HARPOR_SKIP_AGENT=1` | skips `setup/agent.sh`, because the docker image has the agent's tools inside |
| `HARPOR_SKIP_WEIGHTS=1` | skips `setup/weights.sh`, which needs `HF_TOKEN` and can run later on its own |
| `TORCH_CUDA_ARCH_LIST` | the GPUs to build for, on a machine without a GPU or for a cluster with mixed GPUs |
| `MAX_JOBS` | the number of parallel compile jobs, by default the number of cores |

The script runs four steps.

1. The script runs `web`, `sam3d`, `mvsam3d`, `sam3seg`, `vomp11` and `mujoco` in this order. Before each step, the
   script prints `==== <step> HH:MM:SS`.
2. The script runs `setup/agent.sh`, with two exceptions. With `HARPOR_SKIP_AGENT=1`, the script prints
   `==== agent: skipped (HARPOR_SKIP_AGENT=1)`. Without an `apptainer` command, the script prints to standard error
   that the agent and the 360 video need `setup/agent.sh`.
3. The script runs `setup/weights.sh` unless `HARPOR_SKIP_WEIGHTS=1`. The skip message tells the user to run
   `setup/weights.sh` later with `HF_TOKEN` set.
4. The script prints `==== INSTALL_OK HH:MM:SS`.

The script stops at the first failed step, because it sets `-e` and `pipefail`. The user fixes the cause and runs the
script again. Each step then skips what it built before.

### setup/web.sh

`setup/web.sh` builds `envs/web`, the environment of the server, the terminal command and the CPU stages. The script
takes about a minute and runs three steps.

1. The script creates `envs/web` with micromamba from conda-forge, with `python=3.12` and `pip`, unless the folder
   exists.
2. The script installs the pinned packages of the table with the pip of `envs/web`.
3. The script imports `fastapi`, `uvicorn`, `av`, `rosbags`, `anthropic`, `httpx`, `trimesh`, `numpy`, `scipy` and
   `PIL`. The script prints the versions of fastapi and av, and then `SETUP_OK`.

The pins are the versions of `envs/web` on ICE on 2026-11-08.

| Package | Version | Use |
|---|---|---|
| fastapi | 0.143.2 | the server |
| uvicorn | 0.54.0 | the server's HTTP worker |
| av (PyAV) | 19.0.1 | video decoding and encoding |
| rosbags | 0.11.8 | rosbag reading |
| anthropic | 1.15.0 | the key test of the Claude agents |
| httpx | 0.28.1 | an HTTP client library |
| trimesh | 5.1.1 | mesh handling |
| numpy | 2.5.4 | arrays |
| scipy | 1.18.1 | numerical routines |
| pillow | 12.3.0 | images |

### setup/sam3d.sh

`setup/sam3d.sh` builds `envs/sam3d` with SAM 3D Objects, nvdiffrast and anthropic. The script takes about an hour.
MV-SAM3D, the agent controller and most stages run in this environment. The script header states that the environment
brings its own CUDA 12.1 toolkit and gcc 12. The machine therefore needs only an NVIDIA driver at run time. The build
needs no GPU when `TORCH_CUDA_ARCH_LIST` is set.

1. The script calls `cuda_arch`. pytorch3d, flash_attn and gsplat build for the GPUs of that list.
2. The script clones `https://github.com/facebookresearch/sam-3d-objects.git` into `sam-3d-objects` unless the folder
   exists. The script sets the clone to commit `f91db411c50efee93d8db7aeb323885650f6f722`.
3. The script creates `envs/sam3d` from `sam-3d-objects/environments/default.yml` unless the folder exists.
4. The script activates `envs/sam3d` through the micromamba shell hook.
5. The script exports `CUDA_HOME=$CONDA_PREFIX`, `FORCE_CUDA=1`, `MAX_JOBS` (by default the number of cores) and
   `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121`.
6. In the clone, the script installs SAM 3D Objects in editable mode three times, with the extras `dev`, `p3d` and
   `inference`. The last install adds `PIP_FIND_LINKS` with NVIDIA's kaolin wheels for torch 2.5.1 and CUDA 12.1.
7. The script runs `python patching/hydra`. This patch of SAM 3D replaces `core/utils.py` of hydra 1.3.2 with a fixed
   copy. The patch can run again.
8. The script installs `huggingface-hub[cli]<1.0`.
9. The script installs nvdiffrast v0.3.3 from `git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3`, without build
   isolation.
10. The script installs anthropic 1.15.0 and trimesh 5.1.1. The agent controller and the estimate stage ask Claude
    through anthropic in this environment. The align stage voxelizes the final mesh with trimesh. SAM 3D leaves
    trimesh unpinned, and the script comment names 5.1.1 as the version of HARPOR's mesh code on ICE.
11. The script calls `check_imports torch pytorch3d kaolin gsplat nvdiffrast flash_attn anthropic rtree trimesh`.
12. The script prints the torch version, the CUDA version and `GPU` or `no GPU`. The script asserts that the torch
    version starts with `2.5.1`.
13. The script prints `SETUP_OK`.

README note 3 records the output `2.5.1+cu121 12.1` of this test on ICE. README note 3 also lists the same build as a
manual recipe, with `TORCH_CUDA_ARCH_LIST="8.9;9.0"` and `MAX_JOBS=16`. The manual recipe runs `./patching/hydra`,
while the script runs `python patching/hydra`.

### setup/mvsam3d.sh

`setup/mvsam3d.sh` fetches MV-SAM3D and builds `envs/da3` for DA3. The script takes about ten minutes, and
`envs/sam3d` must exist first. MV-SAM3D reuses `envs/sam3d` and the SAM 3D weights. DA3 gets its own venv, because its
unpinned dependencies can change torch in `envs/sam3d`.

1. The script stops unless `envs/sam3d/bin/python` is executable. The message is
   `no $G/envs/sam3d: build it first (setup/sam3d.sh, README.md note 3)`.
2. The script clones `https://github.com/devinli123/MV-SAM3D.git` unless the folder exists. The script sets the clone
   to commit `abb04b5e8af5bc33b0265bdf19937e76bbb6bcdd`.
3. The script clones `https://github.com/ByteDance-Seed/Depth-Anything-3.git` unless the folder exists. The script
   sets the clone to commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`.
4. The script prints the short commit and the date of both clones.
5. The script creates `envs/da3` with `envs/sam3d/bin/python -m venv`, unless the folder exists.
6. The script upgrades pip in `envs/da3`.
7. The script installs the DA3 clone in editable mode, with `torch==2.14.1` and `torchvision==0.29.1`. These pins are
   the versions that ran on ICE on 2026-11-08. DA3 leaves torch and torchvision open.
8. The script imports torch, numpy and `depth_anything_3`. The script prints their versions and whether CUDA is
   available.
9. The script prints `== done HH:MM:SS`. The script prints no `SETUP_OK` line.

The install in step 7 names no package index. pip therefore takes torch from its default index. The README states that
this torch is the cu130 build.

The script does not install MV-SAM3D as a package. The stage `sam3d` passes `--mv-root $G/MV-SAM3D` and
`--sam3d-root $G/sam-3d-objects`. The stage `da3` passes `--da3-root $G/Depth-Anything-3`.

### setup/sam3seg.sh

`setup/sam3seg.sh` builds `envs/sam3seg` for the SAM 3 masks through Hugging Face transformers 5.20.0. The script takes
a few minutes. The masks use transformers and not Meta's own `sam3` package. README note 2 gives the reason: that
package needs a GPU to build the model, and it does not declare all its dependencies.

1. The script creates `envs/sam3seg` with micromamba from conda-forge, with `python=3.12` and `pip`, unless the folder
   exists.
2. The script installs `torch==2.14.1` and `torchvision==0.29.1` from `https://download.pytorch.org/whl/cu130`.
3. The script installs `transformers==5.20.0`, `scipy==1.18.1` and `pillow==12.3.0`.
4. The script imports torch, transformers, scipy and PIL, and `Sam3Model` and `Sam3Processor` from transformers. The
   script prints the versions and then `SETUP_OK`.

The cu130 build of torch needs an NVIDIA driver for CUDA 13.0 (R580 or newer) at run time.

### setup/vomp11.sh

`setup/vomp11.sh` builds `envs/vomp11` with VoMP v1.1 at commit 641a22d. The environment has Python 3.11, torch 2.4.0
with CUDA 12.1 and the `bpy` 4.2.0 pip module. The script follows VoMP's `install_env.sh` with `CUDA_VERSION=12.1`.
The script leaves out three parts of that file.

| Part left out | Reason |
|---|---|
| the `sudo apt` steps | they install the X and GL libraries, which the machine must have already (the Dockerfile installs them) |
| diff-gaussian-rasterization | only the splat path of VoMP needs it |
| torch-tensorrt | only the `use_trt` option of VoMP needs it |

The script runs these steps.

1. The script calls `cuda_arch`.
2. The script clones `https://github.com/nv-tlabs/VoMP.git` unless the folder exists. The script sets the clone to
   commit `641a22d958054b8f4644aaddd4b1cba2a0d45491`.
3. The script creates `envs/vomp11` from conda-forge unless the folder exists. The environment gets `python=3.11`,
   `cuda-compiler=12.1.1`, `cuda-libraries-dev=12.1.1`, `cuda-cudart-dev=12.1.105` and `cuda-nvcc=12.1.105`.
4. The script activates the environment. The script exports `CUDA_HOME=$CONDA_PREFIX`, `FORCE_CUDA=1` and `MAX_JOBS`.
5. In the clone, the script installs torch 2.4.0, torchvision 0.19.0 and xformers 0.0.27.post2 from the cu121 index of
   PyTorch.
6. The script installs the flash-attn 2.5.9.post1 wheel for CUDA 12.2, torch 2.4 and Python 3.11 from the release page
   of flash-attention, without build isolation.
7. The script installs `spconv-cu121==2.3.8`. VoMP's `install_env.sh` asks for `spconv-cu120==2.3.8`, but
   `spconv-cu120` stops at 2.3.6 on the Python Package Index (PyPI).
8. The script installs `kaolin==0.18.0` from NVIDIA's wheel page for torch 2.4.0 and CUDA 12.1.
9. The script installs `requirements_inference.txt` and the extension `extensions/vox2seq/`, both without build
   isolation.
10. The script installs the VoMP clone in editable mode.
11. The script calls `check_imports` on torch, torchvision, xformers, flash_attn, `spconv.pytorch`, kaolin, gsplat,
    igl, bpy, vox2seq and `vomp.inference`.
12. The script prints the versions of torch, CUDA, bpy and kaolin, and the GPU name or `no GPU`. The script asserts
    that the torch version starts with `2.4.0`. This step needs no GPU, because a docker build has none.
13. The script prints `SETUP_OK`.

On a Slurm cluster, the script header starts the build as a job step from the login node, in the repository:

```bash
nohup setsid srun --jobid=<job> --overlap --ntasks=1 \
  bash setup/vomp11.sh > output.log 2>&1 &
```

### setup/mujoco.sh

`setup/mujoco.sh` builds `envs/mujoco`, the Python of the `mjcf`, `usd` and `urdf` stages. The recipe comes from a
`pip freeze` of `envs/mujoco` on ICE on 2026-11-01. The recipe first ran as a script on 2026-11-08. MuJoCo moved from
3.16.0 to 4.0.0 on 2026-11-11.

1. The script creates `envs/mujoco` with micromamba from conda-forge, with `python=3.11` and `pip`, unless the folder
   exists.
2. The script installs the pinned packages of the table.
3. The script imports coacd, mujoco, numpy, PIL, `pxr`, scipy and trimesh, and it prints their versions.
4. The script builds a test model in MuJoCo with a floor plane and a free box. The box has a half size of 0.05 m and
   a mass of 0.5 kg, and it starts at a height of 0.2 m.
5. The script runs 1500 simulation steps. The script asserts that no warning counter is above zero. The script then
   asserts that the box height lies within 2e-3 m of 0.05 m, which means that the box rests on the floor.
6. The script prints `free body: settles on the floor` and then `SETUP_OK`.

| Package | Version | Note |
|---|---|---|
| mujoco | 4.0.0 | pins mujoco-core and mujoco-studio 4.0.0 |
| coacd | 1.0.14 | convex decomposition of collision shapes |
| trimesh | 5.1.1 | mesh handling |
| usd-core | 26.8 | the `pxr` module for USD |
| numpy | 2.4.6 | arrays |
| scipy | 1.17.1 | numerical routines |
| pillow | 12.3.0 | trimesh needs it to read the textures of a binary GL Transmission Format (GLB) file |

The script pins the packages that HARPOR imports, and pillow. pip picks their dependencies, such as glfw and PyOpenGL
for `mujoco.viewer`. A failed assertion prints `the settling box warns` or the height of the box. README note 6 adds
that `envs/mujoco` has no pytest.

### setup/agent.sh and the agent's image

`setup/agent.sh` builds the agent's Apptainer image, `sif/harpor-agent.sif` under `G`. The image is a Singularity
Image Format (SIF) file with Node.js, the Codex CLI and Blender. A machine that runs HARPOR without the docker image
needs the image for the agent and for the 360 video. The docker image holds these tools itself and skips this script.

1. The script finds the repository one level above `setup/` and sources `setup/common.sh`.
2. The script stops unless an `apptainer` command exists. The message is
   `no apptainer on this machine: install it, or use the docker image`.
3. The script creates `sif/`.
4. The script sets `APPTAINER_TMPDIR` to `TMPDIR`, or to `/tmp`, unless the variable is set. `APPTAINER_CACHEDIR`
   defaults to `$APPTAINER_TMPDIR/apptainer_cache`.
5. When `sif/harpor-agent.sif` exists and is not empty, the script prints that the user deletes the file to build it
   again. Otherwise the script runs `apptainer build --fakeroot sif/harpor-agent.sif containers/harpor-agent.def`.
6. The script runs `node --version`, `codex --version` and the first line of `blender --version` inside the image,
   with `apptainer exec --containall`.
7. The script prints `SETUP_OK`.

`--fakeroot` needs subuid and subgid entries for the user. Where those entries are missing, the user runs the build
with sudo. README note 5 records that ICE permits unprivileged `--fakeroot` builds, tested on 2026-10-14.

`containers/harpor-agent.def` defines the image. The image starts from the docker image `ubuntu:24.04`. The `%post`
section installs these parts.

- The section installs ca-certificates, curl, xz-utils, git and python3 with apt.
- The section installs the X and GL libraries libx11-6, libxi6, libxxf86vm1, libxfixes3, libxrender1, libgl1,
  libegl1, libxkbcommon0, libsm6, libice6, libwayland-client0, libdecor-0-0 and libvulkan1 with apt.
- Node.js 24.21.0 goes to `/opt/node-v24.21.0-linux-x64`, with the link `/opt/node`.
- The Codex CLI `@openai/codex@0.171.0` goes to the npm prefix `/opt/codex`.
- Blender 5.2.2 goes to `/opt/blender-5.2.2-linux-x64`, with the link `/opt/blender`.

The `%environment` section puts `/opt/codex/bin`, `/opt/node/bin` and `/opt/blender` first on `PATH`. The `%test`
section prints the versions of Node.js, the Codex CLI and Blender. The `%test` section also fails when
`ldd /opt/blender/blender` reports a library as `not found`.

The image needs Codex CLI 0.171.0 or newer. README note 5 gives the reason: 0.171.0 is the first release with
GPT-6.2-Astra in its model catalog.

The agent's containers run with `--nv`, so that Blender renders with Cycles and OptiX on the GPU. ICE's
`apptainer.conf` binds `/scratch` and `/storage` into every container. For this reason, every HARPOR container runs
with `--containall` and `--no-mount bind-paths`. The second flag turns off every bind path of `apptainer.conf`, which
keeps the rest of scratch out of the agent's reach. Only the Codex container binds `/etc/resolv.conf` and `/etc/hosts`,
read-only, because only that container needs the network. README note 5 adds that the container clock reads
Coordinated Universal Time (UTC).

README note 5 gives a manual test of the image on ICE. The first command must show that `/storage` and `/scratch` do
not exist inside. The second command must save a frame that Blender renders with OptiX. The README records that both
tests passed on ICE.

```bash
AG="apptainer exec --nv --containall --no-mount bind-paths $G/sif/harpor-agent.sif"
$AG bash -c 'ls /storage /scratch 2>&1 | head -2; nvidia-smi -L'
$AG bash -c 'cd /tmp && blender -b --factory-startup -E CYCLES -o /tmp/smoke_#### -f 1 \
  -- --cycles-device OPTIX 2>&1 | grep -iE "optix|saved|error" | head -5'
```

For a hand-run Codex session, README note 5 asks for the key file `~/.config/harpor/openai.env`. The file holds one
line, `OPENAI_API_KEY=...`, and has mode 0600. Apptainer reads the file with `--env-file`, so the value must not
contain spaces or quotes. A long session starts with `nohup setsid srun ...` on the login node. A dropped SSH
connection then does not stop the session.

The docker image installs the same Node.js, Codex CLI and Blender versions, and a test compares the download URLs. The
SIF also installs `python3` from apt, and the helper wrappers in `harpor/agent/bin` start `python3`. The Dockerfile
installs no apt package `python3`.

### setup/weights.sh

`setup/weights.sh` downloads the model weights after the environments exist. Each download runs with the Python of the
environment that later loads the weights.

| Model | Hugging Face repository | Destination under `G` | Size |
|---|---|---|---|
| SAM 3D Objects | `facebook/sam-3d-objects` (gated) | `sam-3d-objects/checkpoints/hf/` | 13.2 GB (README note 3) |
| SAM 3 | `facebook/sam3` (gated) | the Hugging Face cache in `$HF_HOME` | not given |
| DA3 | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | the Hugging Face cache in `$HF_HOME` | not given |
| VoMP v1.1 | `nvidia/PhysicalAI-Simulation-VoMP-Model`, files `vomp_1_1/*` | `VoMP/weights/vomp_1_1/` | not given |

The four downloads come to about 30 GB. MoGe and DINOv2 are not in the script. SAM 3D Objects downloads them into the
caches on its first run. The dependency table of the README names the MoGe repository `Ruicheng/moge-vitl`.

The script runs these steps.

1. The script stops unless `envs/sam3d`, `envs/sam3seg`, `envs/da3` and `envs/vomp11` each have an executable
   `bin/python`. The message is `no $G/envs/E: build the envs first (setup/install.sh)`.
2. The script stops unless `HF_TOKEN` is set or a token file is not empty. The token file is `HF_TOKEN_PATH`, by
   default `$HF_HOME/token`. The message asks for a Read token with access to `facebook/sam3` and
   `facebook/sam-3d-objects`.
3. When `$HF_HOME/token` is missing or empty, the script writes the token there under `umask 077`. The file then has
   mode 0600. The script writes `HF_TOKEN` without a newline, or else the content of `HF_TOKEN_PATH`. An existing token
   file stays as it is, also when `HF_TOKEN` holds another token.
4. For SAM 3D Objects, the script tests `sam-3d-objects/checkpoints/hf/pipeline.yaml`. When that file is missing or
   empty, the script calls `snapshot_download` with four workers into `checkpoints/hf-download`. The script then
   replaces `checkpoints/hf` with `checkpoints/hf-download/checkpoints` and removes `hf-download`. The script lists
   `pipeline.yaml`, and the listing stops the script when the file is missing.
5. For SAM 3, the script calls `snapshot_download('facebook/sam3')` with the Python of `envs/sam3seg`. The script
   prints the cache path.
6. For DA3, the script calls `snapshot_download('depth-anything/DA3NESTED-GIANT-LARGE-1.1')` with the Python of
   `envs/da3`.
7. For VoMP, the script creates `VoMP/weights`. In the VoMP clone, the script calls `snapshot_download` with
   `allow_patterns=['vomp_1_1/*']` and `local_dir='weights'`. The script lists `VoMP/weights/vomp_1_1/inference.json`.
8. The script prints `WEIGHTS_OK`.

The script header says that each download skips files that exist. The script itself tests only the SAM 3D file of
step 4. The SAM 3, DA3 and VoMP steps call `snapshot_download` on every run.

The script comments give the reason for the token file. The stages load the gated models from the cache, and each
load still asks the hub with the token. `hf auth login` keeps a token in the same file. In the docker image,
`sam-3d-objects/checkpoints`, `VoMP/weights` and `.cache` are links into the data folder. The weights therefore land in
the data folder and not in the image.

## The docker image

### What containers/Dockerfile builds

`containers/Dockerfile` packs HARPOR into one image. The image holds the six environments, Blender, Node.js, the Codex
CLI and the docker CLI. The docker CLI starts the sibling containers of the agent and of Blender. The weights, the
caches and the jobs stay out of the image. They live in the data folder, which `containers/harpor-docker` mounts at
`/data`.

The user builds the image from the repository root on a Linux x86_64 machine:

```bash
docker build -f containers/Dockerfile -t harpor:0.1 .
```

| Build argument | Default | Meaning |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `8.0;8.6;8.9;9.0` | the GPUs of the CUDA extensions: Ampere (8.0, 8.6), Ada (8.9) and Hopper (9.0) |
| `MAX_JOBS` | 16 | parallel compile jobs |
| `HARPOR_IMAGE` | `harpor:0.1` | the tag that the image gives its sibling containers |

A build with another tag passes `--build-arg HARPOR_IMAGE=...`. `containers/harpor-docker` also passes the image name
at run time. The Dockerfile runs these steps in order.

1. The build starts from `ubuntu:22.04`.
2. The build installs ca-certificates, curl, git, bzip2, xz-utils and procps with apt. The build also installs the X
   and GL libraries of `harpor-agent.def` and of VoMP's `install_env.sh`, with libglib2.0-0 and libgomp1. The build
   removes the apt lists afterwards.
3. The build sets `HARPOR_ROOT=/opt/harpor` and copies only `setup/` to `/opt/harpor/code/setup/`. A change to the
   code then does not build the environments again.
4. The build runs `setup/install.sh` with `HARPOR_SKIP_AGENT=1`, `HARPOR_SKIP_WEIGHTS=1`, `TORCH_CUDA_ARCH_LIST` and
   `MAX_JOBS`. The build then removes `/opt/harpor/.cache` and `/opt/harpor/micromamba/pkgs`, to keep the image small.
5. The build installs Node.js 24.21.0 in `/opt/node`, the Codex CLI 0.171.0 in `/opt/codex` and Blender 5.2.2 in
   `/opt/blender`. These are the versions of `harpor-agent.def`. The build also installs the static docker CLI 27.5.1
   as `/usr/local/bin/docker`.
6. The build makes the links of the first table below.
7. The build copies the whole repository to `/opt/harpor/code`. `.dockerignore` keeps large and private files out.
8. The build sets the run-time variables of the second table below.
9. The working folder is `/opt/harpor/code`. The entry point is `containers/entrypoint.sh`, and the default command is
   `serve`.

| Link in the image | Target | Content |
|---|---|---|
| `/opt/harpor/.cache` | `/data/cache` | the Hugging Face cache and token, the torch caches, the nvdiffrast build |
| `/opt/harpor/sam-3d-objects/checkpoints` | `/data/weights/sam-3d-objects` | the SAM 3D Objects weights |
| `/opt/harpor/VoMP/weights` | `/data/weights/vomp` | the VoMP weights |
| `/opt/harpor/webapp_runs` | `/data/runs` | the jobs |
| `/opt/harpor-agent/bin` | `/opt/harpor/code/harpor/agent/bin` | the helper client of the agent |

The last link points inside the image. Apptainer binds the helper client at `/opt/harpor-agent/bin`, and the link
gives the docker sibling containers the same path.

| Variable | Value | Meaning |
|---|---|---|
| `HARPOR_ROOT` | `/opt/harpor` | the root `G` |
| `HARPOR_DATA` | `/data` | the data folder inside the container |
| `WEBAPP_RUNS` | `/data/runs` | the job folders |
| `TMPDIR` | `/data/tmp` | temporary files, also the socket folders of the tool server |
| `HOME` | `/data/home` | the home folder, with `.config/harpor` |
| `HARPOR_SANDBOX` | `docker:harpor:0.1`, from `HARPOR_IMAGE` | the agent's sandbox: sibling containers of this image |
| `NVIDIA_VISIBLE_DEVICES` | `all` | every GPU, for the NVIDIA Container Toolkit |
| `NVIDIA_DRIVER_CAPABILITIES` | `all` | every driver capability |
| `PATH` | `/opt/codex/bin`, `/opt/node/bin` and `/opt/blender` before the default | the agent's tools |

### The data folder

The **data folder** is a folder on the host that holds everything that changes. `containers/harpor-docker` takes the
folder from `HARPOR_DATA`, by default `~/harpor-data`, and mounts it at `/data`. `containers/entrypoint.sh` creates the
subfolders at every start. The image holds no weights and no jobs.

```
$HARPOR_DATA/                    by default ~/harpor-data, /data in the container
  cache/                         /opt/harpor/.cache
    huggingface/token            the Hugging Face token, mode 0600
  weights/sam-3d-objects/        /opt/harpor/sam-3d-objects/checkpoints
  weights/vomp/                  /opt/harpor/VoMP/weights
  runs/                          WEBAPP_RUNS: one folder per job
  tmp/                           TMPDIR: the socket folders of the tool server
  home/                          HOME
    .config/harpor/              webapp.json, openai.env, anthropic.env
```

The key files of the terminal command live in `home/.config/harpor/` of the data folder, because `HOME` is
`/data/home` in the container. The README adds that the `weights` command keeps the Hugging Face token in
`cache/huggingface/token`, because the pipeline needs the token to load the gated models.

### containers/harpor-docker

`containers/harpor-docker` runs the image on a Linux machine with docker, the NVIDIA Container Toolkit and an NVIDIA
GPU from Ampere to Hopper. The script reads three settings from the environment.

| Setting | Default | Meaning |
|---|---|---|
| `HARPOR_IMAGE` | `harpor:0.1` | the image |
| `HARPOR_DATA` | `~/harpor-data` | the data folder on the host |
| `HF_TOKEN` | none | a Hugging Face Read token with access to `facebook/sam3` and `facebook/sam-3d-objects`, for `weights` only |

The script runs these steps for every command.

1. The script creates the data folder and resolves the folder to its physical path with `pwd -P`.
2. The script stops unless `/var/run/docker.sock` is a socket. The message is
   `no /var/run/docker.sock: is docker running on this machine?`.
3. The script takes the command from the first argument, by default `serve`.
4. The script builds the base options of `docker run` (see the table below).
5. The script adds `-it` when both standard input and standard output are terminals.
6. The script adds `-e HF_TOKEN` when `HF_TOKEN` is set. The option names the variable only, so the token stays off the
   command line.
7. The script adds the options of the command and runs `exec docker run OPTIONS IMAGE COMMAND ARGS`.

| Option | Effect |
|---|---|
| `--rm` | docker removes the container when it ends |
| `--init` | an init process runs as the first process of the container |
| `--gpus all` | the container sees every GPU |
| `--shm-size 16g` | the container gets 16 GB of shared memory |
| `--user UID:GID` | the container runs as the caller, so the data folder stays the caller's |
| `--group-add GID` | the group of the docker socket, so the caller can use the socket inside |
| `-v /var/run/docker.sock:/var/run/docker.sock` | the docker socket, for the sibling containers |
| `-v DATA:/data` | the data folder |
| `-e HARPOR_HOST_DATA=DATA` | the host path of the data folder |
| `-e HARPOR_SANDBOX=docker:IMAGE` | the sandbox name for the stages |

The script header states the cost of the socket: the container gets the same power over docker that the caller has.
The agent and Blender run in sibling containers of the same image, and they need the socket.

| Command | Arguments | What it does |
|---|---|---|
| `check` | none | tests the GPU, docker and the agent's sandbox |
| `weights` | `HF_TOKEN` in the environment | downloads the weights into the data folder, about 30 GB |
| `serve` | `[PORT [SERVER ARGS]]`, PORT by default 8765 | starts the web app at `http://localhost:PORT` |
| `run` | `INPUT ARGS`, or `--resume ID ARGS` | runs one job from the terminal |
| `bash` | none | opens a shell in the container |
| any other command | its own arguments | runs that command in the container |

The `serve` command has four rules.

- The port must consist of digits. Another value stops the script with `PORT must be a number` and exit code 2.
- The script publishes the container's port 8765 on `127.0.0.1:PORT` of the host only.
- The script prints `open the URL with ?token= that the server prints, with port PORT` to standard error.
- Arguments after PORT go to the server. A call with server arguments must therefore name PORT first.

The `run` command has four rules.

- When the first argument is an existing file, the script mounts the folder of the file read-only at `/input`. The
  argument becomes `/input/<file name>`.
- A call such as `--resume ID` has no input file. The script passes such arguments as they are.
- The container sees only the data folder, the docker socket and `/input`. A host path elsewhere on the command line,
  such as a `--key-file` outside the data folder, does not exist in the container.
- The default key files are `~/.config/harpor/openai.env` and `anthropic.env` of the container's home. On the host,
  these files lie in `$HARPOR_DATA/home/.config/harpor/`.

The README gives the first use of the docker route:

```bash
containers/harpor-docker check
HF_TOKEN=hf_... containers/harpor-docker weights
containers/harpor-docker serve
containers/harpor-docker run cup.mp4 --prompt mug --agent opus
```

The app listens on localhost only. From another computer, the user forwards the port with
`ssh -L 8765:localhost:8765 <gpu machine>`. The server inside the container prints its own forward line, with the
host name of the container and the words `<login node>`. The reason is that the entry point starts the server with
`--host 0.0.0.0`. The header of `harpor-docker` gives the forward for docker: `ssh -L PORT:localhost:PORT`.

### containers/entrypoint.sh

`containers/entrypoint.sh` is the entry point of the image. The script sets `G=$HARPOR_ROOT`. The script creates the
six subfolders of the data folder: `cache`, `weights/sam-3d-objects`, `weights/vomp`, `runs`, `tmp` and `home`. These
folders are the targets of the image's links, and `home` is `HOME`. The script then changes to `/opt/harpor/code` and
runs the command of its first argument.

| Command | What runs |
|---|---|
| `serve [ARGS]`, the default | `envs/web/bin/python -m harpor.webapp --host 0.0.0.0 --port 8765 ARGS` |
| `run ARGS` | `envs/web/bin/python -m harpor.webapp.run ARGS` |
| `weights` | `bash setup/weights.sh` |
| `check` | the function `check` below |
| any other command | the command itself, for example `bash` |

The function `check` runs five steps.

1. Under the heading `== GPU`, the function runs `nvidia-smi -L`.
2. Under the heading `== docker`, the function prints the versions of the docker client and the docker daemon.
3. The function stops unless `HARPOR_HOST_DATA` is set. The message is
   `HARPOR_HOST_DATA is not set: start the image with containers/harpor-docker`.
4. The function builds a sandbox command with `controller.container`, the same builder as the agent's Blender. The
   command uses `HARPOR_SANDBOX`, no binds and no network. The Python of `envs/sam3d` builds the command.
5. The function runs the command, which starts a probe in a sibling container.

The probe prints the first line of `ls /data`, the GPU list, and the address of `example.com` or `no network`. The
probe then renders one test frame with Blender, Cycles and OptiX. The probe keeps up to five lines of that render that
contain `optix`, `saved` or `error`. The heading of the step names the expected result: a sibling container with the
GPU, no network and no data folder. The function prints the lines and does not judge them.

### The agent's sandbox in docker

Every container of the agent stage comes from one function, `controller.container`. These containers are the Codex
CLI, the Claude shell and the Blender runs of the helpers, of the 360 video and of the parts split. The sandbox
argument (`--sif` of the stages) names an Apptainer SIF, `$G/sif/harpor-agent.sif`, or `docker:IMAGE`. In docker,
HARPOR starts each sandbox as a sibling container of its own image, through `harpor/agent/docker_guard.py`. The guard
removes a container whose `docker run` was killed. The chapter "Stage B: the agent session" describes the containers,
their binds and the guard.

Two rules of the sibling containers concern the data folder.

- The docker daemon reads bind paths on the host. Inside HARPOR's container, a path under `HARPOR_DATA` maps to the
  same path under `HARPOR_HOST_DATA`. A path of the repository needs no bind, because the sibling runs the same image.
  Any other path raises a `ValueError` with the words `only HARPOR_DATA (...) is shared with the host`.
- `TMPDIR` lies in the data folder. The socket folder of the tool server is therefore visible to the siblings too.

Outside a container, where `HARPOR_HOST_DATA` is not set, every path binds as it is. This case applies when HARPOR
runs directly on the host and only the sandbox uses docker.

### Status of the docker route

The README marks three parts of the docker route as not tested. These parts are the docker build itself, the GPU
inside a docker container and the docker sandbox outside `tests/test_docker_sandbox.py`. The sandbox tests use a fake
docker command. The README records that a fresh `setup/install.sh` on an ICE L40S node passed every step in 34
minutes. That install used the folder layout of the docker image and then ran a rigid job end to end.

## Starting the web app

### On one GPU machine

Without docker, the user builds the environments and starts the server from the repository folder. The README gives
these commands:

```bash
HF_TOKEN=hf_... bash setup/install.sh
~/harpor/envs/web/bin/python -m harpor.webapp     # in the repository folder
```

`harpor/webapp/__main__.py` imports `main` from `harpor.webapp.server` and calls it. The command
`python -m harpor.webapp` therefore runs the server.

| Flag | Default | Meaning |
|---|---|---|
| `--runs DIR` | `WEBAPP_RUNS`, else `$G/webapp_runs` | the folder of the job folders |
| `--host` | `127.0.0.1` | the address to listen on |
| `--port` | 0 | the port, where 0 takes a free port |
| `--demos DIR` | `WEBAPP_DEMOS`, else none | a demos folder for `/demos.html` |

The server runs six steps at its start.

1. The server binds its socket first, so that the server knows the port also for `--port 0`. A bind error stops the
   server with `cannot listen on HOST:PORT: ...`.
2. The server takes the fully qualified host name as the node. The server makes the login token with
   `secrets.token_urlsafe(32)`.
3. The server builds the app. An error in the demos folder stops the server with `the demos folder: ...`.
4. The server writes `~/.config/harpor/webapp.json` with mode 0600. The file holds `node`, `port`, `token`,
   `url_path`, `slurm_job` and `slurm_node`. The last two come from `SLURM_JOB_ID` and `SLURMD_NODENAME`.
5. The server prints its node, port and runs folder, the path of `webapp.json` and the local URL with `?token=`. The
   server also prints a forward line for another computer.
6. The server serves the app with one uvicorn worker.

The forward line depends on the host. With `--host 127.0.0.1`, the line is
`ssh -L PORT:127.0.0.1:PORT <this machine>`. With another host, the line is `ssh -L PORT:NODE:PORT <login node>`. When
the server stops, the server deletes `webapp.json` if the file still holds its token. The server also shuts down the runner and its stage
processes. The chapter "The web app server, the job runner and the command line" describes the routes and the runner.

### On a Slurm cluster

On a Slurm cluster without docker, such as ICE, the server runs inside a GPU job. Two scripts start the server and
open it on the user's laptop. `harpor/webapp/open_slurm.sh` runs on the laptop. `harpor/webapp/start_slurm.sh` runs on
the login node.

#### Settings

| Setting | Where | Default | Meaning |
|---|---|---|---|
| `HARPOR_SSH_HOST` | laptop | required | `user@login-node` of the cluster |
| `HARPOR_REMOTE_CODE` | laptop | required | the repository on the login node, in quotes when it holds `~`, so that the login node expands it |
| `HARPOR_SSH_SOCKET` | laptop | `~/.ssh/cm-harpor` | the ControlMaster socket |
| `HARPOR_ROOT` | the login profile on the cluster | `~/harpor` | the root with the environments |
| `JOBID` | command line | required | a running Slurm job with a GPU |
| `LOCAL_PORT` | command line of `open_slurm.sh` | 8765 | the port on the laptop |

The user exports the three laptop settings once in the shell profile. A **ControlMaster** is an SSH master connection
that later `ssh` commands reuse through a socket file, without a new login. The user opens the master first with
`ssh -M -S SOCKET HOST` and keeps it open. The user then starts a GPU job and runs this command:

```bash
bash harpor/webapp/open_slurm.sh JOBID [LOCAL_PORT]
```

#### What open_slurm.sh does

1. The script tests that `JOBID` and `LOCAL_PORT` are numbers. Otherwise the script stops with
   `JOBID and LOCAL_PORT must be numbers` and exit code 2.
2. The script tests the master with `ssh -S SOCKET -O check HOST`. Without a master, the script stops with
   `no ControlMaster on SOCKET; log in to the cluster first (ssh -M -S SOCKET HOST)`.
3. The script runs `bash $HARPOR_REMOTE_CODE/harpor/webapp/start_slurm.sh JOBID` on the login node, over the socket.
4. The script reads the lines `NODE=`, `PORT=` and `TOKEN=` from that output. When one is missing, the script stops
   with `start_slurm.sh gave no NODE, PORT and TOKEN`.
5. The script forms the new forward `LOCAL_PORT:NODE:PORT`. The script reads the last forward of this local port from
   `~/.config/harpor/webapp_forward_<LOCAL_PORT>`. When that forward differs, the script cancels it with
   `ssh -S SOCKET -O cancel -L OLD HOST`.
6. The script adds the new forward with `ssh -S SOCKET -O forward -L NEW HOST`. On failure, the script asks whether
   the local port is taken and suggests `lsof -nP -iTCP:LOCAL_PORT -sTCP:LISTEN`.
7. The script creates `~/.config/harpor` with mode 0700 when the folder is missing. The script writes the new forward
   into the state file.
8. The script opens `http://localhost:LOCAL_PORT/?token=TOKEN` with `xdg-open`, or with `open` where `xdg-open` is
   missing.

`open_slurm.sh` passes no port to `start_slurm.sh`, so the server takes a free port. The forward lasts as long as the
ControlMaster.

#### What start_slurm.sh does

`start_slurm.sh` takes `JOBID` and an optional `PORT`, by default 0. The script reads `G` from `HARPOR_ROOT`, or uses
`~/harpor`. The repository is the folder two levels above the script. The server's Python is `$G/envs/web/bin/python`,
and the log is `$G/webapp_runs/server.log`.

1. The script sets `umask 077`. The comment gives the reason: `server.log` and `webapp.json` hold the login token, and
   the job folders stay private.
2. The script tests that `JOBID` and `PORT` are numbers. Otherwise the script stops with exit code 2.
3. The script stops unless the server's Python is executable. The message asks the user to build the environments
   with `setup/install.sh`, or with `setup/web.sh` for this one.
4. The script asks `squeue -h -j JOBID -o '%T %N'` for the state and the nodes of the job. The script stops unless the
   state starts with `RUNNING`.
5. The script expands the node list with `scontrol show hostnames`, one name per line. A job on several nodes has a
   list such as `atl1-1-[02-03]`. When `scontrol` fails, the script keeps the list as it is.
6. The script applies the reuse rule (see below). A server that passes the rule stays, and the script goes to step 10.
7. Otherwise the script creates `$G/webapp_runs` and deletes `webapp.json`. The script then starts the server as a job
   step with the command below the list.
8. The script waits up to 90 rounds of 2 s for a `webapp.json` of this job on one of its nodes. When the launcher ends
   first, the script prints `the server did not start:` and the last 20 lines of the log, and stops. After 180 s
   without the file, the script prints the last 20 lines of the log and stops.
9. The script waits up to 30 rounds of 1 s for the server to answer. A server without an answer gives a warning, and
   the script goes on.
10. The script prints `forward: ssh -L 8765:NODE:PORT <login node>` and the login URL to standard error.
11. The script prints `NODE=`, `PORT=` and `TOKEN=` lines to standard output, for `open_slurm.sh`.

The command of step 7 is:

```bash
nohup setsid -w srun --jobid="$JOB" --overlap --ntasks=1 \
  bash -lc "module purge 2>/dev/null; cd $CODE && HARPOR_ROOT=$G \
    exec $PY -m harpor.webapp --host 0.0.0.0 --port $PORT" \
  > "$LOG" 2>&1 < /dev/null &
```

The parts of the server command have these reasons.

| Part | Reason |
|---|---|
| `srun --overlap` | the server runs as a job step on the compute node, and the stages that it starts share the job's GPU |
| `bash -l` | the `module` command exists in a login shell, and `module purge` clears what the login profile loaded |
| `setsid -w` | the launcher's process ID stays alive as long as `srun` runs, also when `setsid` forks |
| `HARPOR_ROOT=$G` | the server gets the script's root by name, because `open_slurm.sh` runs the script without the login profile |
| `--host 0.0.0.0` | the login node can reach the server |
| `--port 0` by default | the server takes a free port |

#### The reuse rule

`start_slurm.sh` reuses a server from an earlier start only under three conditions. `webapp.json` must name the job
`JOBID` in `slurm_job`. `webapp.json` must name one of the job's nodes in `slurm_node`. The server at `node` and `port`
must still answer.

The answer test sends `GET http://NODE:PORT/api/jobs` with `curl` and a limit of 5 s. The server counts as alive when
the answer is HTTP 401, because the token gate refuses a request without the cookie. A `webapp.json` from another job
does not count. The server deletes `webapp.json` when it stops, but a killed server leaves the file behind. The script
reads the token from the file with the server's Python, so the token stays off the command line.

#### The token and the login cookie

The login token is 32 random bytes from `secrets.token_urlsafe(32)`, written as 43 URL-safe characters. The token
appears in four places: `webapp.json`, the server's output in `server.log`, the output of `start_slurm.sh` and the URL
that `open_slurm.sh` opens.

A request `GET /?token=T` with the right token sets the cookie `harpor_webapp` and redirects to `/` with status 303.
The cookie is HttpOnly and SameSite=Strict. The redirect removes the token from the address bar. The server compares
tokens with `secrets.compare_digest`.

Every other request needs the cookie. The help page `/help.html` and its stylesheet `/static/style.css` pass without
the cookie, because they hold no job data. A request without the cookie gets status 401 and the text
`open the URL with ?token= that the server printed`.

#### The SSH tunnel

The forward carries the browser's traffic from `localhost:LOCAL_PORT` on the laptop through the ControlMaster
connection to the login node. The login node then connects to `NODE:PORT` on the compute node. The last hop is plain
HTTP inside the cluster. The API key that the browser sends therefore travels unencrypted between the login node and
the compute node.

### Copying the code to a cluster

README note 3 copies the code from the laptop to ICE with rsync. A machine that clones the repository does not need
this step.

```bash
rsync -a --exclude .git --filter=':- .gitignore' ./ \
  <user>@<login node>:scratch/gator/HARPOR/
```

The filter skips what `.gitignore` names: caches, `results/`, `site/` and the media files. A sync of a changed tree
adds `--delete`, three excludes and a backup:

```
--delete --exclude .claude --exclude paper --exclude docs/figures
--backup --backup-dir=<a folder outside HARPOR>
```

The excludes keep the worktrees off ICE and keep two folders that exist only there. The backup keeps every file that
`--delete` removes or that the copy replaces.

### Limits on ICE

README note 6 lists the limits of ICE that matter. Scratch holds 300 GB and 1 million files. The home folder holds
30 GB. A GPU session lasts at most 16 hours. Scratch has no backup. ICE deletes files that nobody touched for 120 days
at the end of the semester.

## Security rules of a deployment

- The server listens on `127.0.0.1` by default. `start_slurm.sh` passes `--host 0.0.0.0`, so that the login node can
  reach the server. The docker entry point also passes `0.0.0.0`, and `harpor-docker` publishes the port on the
  host's `127.0.0.1` only.
- The server port on a compute node is open to the cluster's other users. In docker, the agent's Codex container shares
  the docker network. For these reasons, every request needs the login cookie, except the help page and its
  stylesheet.
- `webapp.json` has mode 0600 in `~/.config/harpor`. The server creates that folder with mode 0700 when the folder is
  missing. `start_slurm.sh` sets `umask 077`, because `server.log` and `webapp.json` hold the token.
- The API key lives only in the server's memory. For the stages that take the key, the runner writes the key to a 0600
  file in a 0700 folder under `/dev/shm`. The runner deletes the file when the stage ends. The key never goes into
  `job.json`, a log or a command line.
- The runner never serves or zips a file that the controller lists in `key_found_in`. `agent_step.scrub` removes the
  key from the agent's result and from the answers of the estimate stage. The chapter "The web app server, the job
  runner and the command line" gives the details.
- The key travels unencrypted between the login node and the compute node, because the SSH tunnel ends at the login
  node.
- The terminal command reads a key file only when the file belongs to the user and has no permission bits for group or
  others. The folder of the file must meet the same rule. The chapter "Coordinate frames and shared helpers" describes
  `fileio.read_private`.
- `containers/harpor-docker` runs the container as the caller and passes `HF_TOKEN` by name only. The docker socket
  gives the container the caller's power over docker.
- `setup/weights.sh` writes the Hugging Face token with mode 0600.
- The agent's containers see only the binds of each call. Only the Codex container gets the key. Under Apptainer, only
  the Codex container binds the Domain Name System (DNS) files `/etc/resolv.conf` and `/etc/hosts`. The Apptainer
  containers run with `--containall` and `--no-mount bind-paths`.
- `.gitignore` and `.dockerignore` keep key files and private input data out of the repository and out of the image.

## Files kept out of git and out of the image

`.gitignore` groups its patterns with comments. The table lists the groups.

| Group | Patterns | Reason |
|---|---|---|
| Python and test caches | `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `*.egg-info/`, `build/`, `dist/`, `.venv/`, `venv/` | generated files |
| editors and macOS | `.DS_Store`, `.vscode/`, `.idea/` | local files |
| secrets | `*.env`, `.env.*`, `*.pem`, `*.key` | the real API keys live in `~/.config/harpor`, never in the repository |
| static gallery output | `/site/` | the build of the demo gallery |
| things under `G` on ICE | `envs/`, `sif/`, `*.sif`, `.cache/`, `weights/`, `checkpoints/`, `*.ckpt`, `*.safetensors`, `runs/`, `webapp_runs/`, `results/` | environments, the image, weights, caches, session runs and jobs |
| input data | `*.bag`, `*.mcap`, `*.db3`, `*.mp4`, `*.mov`, `*.MOV`, `*.zip`, `*.m4v`, `*.avi`, `*.mkv`, `*.webm` | bags and phone videos can be private |

`.dockerignore` limits the docker build context to the code. The file leaves out `.git`, `.claude`, `.venv`,
`.pytest_cache`, every `__pycache__`, `results`, `runs`, `webapp_runs` and `site`. The file also leaves out the bag and
video patterns of `.gitignore`, `*.zip`, `*.env`, `*.pem`, `*.key` and `.DS_Store`.

## The Python package metadata

`pyproject.toml` names the package `harpor` with version 0.0.1. The `description` key holds a one-line summary of
HARPOR. The package needs Python 3.10 or newer and declares the MIT license. The declared dependencies are numpy, scipy and trimesh, without versions. Setuptools finds the
packages that match `harpor*`. The file has no build-system table, and the setup scripts never install the package.

## Licenses and the research-only status

HARPOR's own code uses the MIT License in `LICENSE`. Third-party models and the vendored web libraries keep their own
licenses. SAM 3D Objects, MV-SAM3D and SAM 3 use the SAM License. The DA3 weights use the Creative Commons
Attribution-NonCommercial 4.0 (CC BY-NC 4.0) license. These licenses make this version of HARPOR research-only.

The dependency table of the README gives these licenses and access rules.

| Component | Source | License and access |
|---|---|---|
| SAM 3D Objects | GitHub `facebookresearch/sam-3d-objects` at f91db41, Hugging Face `facebook/sam-3d-objects` | SAM License, gated |
| MoGe | Hugging Face `Ruicheng/moge-vitl`, loaded by SAM 3D | MIT |
| nvdiffrast | GitHub `NVlabs/nvdiffrast` v0.3.3 | NVIDIA source code license |
| MV-SAM3D | GitHub `devinli123/MV-SAM3D` at abb04b5 | SAM License |
| Depth Anything 3 | GitHub `ByteDance-Seed/Depth-Anything-3`, Hugging Face `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | code Apache-2.0, weights CC BY-NC 4.0 |
| SAM 3 | Hugging Face `facebook/sam3` through transformers 5.20.0 | SAM License, gated |
| GPT-6.2-Astra | OpenAI API, model `gpt-6.2-astra` | API key |
| Codex CLI 0.171.0 | npm `@openai/codex@0.171.0` | Apache-2.0 |
| Claude Opus 5.5 | Anthropic API, model `claude-opus-5-5` | API key |
| Claude Fable 5.2 | Anthropic API, model `claude-fable-5-2` | API key, 30-day data retention |
| anthropic 1.15.0 | pip, in `envs/sam3d` and `envs/web` | MIT |
| Blender 5.2.2 | blender.org | GNU General Public License (GPL) |
| trimesh, scipy | pip | open source |
| PyAV 19.0.1 | pip | Berkeley Software Distribution (BSD) license, with FFmpeg in the wheel under the GNU Lesser General Public License (LGPL) |
| rosbags 0.11.8, FastAPI 0.143.2, uvicorn 0.54.0 | pip | Apache-2.0, MIT, BSD |
| model-viewer 4.4.0 | a vendored copy | Apache-2.0 |

The README's dependency table has no rows for VoMP, MuJoCo, CoACD, usd-core, transformers or torch. The agent's
refinement prompt comes from the GATOR paper under the Creative Commons Attribution 4.0 license. The chapter "Stage B:
the agent session" describes that prompt.

## The test suite

### Running the tests

The tests need no GPU. The tests run whole jobs with stand-in stages from `tests/fake_steps.py`. The README gives this
setup:

```bash
python3.12 -m venv .venv
.venv/bin/pip install pytest pytest-xdist fastapi uvicorn httpx numpy scipy pillow av \
  rosbags pyyaml trimesh "anthropic==1.15.0"
.venv/bin/python -m pytest -q tests
```

The pytest settings live in `pyproject.toml`.

| Setting | Value | Effect |
|---|---|---|
| `testpaths` | `["tests"]` | pytest collects tests from `tests/` |
| `pythonpath` | `["."]` | the repository root is on `sys.path`, so `import harpor` works |
| `addopts` | `-n auto --dist loadgroup` | pytest-xdist runs one worker per CPU, and each xdist group stays on one worker |

The default options need pytest-xdist, because `-n` is an option of pytest-xdist. The option `-n 0` runs the tests
serially. The suite has 43 test files with about 940 test functions before parametrization. The folder `tests/` has no
`__init__.py`, and pytest puts the folder on `sys.path`. The test files therefore import `fake_steps` and
`lidar_fixture` as top-level modules.

### Parallel workers and xdist groups

`--dist loadgroup` spreads the tests over the workers by load. Tests with the same `xdist_group` mark stay on one
worker. Three files mark all their tests with a group, so that their module fixtures run once and not once per worker.

| File | Group | Module fixture |
|---|---|---|
| `tests/test_agent_controller.py` | `agent_controller` | 27 agent sessions at once in one runs folder |
| `tests/test_webapp_demos.py` | `webapp_demos` | one finished job for the demo gallery |
| `tests/test_lidar_geometry.py` | `lidar_geometry` | four module fixtures that build the fixture's jobs and agent sessions |

### Skipped tests

A test that needs a missing package skips itself with `pytest.importorskip`. Some tests also skip without Node.js
(`no node`) or curl (`no curl`). The table lists the files that skip as a whole.

| Test file | Needs |
|---|---|
| `test_webapp_server.py` | fastapi, av |
| `test_webapp_run.py` | fastapi, av, httpx |
| `test_webapp_demos.py` | fastapi, av, PIL |
| `test_webapp_stray.py` | av |
| `test_webapp_turntable.py` | av, trimesh |
| `test_webapp_lidar.py`, `test_webapp_rosbag.py` | rosbags |
| `test_claude_agent.py` | anthropic, httpx2 |
| `test_propose.py` | anthropic |
| `test_validate.py`, `test_lidar_geometry.py`, `test_wheel_check.py` | rtree |
| `test_sim_check.py` | trimesh, mujoco |
| `test_part_select.py` | trimesh |

Single tests in other files skip without mujoco, `pxr` (usd-core), coacd, trimesh, rtree, rosbags or anthropic. One
test in `test_sam3_masks.py` skips without torch and transformers 5.0 or newer. The package list of the README has no
rtree, mujoco, usd-core, coacd, torch or transformers. With that list, pytest skips the files and the tests that need
them. In the repository's local `.venv`, anthropic 1.15.0 lists httpx2 as a requirement. The README list therefore
also brings httpx2 for `test_claude_agent.py`.

### The stand-in stages

`tests/fake_steps.py` replaces the stages of a web-app job, so that the tests run whole jobs without GPUs and without
the GPU environments. The command line is `python tests/fake_steps.py STAGE --job J [--key-file F] [--agent A]`.
`STAGE` must be one of `steps.NAMES`, and `A` is `astra` (the default), `opus` or `fable`.

`fake_steps.command(stage, job, cfg, key_file)` takes the place of `steps.command`. The function returns the argument
list of `bash -c "exec PYTHON tests/fake_steps.py STAGE --job J"`. The working folder is the repository. The added
variables are `PYTHONUNBUFFERED=1` and `PYTHONPATH` set to the repository. For a stage that takes the key, the command
adds `--key-file` and `--agent`.

The function refuses what `steps.command` refuses: an unknown stage, and a stage that needs the key file without one.
`fake_steps.ask_provider` takes the place of `jobs.ask_provider`. The stand-in accepts every key that passes the
format tests of `jobs.check_key`, with no request to a provider.

Each stand-in writes the files of its real stage in a second or two and prints log lines and `PROGRESS` lines. The
scene is synthetic and ignores the pixels of the video. The scene is a box of 30 × 20 × 20 cm on a floor. A camera
circles the box at a distance of 1 m, 50 cm above the floor, over 270° from the first frame to the last. The masks,
the DA3 cameras and depth and the posed mesh all come from that one scene.

| Constant | Value | Meaning |
|---|---|---|
| `BOX_LO`, `BOX_HI` | (−0.15, −0.2, −0.1) m and (0.15, 0.0, 0.1) m | the box corners in the scene's world, y down, floor at y = 0 |
| `TARGET` | (0, −0.1, 0) m | the point that the camera looks at |
| `RADIUS`, `HEIGHT`, `SWEEP` | 1.0 m, 0.5 m, 1.5 pi rad | the circle of the camera and its sweep of 270° |
| `FAR` | 4.0 m | the depth limit of the renders |
| `FOCAL` | 0.9 | fx = fy = 0.9 × the image width |
| `DELAY` | 0.05 s | the pause before each `PROGRESS` line |
| `FAKE_DA3_SCALE` | 0.8 | the factor on DA3's depth and translations for a job with LiDAR |
| `CUT_Y` | −0.15 m | the cut of the parts stage, at 75% of the box height |
| `COLOR` | (170, 120, 70, 255) | the base color of the box |
| `ESTIMATE` | cardboard, friction 0.4, range 0.3 to 0.5 | the fake model's answer in `estimate` |

Real code runs wherever it needs no GPU and none of the GPU environments. The table lists each stage.

| Stage | Stand-in | Real code that runs |
|---|---|---|
| `topics`, `frames`, `extract` | none | `harpor.webapp.video`, also for a rosbag and a Stray Scanner zip |
| `masks` | box masks drawn at most 480 px wide, score 0.93 | none |
| `prep` | removes the old pool files | `mvsam3d.prep` with a long side of at most 1024 px |
| `da3` | the scene rendered at most 504 px on the long side | none |
| `lidar` | none | `harpor.webapp.lidar scale` |
| `select` | none | `harpor.webapp.views select` |
| `sam3d` | the box as `run/canonical.glb`, with an identity pose and seed 42 | none |
| `vomp` | softwood in every cell of a 12 × 12 × 12 grid | `harpor.physics.mass.mass_properties` |
| `place` | the box posed in frame W at the run's DA3 scale | `mvsam3d.cameras` |
| `propose` | the list `body` and `lid` for the model modes | `harpor.parts.propose.run` for the user's list |
| `parts` | the box cut at `CUT_Y` | `harpor.parts.geometry`, `render`, `stage`, `controller.check_glb` |
| `agent` | returns `posed.glb`, or hinges the lid | `surface.compare`, the evidence code |
| `align` | none | `harpor.webapp.physics_auto align` |
| `estimate` | the answer `ESTIMATE` in place of a request | `harpor.webapp.estimate_step.run` |
| `mjcf` | a box body, or one convex hull per link | `harpor.physics.mjcf.build` for a GLB with joints |
| `usd` | the USD text of a rigid body or of the links | none |
| `urdf` | one box link | `harpor.physics.urdf` |
| `turntable` | the fake Blender of `harpor.agent.fake_agent` | `harpor.webapp.turntable` render and encode |
| `package` | none | `jobs.package` |

Frame W is the camera frame of view 0 (see the chapter "Coordinate frames and shared helpers"). The stand-ins follow
these further rules.

- For a job with light detection and ranging (LiDAR), the fake DA3 output is off by `FAKE_DA3_SCALE`. The depth, the
  pointmaps and the camera translations are 0.8 times those of the scene. The real `lidar` stage must therefore find
  the scale 1.25 from the bag's true points or from the capture's true depth images.
- The fake `place` sizes the box in the run's DA3 units, as MV-SAM3D does. A scale that `select` did not apply
  therefore shows in the aligned size. The fake `placement.json` records `metric_scale` as the real stage does.
- The fake `agent`, `estimate` and `propose` stages test the key file. The file must have mode 0600 and start with the
  line of the provider: `OPENAI_API_KEY=` for `astra`, `ANTHROPIC_API_KEY=` for `opus` and `fable`. The stand-ins never
  print the key.
- An articulated job has a lid. In the modes where a vision-language model lists the parts, the fake `propose` lists
  two parts. `body` is the fixed base, and `lid` is a revolute part of the body. The fake `parts` finds the base and
  the next part of the list, and every other part counts as not found.
- The fake agent hinges the lid on the back top edge of the body, in frame W, with limits 0 to 1.5 rad. For a part
  list with a found requirement, the fake agent writes the keys of a session in rounds and `agent/evidence.json`
  without the round code.
- The fake VoMP gives softwood to every voxel of the canonical box: density 600 kg/m^3, Young's modulus 2.0e9 Pa and
  Poisson's ratio 0.3. The real material transfer of `align` then recomputes the final properties.
- The fake `mjcf` writes one box body with a free joint, the mass, the center of mass and the inertia of
  `physics/summary.json`. The box geometry and the floor use the friction `f 0.005 0.0001`. The body starts with its
  bottom 5 mm above the floor. For an aligned GLB with joints, the stand-in runs the real `harpor.physics.mjcf.build`
  with one convex hull per link. The stand-in compiles that model only when mujoco is installed.
- The fake `usd` writes `.usda` text with `metersPerUnit = 1` and `upAxis = "Z"`. The hinge limits of an articulation
  are in degrees.
- The fake `turntable` uses the real stage with the fake Blender, whose frames show the outline of the GLB. The video
  is a real video file. A cancel kills the process group of the fake Blender too.

### The shared fixtures

`tests/conftest.py` defines two fixtures. Both put `fake_steps.command` in place of `steps.command` and
`fake_steps.ask_provider` in place of `jobs.ask_provider`. Both return the `fake_steps` module.

| Fixture | Scope | Use |
|---|---|---|
| `fake_stages` | one test, through `monkeypatch` | a test that runs jobs in its own process |
| `fake_stages_module` | the rest of the module, through `pytest.MonkeyPatch.context` | a module-scoped fixture that builds jobs once |

`tests/test_webapp_server.py`, `tests/test_webapp_jobs.py`, `tests/test_webapp_run.py` and
`tests/test_webapp_demos.py` use the fixtures.

### Running a module with the stand-ins

The fixtures patch only the test's own process. `tests/fake_launch.py` serves a test that needs the server or the
terminal command as a process of its own. The command line is `python tests/fake_launch.py MODULE [ARGS]`, for example
`harpor.webapp.run cup.mp4 --runs DIR`.

The launcher puts the repository on `sys.path` after the folder `tests/` and imports `fake_steps`. The launcher sets
the two stand-ins and runs `MODULE` as `__main__` with `runpy.run_module`. The module name stays on the command line,
where `jobs.holder_alive` looks for `harpor.webapp`. `tests/test_webapp_run.py` uses the launcher for the terminal
command in a process of its own.

### The LiDAR fixture

`tests/lidar_fixture.py` writes a job folder with known geometry for `tests/test_lidar_geometry.py`. Eight cameras on
a ring 1 m away and 30° above film an asymmetric textured box of 36 × 18 × 24 cm. The LiDAR returns are analytic ray
hits on the six box planes, so a mistake of the production scorer cannot also pass the fixture. The
sensor of view 5 sits 8 cm beside its camera, and no ray measures the bottom panel. The mesh kinds `clean`, `bowed`,
`dent`, `deleted`, `no_top` and `shifted` change the box, and `see_through` moves the returns of a panel 30 cm farther.
The function `truth()` holds what the agent must not see: the damaged panel, the clean dimensions and the clean
vertices.

## Tests that cover this chapter

`tests/test_setup_scripts.py` runs the setup scripts for real but offline. A stub replaces each tool that needs the
network or a GPU: git, curl, tar, pip, python, nvidia-smi and nproc. Each stub logs its call with the values of
`TORCH_CUDA_ARCH_LIST`, `MAX_JOBS`, `PIP_CONFIG_FILE` and `HF_HOME`. The tests verify these points.

- Every script and both container scripts pass `bash -n`.
- Every script names `$HARPOR_ROOT`, and the README names each script in its notes.
- Every relative link of `README.md` and `docs/*.md` and every file of the README's Files table exists.
- `web.sh`, `sam3seg.sh`, `mvsam3d.sh`, `vomp11.sh` and `mujoco.sh` build under `HARPOR_ROOT` without a `module`
  command and with their pins. Every pip call uses the pip of the environment, with `PIP_CONFIG_FILE=/dev/null` and
  `HF_HOME` under the root.
- The default root is `~/harpor`, the same root as `steps.config_from_env`.
- `module purge` runs first where the command exists.
- The scripts fetch micromamba once, and a built environment stays.
- The GPU list comes from `TORCH_CUDA_ARCH_LIST` or else from the GPUs. GPUs of 9.0, 8.9 and 9.0 give `8.9;9.0`.
- A CUDA build stops before any create or install when it finds no GPU, and when the list holds 10.0 or 12.0.
- `MAX_JOBS` defaults to the number of cores and follows the variable.
- `mvsam3d.sh` stops without `envs/sam3d`, and `mujoco.sh` names the dates of its origin.
- `sam3d.sh` uses the pinned commit, `default.yml`, nvdiffrast v0.3.3, the anthropic and trimesh pins and
  `patching/hydra`.
- `weights.sh` needs a token, then fetches the three models that are missing. The token never appears on a command
  line, and the token file has mode 0600.
- `install.sh` runs every step in order and honors both skip variables.
- The Dockerfile installs the agent's tools at the versions of `harpor-agent.def` and runs `install.sh` with both
  skips.
- The links of the Dockerfile point into the folders that the entry point creates. The helper link exists, and the
  Dockerfile sets `HARPOR_DATA` and `TMPDIR`.

`tests/test_docker_sandbox.py` tests the docker sandbox with a fake docker command.

- `controller.docker_image` returns the image of `docker:harpor:0.1` and nothing for a SIF path.
- Inside HARPOR's container, the Codex command maps the data folder to the host path and binds no DNS files. The
  command passes the key file with `--env-file` and the helper variables with `-e`.
- The Claude shell and Blender run with `--network none`, without a key file, and Blender binds no Blender scripts.
- A path outside the data folder raises `ValueError`. Outside a container, every path binds as it is.
- `docker_guard.py` names the container and removes it after a normal exit and after a SIGKILL of its process group.
  The guard keeps no copy of the caller's pipe and refuses every docker command other than `run`.

`tests/test_network.py` tests `controller.NETWORK`. Nothing in the Codex container blocks the network, and this
pattern marks the agent's shell commands that reach the network in `network_commands` of `result.json`. Ten agent
commands that use names such as `pip`, `npx` or `curl`
inside Python and Blender code must not match. Twenty commands that install packages, download files, clone or fetch
with git, or open URLs from Python must match. The test file notes one known limit: text that says `pip install` or
`curl -` matches also inside an `echo`.
