# Commands

This appendix lists the commands of HARPOR: the setup scripts, the stage commands that the job runner starts, the agent's helpers and the tools for the owner. J is the job folder.

| Command | Runs in | What it does | Ch. |
|---|---|---|---|
| `HF_TOKEN=hf_... bash setup/install.sh` | the GPU machine, or the docker build with both skips | builds web, sam3d, mvsam3d (da3), sam3seg, vomp11, mujoco, then agent and weights; prints `INSTALL_OK` | 2 and 3 |
| `bash setup/web.sh` | any Linux x86_64 machine | builds `envs/web` (about a minute) | 2 and 3 |
| `bash setup/sam3d.sh` | GPU machine, or any machine with `TORCH_CUDA_ARCH_LIST` set | builds `envs/sam3d` (about an hour) | 2 and 3 |
| `bash setup/mvsam3d.sh` | after `setup/sam3d.sh` | clones MV-SAM3D and DA3, builds `envs/da3` (about 10 min) | 2 and 3 |
| `bash setup/sam3seg.sh` | any Linux x86_64 machine | builds `envs/sam3seg` (a few minutes) | 2 and 3 |
| `bash setup/vomp11.sh` | GPU machine, or with `TORCH_CUDA_ARCH_LIST` | builds `envs/vomp11` | 2 and 3 |
| `nohup setsid srun --jobid=<job> --overlap --ntasks=1 bash setup/vomp11.sh > output.log 2>&1 &` | login node, in the repo | runs the VoMP build as a step of a Slurm job | 2 and 3 |
| `bash setup/mujoco.sh` | any Linux x86_64 machine | builds `envs/mujoco` and runs the settle test | 2 and 3 |
| `bash setup/agent.sh` | machine with Apptainer | builds `sif/harpor-agent.sif` with `--fakeroot` and prints the tool versions | 2 and 3 |
| `apptainer build --fakeroot sif/harpor-agent.sif containers/harpor-agent.def` | machine with Apptainer | the image build that `setup/agent.sh` runs | 2 and 3 |
| `HF_TOKEN=hf_... bash setup/weights.sh` | after the envs | downloads SAM 3D Objects, SAM 3, DA3 and VoMP weights (about 30 GB) | 2 and 3 |
| `docker build -f containers/Dockerfile -t harpor:0.1 .` | Linux x86_64, repo root, no GPU | builds the image (about 2 h, 60 GB) | 2 and 3 |
| `containers/harpor-docker check` | the docker host | GPU, docker versions and a sibling sandbox probe | 2 and 3 |
| `HF_TOKEN=hf_... containers/harpor-docker weights` | the docker host | weights into `$HARPOR_DATA` | 2 and 3 |
| `containers/harpor-docker serve [PORT [ARGS]]` | the docker host | web app on `127.0.0.1:PORT` (default 8765) | 2 and 3 |
| `containers/harpor-docker run INPUT ARGS` | the docker host | one terminal job; INPUT mounted read-only at `/input`; `--resume ID` has no input | 2 and 3 |
| `containers/harpor-docker bash` | the docker host | a shell in the container; any other command runs as given | 2 and 3 |
| `entrypoint.sh serve, run, weights, check or a command` | the container | server on 0.0.0.0:8765, terminal job, weights, sandbox test, or the command | 2 and 3 |
| `$HARPOR_ROOT/envs/web/bin/python -m harpor.webapp [--runs DIR] [--host 127.0.0.1] [--port 0] [--demos DIR]` | the repo folder, `envs/web` | the web app server | 2 and 3 |
| `ssh -M -S ~/.ssh/cm-harpor user@login-node` | laptop | opens the ControlMaster that `open_slurm.sh` needs | 2 and 3 |
| `bash harpor/webapp/start_slurm.sh JOBID [PORT]` | login node | starts or reuses the server in a Slurm job; prints `NODE=`, `PORT=`, `TOKEN=` | 2 and 3 |
| `rsync -a --exclude .git --filter=':- .gitignore' ./ <user>@<login node>:scratch/gator/HARPOR/` | laptop | copies the code to ICE (README note 3) | 2 and 3 |
| `.venv/bin/python -m pytest -q tests` | any machine, no GPU | runs the suite in parallel (`-n 0` runs serially) | 2 and 3 |
| `python tests/fake_steps.py STAGE --job J [--key-file F] [--agent A]` | tests | runs the stand-in of one stage | 2 and 3 |
| `python tests/fake_launch.py MODULE [ARGS]` | tests | runs a HARPOR module as a process with the stand-in stages | 2 and 3 |
| `python harpor/agent/docker_guard.py DOCKER run [options] IMAGE [command]` | HARPOR's container or host | runs one `docker run` whose container cannot outlive it | 2 and 3 |
| `python -m harpor.webapp.video topics --job J` | `envs/web` | lists a bag's camera topics into `frames/topics.json` with previews | 4 and 5 |
| `python -m harpor.webapp.video analyze --job J` | `envs/web` | probes and decodes the input, writes `meta.json`, thumbnails, preview, `stamps.json` | 4 and 5 |
| `python -m harpor.webapp.video extract --job J` | `envs/web` | writes the pool frames, `pool.json` and `undistort.json` | 4 and 5 |
| `python -m harpor.stage_a.sam3_masks --scene DIR --prompt NOUN [--pick NAME=K ...]` | `envs/sam3seg` | SAM 3 masks of every photo | 4 and 5 |
| `python -m harpor.stage_a.mvsam3d prep --scene DIR --mask-prompt NAME --out RUN [--max-side 1024]` | `envs/sam3d` | crops and resizes the views to one size | 4 and 5 |
| `envs/da3/bin/python -m harpor.stage_a.mvsam3d da3 --da3-root DIR --out RUN [--model M] [--process-res 504]` | `envs/da3` | Depth Anything 3 cameras, depth and pointmaps | 4 and 5 |
| `python -m harpor.stage_a.mvsam3d sam3d --mv-root DIR --sam3d-root DIR --out RUN [--seed 42]` | `envs/sam3d` | MV-SAM3D mesh, Gaussians and pose | 4 and 5 |
| `python -m harpor.stage_a.mvsam3d place --out RUN` | `envs/sam3d` | cameras, scale and pose fits, `posed.glb`, overlays, `placement.json` | 4 and 5 |
| `python -m harpor.webapp.views select --job J` | `envs/web` | chooses the views and builds `J/run` | 4 and 5 |
| `python -m harpor.webapp.lidar scale --job J` | envs/web, CPU, server host, from the repo root (stage `lidar`, started by the job runner) | samples, estimate, check images, clouds, measured returns, then pool/lidar.json; exit 1 when not ok | 6 |
| `python -m harpor.webapp.lidar geometry --job J` | envs/web, by hand | keeps the measured returns of an older job; scale unchanged, records s_kept and s_now; copies the run's picks | 6 |
| `python -m harpor.webapp.agent_step --job J --sif S --key-file F [--agent A] [--lidar-geometry M] [--effort E]` | host, `envs/sam3d` | the agent stage of a web app job | 7 |
| `python -m harpor.agent.claude_agent ROOT --sif S --sock-dir D --key-file F [--effort E] [--model M] [--shell host]` | host, the controller's interpreter | the Claude loop of one round | 7 |
| `codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --strict-config -C /work -m gpt-6.2-astra ...` | Codex container | the Codex agent of one round, prompt on standard input | 7 |
| `apptainer exec --nv --containall --no-mount bind-paths [--net --network none] --bind ... SIF CMD` | host | an Apptainer sandbox container | 7 |
| `python harpor/agent/docker_guard.py docker run [options] IMAGE [CMD]` | host or HARPOR's container | a docker sandbox container that ends with its `docker run` | 7 |
| `python -m harpor.agent.tools CMD ...` | host, started by the tool server | one helper command | 7 |
| `export_glb, review, checkpoint, finish, set_joint, add_part, move_faces, review_articulation, simulate` | agent container | client scripts that call the tool server through `harpor_tool.py` | 7 |
| `lidar_sculpt --receipt ID --patch L1 --op plane` | agent container | one LiDAR edit in the agent's Blender (sculpt mode) | 7 |
| `bash --noprofile --norc` | Claude shell container | the persistent shell of the `bash` tool | 7 |
| `blender -b --factory-startup --python-exit-code 1 --python make_candidate.py -- ORIGINAL CANDIDATE` | helper Blender container | builds `candidate.blend` before the clock | 7 |
| `python -m harpor.agent.fake_agent SCRIPT.json` | tests | scripted stand-in for the agent | 7 |
| `python -m harpor.agent.fake_agent --blender ...` | tests | stand-in for Blender | 7 |
| `python -m harpor.agent.fake_agent --sim ...` | tests | stand-in for the python of `envs/mujoco` | 7 |
| `export_glb [--blend PATH]` | agent container, executed on the host | exports the saved scene to `exports/NNN.glb` off the clock, with a cache | 8 |
| `review [--clay] [--tint LINK ...] [--detail X Y Z R DX DY DZ ...]` | agent container, executed on the host | exports, renders original and candidate, writes the receipt `rNNN-<sha12>` | 8 |
| `checkpoint --receipt ID --defect TEXT` | agent container, executed on the host | read-only copy of a reviewed GLB, labeled needs_review | 8 |
| `finish --receipt ID --verdict V --reason TEXT [--limitation TEXT ...]` | agent container, executed on the host | hands off the reviewed GLB; ends the round | 8 |
| `set_joint --child C --parent P --type T [--origin --axis --lower --upper] or --remove` | agent container, executed on the host | sets or removes a joint in candidate.blend, undoes a change that adds a problem | 8 |
| `add_part --name RESERVE [--source OBJ] (--faces FILE or --plane ... --seed X Y Z)` | agent container, executed on the host | cuts a reserved part out of a part object | 8 |
| `move_faces --from HOLDER --to OWNER (--faces FILE or --plane ... --seed X Y Z)` | agent container, executed on the host | moves faces between two part objects | 8 |
| `review_articulation [--states K] [--clay]` | agent container, executed on the host | exports, poses the joints, tests penetration, renders, receipt `aNNN-<sha12>` | 8 |
| `python3 /opt/harpor-agent/bin/harpor_tool.py CMD ARGS` | agent container | client: one JSON line over `HARPOR_TOOL_SOCKET` | 8 |
| `<python> -m harpor.agent.tools CMD ARGS` | host (tool server, cwd repo) | runs one helper | 8 |
| `blender -b --factory-startup [--disable-autoexec F.blend] --python-exit-code 1 --python SCRIPT.py -- ARGS` | helpers' Blender container | the Blender command of every helper (`blender_argv`) | 8 |
| `blender ... --python make_candidate.py -- original.glb candidate.blend` | helpers' Blender container | builds candidate.blend before the clock | 8 |
| `blender ... --python split_parts.py -- posed.glb faces.npz parts.glb split_report.json` | Blender in the agent SIF (parts stage) | splits the posed mesh into capped parts | 8 |
| `blender ... --python turntable.py -- args.json` | Blender in the agent SIF (web app) | renders the 360 video frames | 8 |
| `lidar_sculpt --receipt R --patch L1 --op plane or push [--strength S]` | agent container, its own Blender | one bounded LiDAR sculpt pass (chapter 9) | 8 |
| `simulate` | agent's container, through the tool server | export plus `validate.check` without pinning, off the clock | 9 |
| `lidar_sculpt --receipt R --patch L1 --op plane (or --op push, --strength S)` | agent's container | one bounded LiDAR edit of `/work/candidate.blend` | 9 |
| `blender -b --factory-startup --disable-autoexec /work/candidate.blend --python-exit-code 1 --python lidar_sculpt.py -- ARGS` | agent's container | what the `lidar_sculpt` wrapper runs | 9 |
| `$HARPOR_MUJOCO -m harpor.physics.sim_check --glb model.glb --out sim --asset-sha SHA --intervals intervals.json [--summary FILE]` | `envs/mujoco` | joint execution of the host check | 9 |
| `$HARPOR_MUJOCO -m harpor.physics.supervise --glb G --materials S/control/physics --out DIR --asset-sha SHA --intervals FILE` | `envs/mujoco` | the judge's settling and joint frames | 9 |
| `python -m harpor.parts.stage propose --job J [--key-file F] [--agent astra, opus, fable or none] [--effort E]` | envs/sam3d, repo root | writes run/proposal.json from the VLM (view 0) or the typed list | 10 |
| `python -m harpor.stage_a.part_masks --run J/run --proposal J/run/proposal.json --out J/run/parts/sam3 [--threshold 0.4]` | envs/sam3seg | SAM 3 masks of the base and every part in every selected photo | 10 |
| `python -m harpor.parts.stage vote --job J` | envs/sam3d | face vote: run/parts/faces.npz and vote.json | 10 |
| `python -m harpor.parts.stage whole --job J` | envs/sam3d | for split false: every face in the base, other parts not_found | 10 |
| `python -m harpor.parts.stage split --job J --sif SIF [--blender CMD]` | envs/sam3d, Blender in the agent's SIF | run/parts.glb and run/parts/split_report.json, at most 600 s | 10 |
| `python -m harpor.parts.stage finish --job J` | envs/sam3d | checks parts.glb and writes run/parts.json | 10 |
| `blender -b --factory-startup --python-exit-code 1 --python split_parts.py -- POSED.glb FACES.npz OUT.glb REPORT.json` | agent's SIF (container sees J/run and the Blender scripts) | splits, caps, exports and re-imports the parts | 10 |
| `python -m harpor.webapp.run INPUT --prompt NOUN --articulated [--agent A] [--parts F or --edit-parts] [--no-split]` | envs/web | an articulated job from the command line | 10 |
| `python -m harpor.webapp.run --resume ID [--parts F]` | envs/web | accepts the waiting VLM list, or replaces it with F | 10 |
| `GET /api/jobs/{id}/parts` | web app server | proposal, parts settings, waiting, photo (view 0 check image), checks (part mask check images) | 10 |
| `POST /api/jobs/{id}/parts with {parts, api_key?}` | web app server | confirms an edited list while the job waits (400 bad list, 409 not waiting) | 10 |
| `POST /api/jobs/{id}/continue without from` | web app server | confirms the VLM list unchanged while the job waits | 10 |
| `cd $G/VoMP && python $C/harpor/physics/vomp_run.py --glb J/run/canonical.glb --out J/run/vomp --opaque-input` | `envs/vomp11`, GPU | predicts VoMP materials on the canonical mesh | 11 |
| `python -m harpor.webapp.physics_auto align --job J` | `envs/sam3d` | the align stage: GLB choice, up hint, alignment and material transfer | 11 |
| `python -m harpor.physics.align --glb IN.glb --out OUT.glb --up-near X,Y,Z [--links-out DIR]` | `envs/sam3d` | writes the GLB in frame S and its report | 11 |
| `python -m harpor.webapp.estimate_step --job J --key-file F --agent AGENT [--effort E]` | `envs/sam3d` | asks the job's model for the friction | 11 |
| `python -m harpor.physics.mjcf --glb G --summary S --out D [--name N] [--friction F] [--coacd-threshold T] [--fixed-base]` | `envs/mujoco` | writes and compiles the MuJoCo model | 11 |
| `python -m harpor.physics.usd --glb G --summary S --mjcf M --out D --name N [--friction F]` | `envs/mujoco` | writes and reopens the USD asset and scene | 11 |
| `python -m harpor.physics.urdf --glb G --summary S --mjcf M --out D --name N` | `envs/mujoco` | writes and parses the URDF | 11 |
| `python -m harpor.physics.sim_check --glb model.glb --out D --asset-sha SHA [--intervals F] [--summary F]` | `envs/mujoco` through `HARPOR_MUJOCO` | executes each hinge and slide of a candidate | 11 |
| `python -m harpor.physics.supervise --glb G --materials D --out D --asset-sha SHA [--intervals F]` | `envs/mujoco` through `HARPOR_MUJOCO` | renders the settling and joint frames for the judge | 11 |
| `python -m mujoco.viewer --mjcf DIR/scene.xml` | `envs/mujoco` | opens the MuJoCo model in the viewer | 11 |
| `bash harpor/webapp/open_slurm.sh JOBID [LOCAL_PORT]` | laptop | runs start_slurm.sh over SSH, forwards the port, opens the login URL | 12 |
| `python -m harpor.webapp [--runs DIR] [--host H] [--port P] [--demos DIR]` | `envs/web`, GPU machine | starts the web app server | 12 |
| `python -m harpor.webapp.run INPUT [--prompt NOUN] [settings]` | `envs/web` | runs a whole job in the terminal | 12 |
| `python -m harpor.webapp.run --resume ID [answers]` | `envs/web` | takes the next step of a job | 12 |
| `python -m harpor.webapp.jobs package --job J` | `envs/web` (`package` stage) | writes `results.zip` | 12 |
| `python -m harpor.webapp.turntable render --job J --sif SIF` | `envs/sam3d` | renders the 360 video frames in Blender (`--blender CMD` in tests) | 12 |
| `python -m harpor.webapp.turntable encode --job J` | `envs/web` | encodes `turntable.mp4` | 12 |
| `blender -b --factory-startup --python-exit-code 1 --python turntable.py -- ARGS.json` | Blender in the sandbox | renders one turn of one GLB | 12 |
| `python -m harpor.stage_a.sam3_masks --scene J/scene --prompt=NOUN [--pick NAME=K]` | `envs/sam3seg` | `masks` stage | 12 |
| `python -m harpor.stage_a.mvsam3d prep (also da3, sam3d, place)` | `envs/sam3d`, `da3` in `envs/da3` | Stage A stages | 12 |
| `python $C/harpor/physics/vomp_run.py --glb J/run/canonical.glb --out J/run/vomp --opaque-input` | `envs/vomp11`, from `$G/VoMP` | `vomp` stage | 12 |
| `python -m harpor.parts.stage propose --job J [--key-file F --agent A --effort E]` | `envs/sam3d` | `propose` stage | 12 |
| `python -m harpor.stage_a.part_masks --run J/run --proposal J/run/proposal.json --out J/run/parts/sam3` | `envs/sam3seg` | first step of `parts` | 12 |
| `python -m harpor.parts.stage vote (or whole), then split --sif SIF, then finish` | `envs/sam3d` | the rest of `parts` | 12 |
| `python -m harpor.webapp.agent_step --job J --sif SIF --key-file F --agent A --lidar-geometry M` | `envs/sam3d` | `agent` stage | 12 |
| `python -m harpor.webapp.estimate_step --job J --key-file F --agent A` | `envs/sam3d` | `estimate` stage | 12 |
| `python -m harpor.physics.mjcf (also usd, urdf) --glb ... --summary ... --name NAME --out ...` | `envs/mujoco` | the physics model stages | 12 |
| `python -m harpor.webapp.demos add SOURCE [--name N] [--title T] [--video MP4] [--glb GLB] [--zip ZIP] [--fact LABEL=VALUE] [--order K] [--out DIR] [--force] [--public-bag]` | The machine that holds the job, in an environment with NumPy, PyAV and Pillow (the web environment) | Makes one demo from a finished job folder | 13 |
| `python -m harpor.webapp.demos check [DIR]` | Any Python with the repository | Tests a demos folder and prints the demo count, placeholder count and total size | 13 |
| `python -m harpor.webapp.site build [--out DIR] [--demos DIR]` | Any Python with the repository | Builds the static gallery site | 13 |
| `python -m harpor.webapp.site build [--out DIR] --no-demos` | Any Python with the repository | Builds an empty gallery, also over a build with demos | 13 |
| `python -m http.server --directory site 8000` | Any Python | Previews the built site | 13 |
| `openssl dgst -sha384 -binary FILE, piped to base64` | The owner's shell | Prints the SHA-384 digest for the `VENDOR` table | 13 |
