## What HARPOR does

HARPOR turns a short capture of one rigid object into a 3D model that a physics simulator can load. The capture is a phone video, a Robot Operating System (ROS) bag or a zipped Stray Scanner export from an iPhone. The user also types the name of the object, such as "mug". The result is a textured mesh in meters and three simulation models: MuJoCo (MJCF), Universal Scene Description (USD) and Unified Robot Description Format (URDF). The models hold an estimated mass, inertia and friction. The research focus of the project is the estimate of the mass and the friction.

HARPOR started as a re-implementation of GATOR, and it keeps the two stage names of GATOR. Stage A makes a posed, textured mesh from several views. Stage B is an AI agent that repairs the mesh in Blender.

<<figure:PIPELINE_PNG|7.0|Figure 1. The pipeline. Part A makes the mesh, and part B predicts its materials. The optional part C refines the mesh with an agent. Part D estimates the mass and the friction and writes the models. The dashed paths are optional.>>

## A job from start to finish

The user uploads the capture to a small web app on a GPU machine, or runs one terminal command. The app makes a job folder and runs 21 stages in a fixed order. Each stage is a separate process in its own Python environment, because the models need conflicting package versions.

**1. Frames.** The app decodes the capture, scores the sharpness of the frames and keeps up to 32 candidates. It writes the sharp frames, upright, as the pool of the job.

**2. Masks and depth (A).** SAM 3 finds the object in every pool frame from the typed name and writes one mask per frame. Depth Anything 3 (DA3) then estimates a camera and a depth map for every frame. DA3 gives the depth in meters, but only as an estimate.

**3. Metric scale (A, optional).** When the capture has LiDAR, the app compares the LiDAR depth with the DA3 depth inside the masks. Each view gives a ratio, and a weighted median of the ratios gives one scale factor s. The next stage multiplies all depths and camera positions by s. The scale matters, because the mass grows with the cube of the size. A size error of 5% gives a mass error of about 16%.

**4. View selection (A).** The app picks 2 to 12 views (6 by default) that see the object well from different sides. The picks are at least 15 degrees apart, and no gap between them is wider than 120 degrees. One pick, view 0, defines the world frame W of everything after this stage. By default, the job then pauses so that the user can review the picks.

**5. Mesh and materials (A and B).** MV-SAM3D builds one textured mesh from the picked views. VoMP then predicts the density, the Young's modulus and the Poisson's ratio of each voxel of this mesh. A pose fit places the mesh in frame W, so that its outline matches the masks. The result is `posed.glb`.

**6. Agent (C, optional).** An AI agent refines the mesh in Blender. The next section describes this stage.

**7. Physics and export (D).** The export turns the final mesh upright, with z up and the bottom at z = 0. Each voxel of the final mesh takes the material of the nearest VoMP prediction. The mass, the center of mass and the inertia follow from these voxels. The job's AI model then looks at up to 4 photos, the object name and the size of the mesh. The model gives the material of the outer surface and one friction coefficient with a low and a high bound. Three writers then make the MJCF, USD and URDF models with convex collision shapes. The URDF holds no friction. A job without an agent has no API key, so it gets no friction and no simulation models. An optional 360 video comes last, and the job packs its results into `results.zip`.

## The agent stage

The user picks the agent for each job: GPT-6.2-Astra through the Codex CLI, Claude Opus 5.5, Claude Fable 5.2, or none. The agent works in a sandbox (an Apptainer or docker container) with Blender and a copy of the mesh, `candidate.blend`. The shell commands of the agent run inside the sandbox. To export, review or finish, the agent calls helper commands such as `export_glb`, `review`, `checkpoint` and `finish`. Each command travels over a socket to a tool server on the host, which runs the command and records it. So the agent cannot fake an export or a finish.

The work happens in rounds. A build round has 900 seconds. After each round, the host check verifies that the agent finished and compares the surface with the original mesh. With LiDAR, the check also scores the mesh against measured LiDAR returns that the host kept back from the agent. A failed check starts a repair round of 450 seconds, with the findings as feedback. A session has at most 3 builds. Each round keeps one GLB in a fixed order: the finished GLB, else the newest checkpoint, else the newest export, else the unchanged original. At the end, the host ranks the stored candidates and delivers the best one.

## Articulated objects

A job can treat the object as articulated, such as a box with a lid or a cart with wheels. The job's model first lists the parts, the joint type of each part and the motion that each moving part must have. The user can confirm or edit this list, or type the list at the start. SAM 3 then finds each part in the picked views. A face vote gives each face of the mesh to one part, and Blender splits the mesh into one object per part.

The agent then gives each moving part a hinge, a slide or a fixed joint, in a build round of 1,500 seconds. The host check sweeps each joint over its range to find collisions, runs the joints in MuJoCo and measures the wheels. A judge, which is the job's model, compares MuJoCo frames of the result with the photo. The exports then hold one link per part. Each link takes the VoMP materials of the voxels nearest to it.

## Where it runs

HARPOR needs a Linux machine with an NVIDIA GPU from the Ampere to the Hopper generation and a driver for CUDA 13.0 or newer. A setup script builds six Python environments (`web`, `sam3d`, `da3`, `sam3seg`, `vomp11` and `mujoco`) and the agent's Apptainer image, and it downloads the model weights. The docker image runs the same setup. The web app listens on localhost only. From a laptop, the user opens an SSH tunnel. On the PACE ICE cluster, `open_slurm.sh` starts the app inside a GPU job. The app builds one job at a time, because the machine has one GPU. The test suite runs whole jobs with stand-in stages, so the tests need no GPU.

## The stages in order

The table gives every stage of a job in the order that the app runs them. The letters match the figure, and "web" marks the web app's own stages. A stage that does not apply to a job is skipped. For example, `lidar` runs only with LiDAR, and `propose` and `parts` run only for an articulated object.

| Stage | Part | What it does |
|---|---|---|
| `topics` | web | Lists the camera and LiDAR topics of a bag. Runs for bags only |
| `frames` | web | Decodes the capture and keeps up to 32 sharp candidate frames |
| `extract` | web | Writes the pool frames as images, undistorted when the job asks for it |
| `masks` | A | SAM 3 masks the object in every pool frame |
| `prep` | A | Crops and resizes the masked frames to one size |
| `da3` | A | Depth Anything 3 estimates the cameras and the depth maps |
| `lidar` | A | Finds the metric scale from LiDAR or iPhone depth |
| `select` | A | Picks the views and applies the scale. By default, the job then pauses for the review |
| `sam3d` | A | MV-SAM3D builds the textured mesh |
| `vomp` | B | VoMP predicts the materials of each voxel |
| `place` | A | Fits the pose and the scale of the mesh to the masks |
| `propose` | C | Lists the parts of an articulated object |
| `parts` | C | Splits the mesh into the parts |
| `agent` | C | The agent refines the mesh, or gives the parts their joints |
| `align` | D | Turns the mesh upright and moves the materials onto it |
| `estimate` | D | The job's model estimates the friction |
| `mjcf`, `usd`, `urdf` | D | Write the three simulation models |
| `turntable` | web | Renders the optional 360 video |
| `package` | web | Writes `results.zip` |

## Frames and units

Two coordinate frames appear in the files. Frame W is the OpenCV camera frame of view 0, with x right, y down and z forward. Stage A and the agent work in frame W. Frame S is the upright frame of the export, with z up, the footprint centered on the origin and the bottom at z = 0. The physics files use frame S. All lengths are in meters.

## The main files of a job

| File in the job folder J | Content |
|---|---|
| `job.json` | The settings and the state of the job. The file never holds the API key |
| `pool/da3_output.npz` | The DA3 cameras and depth maps of all pool frames |
| `pool/lidar.json` | The LiDAR scale factor and its quality, with LiDAR only |
| `selection.json`, `run/` | The picked views, and the run folder with their images, masks and cameras |
| `run/posed.glb`, `run/vomp/` | The Stage A mesh in frame W, and the VoMP material predictions |
| `agent/result.json`, `agent/s/` | The result of the agent, and its session folder |
| `physics/aligned.glb`, `physics/summary.json` | The upright final mesh with its materials, mass, inertia and friction |
| `physics/mjcf/`, `physics/usd/`, `physics/urdf/` | The three simulation models |
| `results.zip` | The results for the user, without the files that can hold the key |

## Limits

The licenses of SAM 3, SAM 3D Objects, MV-SAM3D and the Depth Anything 3 weights make HARPOR research-only. Without LiDAR, the size of the object comes from the DA3 estimate. The README notes that the masses are not yet checked against a scale, and the friction values not yet against measurements. The full document, `docs/HARPOR_how_it_works.pdf`, describes every stage in detail. Its appendix F lists where the README differs from the code.
