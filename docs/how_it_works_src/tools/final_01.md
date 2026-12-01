# Overview

HARPOR turns a short capture of one rigid object into a 3D model that a physics simulator can load. The capture is a phone video, a Robot Operating System (ROS) bag or a Stray Scanner export from an iPhone. The user also types the name of the object, for example "mug". The output is a textured mesh and three simulation models with an estimated mass, estimated materials and an estimated friction.

HARPOR started as a re-implementation of GATOR (arXiv 2610.11215). This document uses the two stage names of GATOR. Stage A makes a posed, textured mesh from several views of the object. Stage B is the agent that repairs the mesh in Blender. The research focus of the project is the estimate and the refinement of the mass and the friction of rigid objects.

This chapter gives the whole system in a few pages. The later chapters describe each part in full detail. The section "How to read this document" at the end of this chapter lists the chapters and the conventions.

## What goes in and what comes out

A job starts from one upload and one object name. The upload is one of three kinds.

- A phone video of the object, for example an `.mp4` or `.mov` file.
- A ROS 1 bag or a ROS 2 bag with a camera topic. A bag can also hold a Light Detection and Ranging (LiDAR) topic.
- A zipped Stray Scanner export. Stray Scanner is a free iPhone app that records the camera images, the camera poses and the LiDAR depth of an iPhone.

A finished job packs its results into `results.zip`. The table below gives the files in the zip.

| Name in the zip | Content | Present when |
|---|---|---|
| `posed.glb` | The Stage A mesh as a binary glTF file (GLB), posed in frame W | always |
| `refined.glb` | The mesh that the agent delivered | the agent gave one |
| `aligned.glb` | The final mesh, upright, with its bottom at z = 0 | always |
| `summary.json` | The VoMP materials moved onto the final mesh, with the mass, the center of mass and the inertia | always |
| `mjcf/...` | A MuJoCo XML Format (MJCF) model with the inertia, convex collision meshes and the friction | the job has an agent |
| `usd/...` | A Universal Scene Description (USD) model for Isaac Sim, with the same body and friction | the job has an agent |
| `urdf/...` | A Unified Robot Description Format (URDF) model with the inertia, but no friction | the job has an agent |
| `turntable.mp4` | A 360 video of the final mesh | the job asked for the video |
| `placement.json`, `selection.json` | The pose fit and the view selection | always |
| `lidar.json` | The metric scale from LiDAR | the job has LiDAR |
| `agent_result.json`, `evidence.json` | The result and the evidence of the agent session | the agent ran |
| `parts.glb`, `parts.json`, `proposal.json` | The split parts and the part list | the object is articulated |

The unit of every mesh is the meter. Without LiDAR, the meter comes from the metric depth estimate of Depth Anything 3. With LiDAR, the meter comes from the measured LiDAR depth. The mass, the center of mass and the inertia come from the VoMP material predictions. The friction comes from the job's language model, which sees photos of the object. A job without an agent has no API key. That job keeps the VoMP mass and materials, but it gets no friction and no simulation models.

## The four parts of the pipeline

The pipeline has four parts, which the figure on the next page shows. The letters A to D match the figure.

**A. Reconstruction.** SAM 3 finds the object in the frames from the object name. Depth Anything 3 gives a camera and a depth map for each frame. A view selection keeps 2 to 12 good views. MV-SAM3D builds one textured mesh from these views, and a pose fit places the mesh in the scene with a pose and a scale. When the capture has LiDAR or iPhone depth, the LiDAR sets the metric scale of the whole scene.

**B. Materials.** VoMP v1.1 predicts the density, the Young's modulus and the Poisson's ratio of each voxel of the MV-SAM3D mesh. VoMP runs once, right after MV-SAM3D makes the mesh.

**C. Agent refinement (optional).** A vision-language model (VLM) agent refines the geometry and the appearance of the mesh in Blender. The agent is GPT-6.2-Astra, Claude Opus 5.5 or Claude Fable 5.2. After each build or repair, the host compares the result with the original mesh and verifies that the agent finished. A failed host check starts a repair round, with at most 3 builds in a session. The host then delivers the best stored candidate. When the capture has LiDAR, a part of the LiDAR returns goes to the agent and the rest stays with the host check.

**D. Mass, friction and export.** The export turns the mesh upright, moves the VoMP materials onto it and computes the mass and the inertia again. The job's model then estimates the friction from up to 4 photos, the object name and the size of the mesh. The model gives the material of the outer surface and one friction value with a low and a high bound. The model gives no mass. The MJCF, USD and URDF writers then make the three simulation models.

<<figure:/Users/andrewli/lunar_lab_research/HARPOR/docs/how_it_works_src/tools/pipeline.png|9.7|Figure 1. The HARPOR pipeline. A capture and an object name become a posed, textured mesh (A). VoMP predicts the materials from the MV-SAM3D mesh (B). An optional VLM agent refines the mesh in Blender, and a failed host check starts a repair round (C). The mass, the inertia and the friction are estimated, and the export writes the MJCF, USD and URDF files (D). The dashed paths are optional.>>

## Articulated objects

A job can also treat the object as an articulated object, such as a box with a lid or a cart with wheels. The user turns this option on for each job. The job's model then lists the parts of the object. SAM 3 finds each part in the selected views, and a face vote splits the mesh into the parts. The agent gives each moving part a hinge, a slide or a fixed joint.

The host checks the joints with a clearance sweep and with MuJoCo. A judge compares MuJoCo frames of the result with the photo. The MJCF, USD and URDF files then hold one link per part. VoMP still runs once on the whole object, and each link takes the materials of the voxels nearest to it. The chapter "Articulated objects" describes this path.

## The stages of a job

A job runs 21 stages in a fixed order, which `steps.NAMES` in `harpor/webapp/steps.py` defines. The first two stages, `topics` and `frames`, form the analysis. The analysis runs at once after the upload, in a thread of its own. The other 19 stages form the build. One worker thread runs the build of one job at a time, because the machine has one GPU. The other jobs wait as "queued".

A stage that does not apply to a job is skipped. For example, `lidar` is skipped without LiDAR, and `propose` and `parts` are skipped for a rigid object. The build can also stop and wait for the user. The build stops after `select` for the review of the views, unless the job setting `auto_continue` is true. In an articulated job, the build can also stop for the confirmation of the part list.

The table gives every stage in order. The column Part gives the letter of the figure, and "web" marks the web app's own stages. Paths are relative to the job folder J.

| Stage | Part | Environment | What it does | Main outputs |
|---|---|---|---|---|
| `topics` | web | `envs/web` | Lists the camera and LiDAR topics of a bag. Skipped for a video or a Stray capture | `frames/topics.json` |
| `frames` | web | `envs/web` | Decodes the input, scores the sharpness of the frames, keeps up to 32 candidates and writes a preview | `frames/meta.json`, `frames/thumbs/`, `frames/preview.mp4` |
| `extract` | web | `envs/web` | Writes every pool frame as a PNG, undistorted when the job asks for it | `frames/pool.json`, `scene/images/` |
| `masks` | A | `envs/sam3seg` | SAM 3 masks the object in every pool frame | `scene/sam3_<slug>/sam3.json` |
| `prep` | A | `envs/sam3d` | Copies the masked views at one size for DA3 and MV-SAM3D | `pool/prep.json`, `pool/input/`, `pool/masks/` |
| `da3` | A | `envs/da3` | Depth Anything 3 gives a camera and a depth map for every pool view | `pool/da3_output.npz` |
| `lidar` | A | `envs/web` | Finds the metric scale from LiDAR or iPhone depth. Runs only with LiDAR | `pool/lidar.json` |
| `select` | A | `envs/web` | Picks 2 to 12 views, applies the scale, then can stop for the review | `selection.json`, `run/` |
| `sam3d` | A | `envs/sam3d` | MV-SAM3D builds one textured mesh from the views | `run/pose.json`, `run/canonical.glb` |
| `vomp` | B | `envs/vomp11` | VoMP predicts the materials of the MV-SAM3D mesh | `run/vomp/summary.json` |
| `place` | A | `envs/sam3d` | Fits the pose and the scale of the mesh in the scene | `run/placement.json`, `run/posed.glb` |
| `propose` | C | `envs/sam3d` | The job's model lists the parts, or the job uses the list that the user typed | `run/proposal.json` |
| `parts` | C | `envs/sam3seg`, `envs/sam3d`, Blender in the sandbox | SAM 3 part masks and a face vote split the mesh into parts | `run/parts.json`, `run/parts.glb` |
| `agent` | C | `envs/sam3d`, the agent's sandbox | The agent refines the mesh, or gives the parts their joints | `agent/result.json`, `agent/s/` |
| `align` | D | `envs/sam3d` | Turns the final mesh upright and moves the VoMP materials onto it | `physics/aligned.glb`, `physics/summary.json` |
| `estimate` | D | `envs/sam3d` | The job's model estimates the friction from photos | `estimate` in `physics/summary.json` |
| `mjcf` | D | `envs/mujoco` | Writes and compiles the MuJoCo model | `physics/mjcf/` |
| `usd` | D | `envs/mujoco` | Writes the USD model | `physics/usd/` |
| `urdf` | D | `envs/mujoco` | Writes the URDF model | `physics/urdf/` |
| `turntable` | web | `envs/sam3d` with Blender in the sandbox, then `envs/web` | Renders and encodes the optional 360 video | `turntable/turntable.mp4` |
| `package` | web | `envs/web` | Zips the outputs, without the files that can hold the API key | `results.zip` |

The chapter "The web app server, the job runner and the command line" describes the runner and the skip rules. That chapter also gives the questions that a job asks.

## Where HARPOR runs

HARPOR runs on one Linux x86_64 machine with an NVIDIA GPU. The GPU must be of the Ampere, Ada or Hopper generation (compute capability 8.0 to 9.0), with a driver for CUDA 13.0 or newer. The Blackwell cards do not work yet, because the torch versions of two environments build for nothing newer. The machine needs access to the gated Hugging Face models `facebook/sam3` and `facebook/sam-3d-objects`.

The stages run in six separate Python environments under `HARPOR_ROOT` (by default `~/harpor`). Each environment holds the packages of one group of models, because the models need conflicting versions. The agent and Blender run in a sandbox: an Apptainer image, or sibling docker containers of the HARPOR docker image. The chapter "Installation, environments and deployment" describes the environments, the images and the start of the web app.

The user works in a browser. The web app listens on localhost only. From another computer, the user opens an SSH tunnel to the GPU machine. On the PACE ICE Slurm cluster, a script starts the web app inside a GPU job and opens the tunnel. The user can also run a whole job from the terminal, without the browser.

The test suite needs no GPU. The tests run whole jobs with stand-in stages in place of the GPU models.

## The models that HARPOR uses

| Model or tool | Used for | License or access |
|---|---|---|
| SAM 3 (`facebook/sam3`, through transformers) | Object masks and part masks from a text prompt | SAM License, gated |
| Depth Anything 3 (`DA3NESTED-GIANT-LARGE-1.1`) | Cameras and depth for each frame | Code Apache-2.0, weights CC BY-NC 4.0 |
| MV-SAM3D with SAM 3D Objects | The textured mesh from several views | SAM License, gated |
| VoMP v1.1 (`nvidia/PhysicalAI-Simulation-VoMP-Model`) | The materials of each voxel | The setup gives no license |
| GPT-6.2-Astra through the Codex CLI 0.171.0 | The default agent, the part list and the friction estimate | OpenAI API key |
| Claude Opus 5.5 and Claude Fable 5.2 | The other agents, the part list and the friction estimate | Anthropic API key |
| Blender 5.2.2 | The agent's workspace and the review renders | GPL |
| MuJoCo 4.0.0 and CoACD 1.0.14 | The simulation checks and the convex collision meshes | Open source |

SAM 3, SAM 3D Objects and MV-SAM3D use the SAM License. The Depth Anything 3 weights use the CC BY-NC 4.0 license. These licenses make this version of HARPOR research-only. The HARPOR code itself is MIT licensed.

## How to read this document

The chapters follow the order of a job. The table below gives the chapters.

| Chapter | Content |
|---|---|
| 2 | The environments, the setup scripts, the images, the start of the web app and the tests |
| 3 | The coordinate frames and the shared file helpers |
| 4 | The three input kinds and how the frames come out of them |
| 5 | Stage A: the masks, the view selection, the depth, MV-SAM3D and the placement |
| 6 | The metric scale from LiDAR |
| 7 | Stage B: the agent session, the sandbox, the rounds and the choice of the deliverable |
| 8 | The agent's helper commands and the Blender scripts |
| 9 | The host check, the surface comparison, the LiDAR geometry, the judge and the wheel check |
| 10 | Articulated objects: the part list, the part masks, the face vote, the split and the joints |
| 11 | VoMP, the gravity alignment, the mass, the friction and the MJCF, USD and URDF writers |
| 12 | The web app server, the job runner, the stages and the command line |
| 13 | The browser interface and the static demo gallery |

The appendices collect the files of a job folder, the environment variables, the commands, the constants and a glossary.

The document uses these conventions.

- **J** is the job folder, `RUNS/<job id>/`. `J/run` is the run folder of Stage A. `J/agent/s` is the folder of the agent session.
- **Frame W** is the OpenCV camera frame of input view 0: x right, y down, z forward. **Frame S** is the upright frame of the export: z up, with the bottom of the object at z = 0. The chapter "Coordinate frames and shared helpers" defines both frames.
- Names of files, functions, flags, environment variables, JSON keys and stages are in a monospaced font, for example `harpor.agent.controller` or `job.json`.
- A number with a unit, such as 900 s or 0.2 of the diagonal, is the value in the code.

The document describes the working tree of the HARPOR repository on 1 December 2026. The last commit is `6348cb0`, and the working tree has many uncommitted changes, which include the articulation path. The code is the source of truth for this document. Where the README and the code differ, the document follows the code.
