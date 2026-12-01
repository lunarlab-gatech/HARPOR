# Facts of agent I: Physical properties and simulation models

## Files

| Path | Written by | Read by | Content |
|---|---|---|---|
| `J/run/canonical.glb` | `sam3d` stage | `vomp` stage | the first Stage A mesh, in canonical units |
| `J/run/vomp/` | `vomp` stage, which removes it first | `align` stage, `physics_review.prepare` | the VoMP run folder; a retry from `vomp` removes it |
| `J/run/vomp/work/` | VoMP through `vomp_run.run_glb` | nothing in HARPOR | VoMP's renders, render geometry, voxels and image features |
| `J/run/vomp/input.glb` | `vomp_run.py --opaque-input` | VoMP | opaque copy of `canonical.glb` (`align.make_opaque`), same binary chunk |
| `J/run/vomp/materials.npz` | VoMP `save_materials` | nothing in HARPOR | `voxel_data`: x, y, z, `youngs_modulus`, `poissons_ratio`, `density`, `segment_id` at the predicted voxels |
| `J/run/vomp/voxels.npz` | `vomp_run.run_glb` | `material_transfer.load_predictions` | `centers` (N, 3), `youngs_modulus` Pa, `poisson_ratio`, `density` kg/m^3, `transform_center`, `transform_scale`, `h`; canonical Blender frame |
| `J/run/vomp/summary.json` | `vomp_run.run_glb` | `steps.done("vomp")`, `load_predictions`, `physics_review.prepare` | `glb`, `config`, voxel counts, `median`, `p05_p95`, `rigid_body` in canonical units, `seconds`, `gpu_peak_gb` |
| `J/run/placement.json` | `place` stage | `load_predictions` (`pose`), `steps.skip` (`check.mean_mask_iou`) | the pose from `canonical.glb` to W |
| `J/run/da3_output.npz` | `select` stage | `physics_auto.up_hint` | `pointmaps`, `conf`, `extrinsics`, `image_files` |
| `J/run/masks/<view 0>.png` | Stage A | `physics_auto.up_hint` | the mask of view 0 |
| `J/run/cameras.json` | `place` stage | `estimate_step.views_image` | the cameras with their image paths |
| `J/run/input/images/` | Stage A | `estimate_step.photo` | the input photos |
| `J/agent/result.json` | `agent` stage | `physics_auto.pick_glb`, `steps.agent_glb` | `source`, `verdict`, `glb`, `key_found_in` |
| `J/physics/` | `physics_auto.align_job`, mode 0700 on creation | all physics stages | removed by a retry from `align` or an earlier stage |
| `J/physics/up.json` | `physics_auto.align_job` | `jobs` package step, `turntable` stage | `hint`, `info`, `glb`, `glb_rule` |
| `J/physics/aligned.glb` | `harpor.physics.align` | material transfer, `mjcf`, `usd`, `urdf`, package | the GLB in frame S under the node `gravity_align`, binary chunk unchanged |
| `J/physics/aligned.json` | `harpor.physics.align` | `steps.done("align")`, `transfer_job`, `estimate_step.extent`, turntable | `source`, `up_near`, `T_s_from_w`, `up_in_w`, `camera_tilt_deg`, `pca_eigenvalues`, `extent_s`, `min_s`, `max_s`, `joints`, `links`, `fixed_base` |
| `J/physics/links/<link>.glb` | `align.write_links`, articulated job only | `material_transfer.transfer_job` | one rigid GLB per mesh node, in S |
| `J/physics/summary.json` | `material_transfer.transfer`; `estimate_step` adds keys | `mjcf`, `usd`, `urdf`, `steps.done`, package, browser | materials, `rigid_body`, `links`, `links_skipped`, `friction`, `estimate` |
| `J/physics/voxels.npz` | `material_transfer.transfer`, rigid job only | nothing downstream | `centers`, `h`, `youngs_modulus`, `poisson_ratio`, `density` in S |
| `J/physics/vomp/<link>/voxels.npz` | `material_transfer.transfer`, articulated job | `combine_links` | the voxels of one link |
| `J/physics/vomp/<link>/summary.json` | `material_transfer.transfer`, articulated job | `combine_links` | the summary of one link |
| `J/physics/estimate_views.jpg` | `estimate_step.views_image` | `steps.done("estimate")`, the model request | grid of up to 4 photos in 2 columns, JPEG quality 90 |
| `J/physics/mjcf/<name>.xml` | `harpor.physics.mjcf` | MuJoCo | the object model |
| `J/physics/mjcf/scene.xml` | `harpor.physics.mjcf` | MuJoCo viewer, `mjcf.check` | floor, light and the include of `<name>.xml` |
| `J/physics/mjcf/assets/` | `harpor.physics.mjcf` | MuJoCo, `usd`, `urdf` | `visual_<k>.obj`, `texture_<k>.png`, `collision_<j>.obj`, `collision_<link>_<j>.obj` |
| `J/physics/mjcf/mjcf.json` | `harpor.physics.mjcf` | `steps.done("mjcf")`, `usd`, `urdf`, browser | the build report and `compiled` |
| `J/physics/usd/<name>.usd` | `harpor.physics.usd` | Isaac Sim | the asset, a binary crate file |
| `J/physics/usd/scene.usda` | `harpor.physics.usd` | Isaac Sim | physics scene, ground, lights, the asset at `start_z` |
| `J/physics/usd/textures/` | `harpor.physics.usd` | the asset | `texture_<k>.png` and `mr_<k>.png` |
| `J/physics/usd/usd.json` | `harpor.physics.usd` | `steps.done("usd")` | the build report and `checked` |
| `J/physics/urdf/model.urdf` | `harpor.physics.urdf` | robotics tools | the robot description |
| `J/physics/urdf/meshes/` | `harpor.physics.urdf` | `model.urdf` | `link_<i>.obj`, `link_<i>.mtl`, texture PNGs, collision OBJs |
| `J/physics/urdf/urdf.json` | `harpor.physics.urdf` | `steps.done("urdf")` | the build report and `checked` |
| `J/logs/<stage>.log` | job runner | the user | stage output; its last line goes into the failure note |
| `S/control/physics/config.json` | `physics_review.prepare` | `supervise.run`, `physics_review.simulation_summary` | `predictions`, `up`, `articulated`, `agent`, `effort`, `key_file` |
| `S/control/physics/summary.json` | `physics_review.prepare` | `supervise.run` | VoMP's summary from `run/vomp/summary.json` |
| `S/control/physics/voxels_00.npz` | `physics_review.prepare` | `supervise.run`, `simulation_summary` | the prediction set in W: `centers`, `youngs_modulus`, `poisson_ratio`, `density` |
| `S/work/input/physics.json` | `physics_review.prepare` | the agent | VoMP's properties moved onto the agent's input mesh |
| `S/control/physics_checks/<sha16>/` | `supervise.run`; `physics_review.check` adds `intervals.json` and `simulation.log` | `physics_review.check` | `aligned.glb`, `aligned.json`, `links/`, `summary.json`, `voxels.npz` or `vomp/`, `settling/`, `motion/`, `test_NN.gif`, `sheet.jpg`, `report.json` |
| `S/control/validate/<sha16>/` | `validate.run_sim`, `sim_check` | `validate` | `model.glb`, `intervals.json`, `sim/` (`summary.json`, `mjcf/`, `report.json`), `sim.log`, `properties/` |
| `S/control/hulls/<sha256>.npz` | `mjcf.convex_parts` | `mjcf.convex_parts` | cached CoACD hulls: `n`, `v0`, `f0`, `v1`, `f1` and so on |

## Environment variables

| Name | Default | Read by | Meaning |
|---|---|---|---|
| `HARPOR_HULL_CACHE` | unset, no cache | `mjcf.convex_parts` | folder of cached CoACD hulls; `validate` and `physics_review` set `S/control/hulls` |
| `HARPOR_MUJOCO` | unset | `validate.run_sim`, `physics_review.check` | the `envs/mujoco` interpreter, split like a shell; `steps.MUJOCO_ENV` sets `$G/envs/mujoco/bin/python` for an articulated job's agent stage |
| `MUJOCO_GL` | `egl` on Linux when unset, set by `physics_review.check` | MuJoCo's renderer in `supervise.py` | headless rendering backend |
| `PYTHONSAFEPATH` | `1` for the MuJoCo subprocesses | Python | keeps the script folder off `sys.path` |
| `PYTHONPATH` | the repository, for the MuJoCo subprocesses | Python | lets the subprocess import `harpor` |
| `PYTHONUNBUFFERED` | `1`, from `steps.command` for every stage | Python | printed lines reach the stage log at once |
| `OMP_NUM_THREADS` | 16 unless the server sets it | `vomp`, `align` and `estimate` stages | thread count |
| `CUDA_HOME` | `$CONDA_PREFIX` | `vomp` stage | CUDA root of `envs/vomp11` |
| `HF_HOME` | `$G/.cache/huggingface` | `vomp` stage | Hugging Face cache |
| `TORCH_HOME` | `$G/.cache/torch` | `vomp` stage | torch cache |
| `TORCH_EXTENSIONS_DIR` | `$G/.cache/torch_extensions_vomp11` | `vomp` stage | torch extension builds |
| `CPATH` | `$CONDA_PREFIX/targets/x86_64-linux/include` | `vomp` stage | header search path |
| `LIBRARY_PATH` | `$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib` | `vomp` stage | library search path |

## Private files and folders

| Path | Mode | Content |
|---|---|---|
| `J/physics/` | 0700 when `align_job` creates it | the physics outputs |
| the key file of `--key-file` (estimate stage) | 0600, written and deleted by the job runner | one line `OPENAI_API_KEY=...` or `ANTHROPIC_API_KEY=...`; `estimate_step` reads it into memory only |
| `S/control/physics/config.json` | no mode set by this code | holds `key_file`, the path of the key file, not the key |

## Constants

| Name | Value | File | Meaning |
|---|---|---|---|
| `--config` default | `weights/vomp_1_1/inference.json` | `harpor/physics/vomp_run.py` | VoMP's configuration, relative to the VoMP clone |
| voxel edge of VoMP | `transform_scale / 64` | `harpor/physics/vomp_run.py` | the edge of VoMP's 64^3 grid |
| `FIELDS` | (`youngs_modulus_pa`, `youngs_modulus`), (`poisson_ratio`, `poisson_ratio`), (`density_kg_m3`, `density`) | `harpor/physics/vomp_run.py` | summary key and array name of each material value |
| `LINK_NAME` | `[\w .-]+`, no leading dot | `harpor/physics/align.py` | the characters of a link name (`safe_links`) |
| `cone_deg` | 40 degrees | `harpor/physics/align.py` | faces within this angle of the camera's up count as near-horizontal |
| `plane_deg` | 10 degrees | `harpor/physics/align.py` | normals within this angle of the estimate form the dominant plane |
| normals refits | 5 | `harpor/physics/align.py` | iterations of `up_from_normals` |
| `down_w` | (0, 1, 0) | `harpor/physics/align.py` | the camera's down in W |
| wrapper node | `gravity_align` | `harpor/physics/align.py` | the new root node that holds `T_s_from_w` |
| `CAMERA_UP` | (0, −1, 0) | `harpor/webapp/physics_auto.py` | view 0's own up in W |
| `MAX_TILT_DEG` | 45 degrees | `harpor/webapp/physics_auto.py` | largest plane tilt from the reference up |
| `MAX_TILT_WIDE_DEG` | 75 degrees | `harpor/webapp/physics_auto.py` | largest tilt when the plane holds at least half of the points |
| RANSAC iterations | 3000 | `harpor/webapp/physics_auto.py` | `plane_ransac` triples |
| RANSAC sample | 20000 points, seed 0 | `harpor/webapp/physics_auto.py` | `plane_ransac` subsample |
| degenerate triple | cross product norm under 1e-12 | `harpor/webapp/physics_auto.py` | triples that give no plane |
| band | 0.02 to 0.12 of the image diagonal | `harpor/webapp/physics_auto.py` | distance from the mask of the support points |
| confidence floor | 30th percentile | `harpor/webapp/physics_auto.py` | lowest DA3 confidence of a support point |
| minimum points | 50 | `harpor/webapp/physics_auto.py` | fewer points give the cameras' up |
| plane tolerance | 1% of the median depth | `harpor/webapp/physics_auto.py` | RANSAC inlier distance |
| inlier share | 0.3 | `harpor/webapp/physics_auto.py` | smallest share of points on the plane |
| object above share | 0.5 | `harpor/webapp/physics_auto.py` | smallest share of object points on or above the plane |
| mean-up norm floor | 1e-6 | `harpor/webapp/physics_auto.py` | `cameras_up` falls back to `CAMERA_UP` below it |
| `resolution` | 64 | `harpor/physics/material_transfer.py` | voxels on the longest side of the final mesh or link |
| percentile epsilon | 1e-12 | `harpor/physics/material_transfer.py` | subtracted in `weighted_percentile` |
| box inertia | M/12 (hy^2 + hz^2) per axis | `harpor/physics/mass.py` | each voxel's own inertia |
| `MAX_VIEWS` | 4 | `harpor/physics/estimate.py` | photos in the estimate grid |
| `FRICTION_RANGE` | (0.01, 2.0) | `harpor/physics/estimate.py` | allowed friction and bounds |
| `TEXT_FIELDS` | material 200, reason 2000 characters | `harpor/physics/estimate.py` | kept length of each string |
| `FIELDS` | material, friction, friction_low, friction_high, reason | `harpor/physics/estimate.py` | the answer's fields |
| bound certainty | 90 percent | `harpor/physics/estimate.py` | the prompt's confidence for the bounds |
| `AGENTS` | astra, opus, fable | `harpor/webapp/estimate_step.py` | the agents that the stage takes |
| `COLUMNS` | 2 | `harpor/webapp/estimate_step.py` | columns of the photo grid |
| `TILE` | 1024 px | `harpor/webapp/estimate_step.py` | each photo fits into this square |
| `IMAGE_SIDE` | 2048 px | `harpor/webapp/estimate_step.py` | long side of the image sent to the model |
| `ADDED` | friction, estimate | `harpor/webapp/estimate_step.py` | the summary keys that the stage writes |
| attempts | 2 | `harpor/webapp/estimate_step.py` | one retry after an invalid answer |
| `OPENAI_URL` | `https://api.openai.com/v1/responses` | `harpor/agent/vlm.py` | the Responses API endpoint |
| `OPUS_BETAS` | [`server-side-fallback-2026-07-01`] | `harpor/agent/vlm.py` | the beta of the refusal fallback |
| `EFFORT` | high | `harpor/agent/vlm.py` | default effort of one request |
| `MAX_TOKENS` | 64000 | `harpor/agent/vlm.py` | Astra's reasoning and answer |
| `CLAUDE_MAX_TOKENS` | 64000 | `harpor/agent/vlm.py` | Claude's thinking and answer |
| `STREAM_TRIES` | 2 | `harpor/agent/vlm.py` | tries of a Claude stream that breaks off |
| `IMAGE_SIDE` | 1024 px | `harpor/agent/vlm.py` | default long side of `jpeg` |
| `TIMEOUT_S` | 300 s | `harpor/agent/vlm.py` | one read of Claude's stream |
| `ASTRA_TIMEOUT_S` | 1200 s | `harpor/agent/vlm.py` | Astra's request |
| client retries | 2 | `harpor/agent/vlm.py` | `max_retries` of the anthropic client |
| `CODEX_MODEL`, `CLAUDE_MODEL`, `FABLE_MODEL` | `gpt-6.2-astra`, `claude-opus-5-5`, `claude-fable-5-2` | `harpor/agent/tools.py` | the model IDs |
| `OMEGA` | 2π × 5 rad/s | `harpor/physics/mjcf.py` | natural frequency of a joint on its position actuator |
| `FREE_TAU` | 100 s | `harpor/physics/mjcf.py` | free hinge damping is I divided by this time |
| `EFFORT` | 100 N m | `harpor/physics/mjcf.py` | motor torque range of a free hinge, the URDF effort |
| `WHEEL_TILT` | 30 degrees | `harpor/physics/mjcf.py` | largest axle tilt of a wheel |
| `WHEEL_RADIUS_SHARE` | (0.7, 1.15) | `harpor/physics/mjcf.py` | axle height over the lowest point, as a share of the wheel's radius |
| `WHEEL_SIDES` | 30 | `harpor/physics/mjcf.py` | sides of the prism of a wheel cylinder |
| `WHEEL_TREAD_SHARE` | 0.1 | `harpor/physics/mjcf.py` | largest width of a wheel cylinder, as a share of its radius |
| `WHEEL_ROUND` | 0.1 | `harpor/physics/mjcf.py` | roundness tolerance of a raised wheel |
| `HULL_CACHE` | `HARPOR_HULL_CACHE` | `harpor/physics/mjcf.py` | name of the hull cache variable |
| CoACD threshold, seed | 0.05, 0 | `harpor/physics/mjcf.py` | defaults of `convex_parts` |
| start offset | 0.005 m | `harpor/physics/mjcf.py` | gap between the lowest hull and the floor |
| torsional, rolling friction | 0.005, 0.0001 | `harpor/physics/mjcf.py` | second and third friction values of every collision geom and the floor |
| visual group, collision group | 2, 3 | `harpor/physics/mjcf.py` | MuJoCo geom groups |
| joint damping share | 0.2 | `harpor/physics/mjcf.py` | joint damping as a share of kv |
| touch tolerance | 0.001 m | `harpor/physics/mjcf.py` | distance at which two hulls touch |
| wheel half extent floor | 0.002 m | `harpor/physics/mjcf.py` | smallest half extent of a wheel along its axle |
| wheel percentiles | 98th for the radius, 2nd and 98th for the extent | `harpor/physics/mjcf.py` | robust wheel measures |
| visual minimum | 4 distinct vertices, area 1e-12 m^2 | `harpor/physics/mjcf.py`, `harpor/physics/usd.py` | smaller primitives are skipped |
| probe angle | π/2 | `harpor/physics/mjcf.py` | probe of an unlimited hinge |
| `--name` default | `object` | `harpor/physics/mjcf.py` | model name |
| `FULL_TURN_TOL` | 0.01 rad | `harpor/parts/joints.py` | a revolute range of 2π minus this is a full turn |
| `SIZE_RATIO` | (0.5, 2.0) | `harpor/agent/controller.py` | the size rule of an agent delivery |
| size side cutoff | 1% of the longest side | `harpor/agent/controller.py` | thinner sides are left out of the size rule |
| `MIN_IOU` | 0.5 | `harpor/webapp/steps.py` | the agent stage skips below this mean mask IoU |
| `NO_KEY_SKIP` | "turned off: the friction needs the job's model and API key" | `harpor/webapp/steps.py` | skip note of estimate, mjcf, usd and urdf without an agent |
| URDF limit | effort 100, velocity 1 | `harpor/physics/urdf.py` | the limit element of a revolute or prismatic joint |
| gravity | 9.81 m/s^2 along −z | `harpor/physics/usd.py` | the USD physics scene |
| ground | 20 × 20 × 0.1 m, top at z = 0 | `harpor/physics/usd.py` | the USD ground box |
| lights | sun 3000, sky 500 | `harpor/physics/usd.py` | USD light intensities |
| restitution | 0 | `harpor/physics/usd.py` | the USD physics material; an assumption |
| `NAME` | `object` | `harpor/physics/sim_check.py` | model name of the joint execution |
| `DENSITY` | 1000 kg/m^3 | `harpor/physics/sim_check.py` | median density of the stub summary |
| `FRICTION` | 0.6 | `harpor/physics/sim_check.py` | friction of the joint execution and the settling model |
| `LEG_S`, `HOLD_S`, `STATE_S` | 1.0 s, 0.25 s, 0.25 s | `harpor/physics/sim_check.py` | ramp, hold and state interval |
| `ANGLE_TOL`, `DIAG_TOL` | 5 degrees, 0.005 | `harpor/physics/sim_check.py` | endpoint tolerance of a hinge, and of a slide as a share of D |
| render size | 400 × 300 px | `harpor/physics/supervise.py` | frame size of the judge's clips |
| camera | distance 2.5 × extent, at least 0.2 m, azimuth 135, elevation −25 degrees | `harpor/physics/supervise.py` | view of the judge's frames |
| settling | 13 states over 3 s | `harpor/physics/supervise.py` | the settling record |
| clips | 250 ms per frame, 4 frames per sheet row | `harpor/physics/supervise.py` | GIF timing and contact sheet |
| `TIMEOUT_S`, `PER_JOINT_S` | 600 s, 60 s | `harpor/agent/physics_review.py` | time of the supervise run, plus per joint past the fourth |

## Commands

| Command | Runs in | What it does |
|---|---|---|
| `cd $G/VoMP && python $C/harpor/physics/vomp_run.py --glb J/run/canonical.glb --out J/run/vomp --opaque-input` | `envs/vomp11`, GPU | predicts VoMP materials on the canonical mesh |
| `python -m harpor.webapp.physics_auto align --job J` | `envs/sam3d` | the align stage: GLB choice, up hint, alignment and material transfer |
| `python -m harpor.physics.align --glb IN.glb --out OUT.glb --up-near X,Y,Z [--links-out DIR]` | `envs/sam3d` | writes the GLB in frame S and its report |
| `python -m harpor.webapp.estimate_step --job J --key-file F --agent AGENT [--effort E]` | `envs/sam3d` | asks the job's model for the friction |
| `python -m harpor.physics.mjcf --glb G --summary S --out D [--name N] [--friction F] [--coacd-threshold T] [--fixed-base]` | `envs/mujoco` | writes and compiles the MuJoCo model |
| `python -m harpor.physics.usd --glb G --summary S --mjcf M --out D --name N [--friction F]` | `envs/mujoco` | writes and reopens the USD asset and scene |
| `python -m harpor.physics.urdf --glb G --summary S --mjcf M --out D --name N` | `envs/mujoco` | writes and parses the URDF |
| `python -m harpor.physics.sim_check --glb model.glb --out D --asset-sha SHA [--intervals F] [--summary F]` | `envs/mujoco` through `HARPOR_MUJOCO` | executes each hinge and slide of a candidate |
| `python -m harpor.physics.supervise --glb G --materials D --out D --asset-sha SHA [--intervals F]` | `envs/mujoco` through `HARPOR_MUJOCO` | renders the settling and joint frames for the judge |
| `python -m mujoco.viewer --mjcf DIR/scene.xml` | `envs/mujoco` | opens the MuJoCo model in the viewer |

## Terms

| Term | Meaning |
|---|---|
| frame S | the gravity frame: z up, footprint centered on the origin, bottom at z = 0, long horizontal side on x |
| canonical Blender frame | the frame of `run/canonical.glb` after Blender's stock glTF import, in canonical units |
| up hint | a direction in W that picks which object axis is up |
| reference up | the mean up of all DA3 cameras, in view 0's camera frame |
| support plane | the plane under the object in view 0's DA3 points |
| footprint | the vertices seen from above; its minimum-area rectangle sets x |
| prediction set | VoMP's voxel centers in W with E, nu and rho |
| occupied voxel | a voxel of the filled voxelization of a mesh |
| link GLB | one mesh node of an aligned GLB, written as its own rigid GLB |
| free hinge | a hinge whose range spans a full turn; the exports let it turn freely |
| wheel | a free-hinge link that collides as a narrow cylinder on its axle |
| raised wheel | a round wheel whose axle lies over 1.15 radii above the object's lowest point |
| loose link | a link without a joint; the exports weld it to its holder or the root |
| excluded pair | two links whose contacts the model turns off |
| touch pair | two links whose hulls lie within 1 mm at rest |
| hull inertial | a link inertial from its hulls filled at the median density |
| start height | `start_z` (z0): the height at which the model starts above the floor |
| D | the diagonal of the GLB's bounding box in `sim_check` |
| tracking finding | a joint that ends a leg further than the tolerance from its target |
| unstable finding | a joint past its limits by more than the tolerance, a state that is not finite, or a MuJoCo warning |
| settling | 3 s of the model under gravity on the floor, filmed for the judge |
| `glb_rule` | the reason why physics uses its GLB, in `physics/up.json` |
| size rule | `controller.check_size`: a delivery fails when every side is over 2 times or under 0.5 times the start GLB's side |

## README and code differences

- README note 7 (line 936) gives the job order `sam3d → vomp → place → agent → align → estimate → mjcf → usd → urdf`.
  The code also has `propose` and `parts` between `place` and `agent`, and `turntable` and `package` after `urdf`
  (harpor/webapp/steps.py:67-68). `propose` and `parts` skip for a rigid object.
- README note 7 (lines 955-956) says that the estimate request runs at effort high. The code passes the job's effort
  when `job.json` sets one (harpor/webapp/steps.py:281, harpor/webapp/estimate_step.py:138-155). High is only the
  default, and max becomes xhigh for Astra (harpor/agent/vlm.py:131-133).
- README note 7 (line 1018) says that the MJCF step compiles the scene and checks the body's mass and inertia. The code
  only records the root body's compiled values in `mjcf.json` `compiled` and compares nothing
  (harpor/physics/mjcf.py:734-753). For an articulated model these values belong to the root link only.
- README note 7 (line 1050) says "Every model is one rigid body", and lines 1045-1048 describe a URDF with one link.
  The code builds one body, link or Xform per part for a GLB with joints (harpor/physics/mjcf.py:594-682,
  harpor/physics/usd.py:231-304, harpor/physics/urdf.py:166-204). Note 10's Export paragraph describes this.
- README note 7 (lines 1040-1041) says that a primitive without a texture gets the mean vertex colour. The code takes
  `baseColorFactor` first, the mean vertex color only for a vertex-colored primitive without a factor, else white
  (harpor/physics/usd.py:317-321, harpor/physics/mjcf.py:243-248).
- README note 7 (line 982) says that Linux headless rendering uses `MUJOCO_GL=egl` by default. The code sets the
  variable only for the `supervise` subprocess, and only when it is unset (harpor/agent/physics_review.py:229-230).
- README note 10 "Wheels" (lines 2210-2216) and "Raised wheels and the push" (lines 2234-2241) describe
  `supervise.roll` and `supervise.HOLD_TAU`. harpor/physics/supervise.py has neither. README lines 2249-2251 record
  their removal on 2026-12-01.

## Open questions

- The repository does not spell out the name VoMP. The chapter describes VoMP as NVIDIA's model for volumetric
  mechanical properties (clone github.com/nv-tlabs/VoMP, weights `nvidia/PhysicalAI-Simulation-VoMP-Model`).
- The contents of `run/vomp/work/` and `run/vomp/materials.npz` come from VoMP's own code (`get_mesh_materials`,
  `save_materials`). The chapter repeats the `vomp_run.py` docstring and cannot verify them in this repository.
- How VoMP rejects a transmissive material (an error or a wrong prediction) is not visible in HARPOR's code.
- The code gives no reason why the URDF holds no friction. The chapter adds that the standard URDF link has no
  friction field.
- `up_from_normals` does not guard a mesh without any face within 40 degrees of the camera's up. The normals estimate
  is then not a number. No test covers this case, so the chapter does not describe it.
- `mass_properties` divides by the total mass, so densities that are all 0 give a COM that is not a number. No code
  path guards this case.
- The re-cook of hulls by omni.physx (over 64 polygons, 0.3 to 4 mm inward) is a module docstring statement about
  Isaac Sim. This repository cannot verify it.
- The behavior of the server-side refusal fallback (another model answers a declined request) comes from README
  note 5. `vlm.py` only sets the beta and `fallbacks`, and it raises `SystemExit` when the final stop reason is
  `refusal`.
