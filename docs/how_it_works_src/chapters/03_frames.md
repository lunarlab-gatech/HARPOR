# Coordinate frames and shared helpers

This chapter describes the coordinate frames that the stages share and the camera conventions of every file that
holds a camera. The chapter also describes two small modules that many stages import: `harpor/frames.py` for frames
and `harpor/fileio.py` for files. One section covers the conversion of a SAM 3D mesh into frame W in
`harpor/stage_a/place.py`. The chapter "Stage A: masks, views, depth, MV-SAM3D and placement" describes how the
placement uses that conversion.

The chapter uses a few names of models and formats. SAM 3D Objects and its multi-view variant MV-SAM3D come from the
Segment Anything Model (SAM) family, and they build the mesh. Depth Anything 3 (DA3) gives the cameras and the depth.
VoMP v1.1 predicts material properties for each voxel of the mesh. A GL Transmission Format (glTF) scene stores meshes
in fixed axes, and a GLB file is the binary form of such a scene.

The physics stages write the MuJoCo model format (MJCF), Universal Scene Description (USD) and Unified Robot
Description Format (URDF). MuJoCo (Multi-Joint dynamics with Contact) is the simulator that tests these models. Light
detection and ranging (LiDAR) gives the metric scale when a capture has it.

## The frames at a glance

HARPOR uses five frames. Frame W follows the camera convention of OpenCV (Open Source Computer Vision Library). The
table lists the frames, and the sections below describe each one.

| Frame | Axes | Origin | Where it appears |
|---|---|---|---|
| W | x right, y down, z forward: the OpenCV camera of input view 0 | the optical center of view 0 | `posed.glb`, `cameras.json`, `placement.json`, `parts.json`, joints, the agent session |
| glTF axes | y up | the origin of the file | every GLB that HARPOR writes or reads |
| S | z up, footprint centered on the origin, bottom at z = 0, long side on x | the center of the footprint at floor height | `physics/aligned.glb`, the MJCF, USD and URDF models |
| SAM 3D canonical frame | z up | the origin of the generated object | the mesh that MV-SAM3D returns |
| PyTorch3D camera axes | x left, y up, z forward | the camera center | the pose in `run/pose.json` |

## Frame W

**Frame W** is the world frame of a job. W is the OpenCV camera frame of input view 0. The x axis points right in the
image, and the y axis points down. The z axis points forward along the optical axis. The origin is the
optical center of view 0. Every posed mesh, camera, joint and LiDAR point of a job uses W, from the placement to the
result of the agent.

W comes from the cameras of DA3. `mvsam3d.cameras` writes the world-to-camera matrix of each view relative to view 0:

```
w2c_n = E_n @ inv(E_0)
```

Here `E_n` is the 3×4 extrinsic matrix of view n from DA3, completed to 4×4 with the row (0, 0, 0, 1). The matrix of
view 0 is therefore the identity, and the camera frame of view 0 is W. The chapter "Stage A: masks, views, depth,
MV-SAM3D and placement" describes the views and `run/cameras.json`.

The unit of W is the unit of DA3's depth. `harpor/frames.py` states that W is metric when the depth is metric. Without
LiDAR, `run/placement.json` names the unit `DA3 units (meters)`. With LiDAR, the `select` stage rescales the DA3
output to meters, and `placement.json` names the unit `meters (LiDAR scale applied in select)`. The web app always
tells the agent that the unit is meters, because `agent_step` calls `prepare_session` with `metric=True`. The chapter
"Metric scale from LiDAR" describes the scale.

W is not aligned with gravity, because the camera of view 0 can tilt. The align stage finds the up direction of the
object and moves the mesh into frame S. That stage signs the up axis against the +y axis of W, which is the down
direction of the camera.

## The glTF axes and the mapping to W

A GLB file stores vertices in glTF axes, in which +y points up. HARPOR writes W points into a GLB with the convention
of Prompt 2 of the GATOR paper:

```
(x, y, z)_W = (x, -z, y)_glTF
```

Per axis, the rule reads x_W = x_glTF, y_W = −z_glTF and z_W = y_glTF. Blender's stock glTF importer applies the same
mapping when it turns glTF's y up into Blender's z up. After an import into Blender, the Blender world coordinates of
a vertex therefore equal its W coordinates. The input cameras of a job then apply in Blender as they are, with no
extra turn.

The matrix `W_FROM_GLTF` holds the rule for column vectors:

```
W_FROM_GLTF = [[1, 0,  0],
               [0, 0, -1],
               [0, 1,  0]]
```

The matrix is a rotation of +90° about the x axis, with determinant 1. The inverse of the matrix is its transpose,
`GLTF_FROM_W`, which maps (x, y, z)_W to (x, z, −y)_glTF. For example, the glTF point (1, 2, 3) is the W point
(1, −3, 2).

The mapping has one visible effect. A plain glTF viewer shows y_glTF as up. In `posed.glb`, y_glTF holds z_W, the
forward axis of the camera of view 0. A plain viewer therefore shows the posed mesh with the viewing direction of
view 0 pointing up. The GLB of frame S stands upright in such a viewer, because S puts z up and glTF stores that axis
as y.

## Frame S

**Frame S** is the gravity-aligned frame of the physics stages. `harpor.physics.align` defines S. In S, z points up,
and the footprint is centered on the origin. The bottom lies at z = 0, and the longest horizontal side lies along x. The
align stage writes `physics/aligned.glb` in S, and `physics/aligned.json` holds the transform `T_s_from_w`.

S exists for two consumers. VoMP renders with Blender's +z as image up, and MuJoCo expects +z up. In glTF axes, S is
y up, and Blender's stock importer turns that axis back into z up. The numbers that Blender shows after an import are
therefore S coordinates. The chapter "Physical properties and simulation models" describes how the align stage finds
the up axis and the long side.

Two functions use the frame constants for S. `align.gltf_matrix` writes `T_s_from_w` in glTF axes as
`G @ T_s_from_w @ G.T`, where the 3×3 block of G is `GLTF_FROM_W`. The function stores that matrix in column-major
order in a new root node, `gravity_align`. `mjcf.load_s` reads a GLB with `W_FROM_GLTF`, as the stock importer does,
and the numbers that result are S coordinates.

## The SAM 3D canonical frame and the PyTorch3D camera axes

SAM 3D Objects and MV-SAM3D generate a mesh in a **canonical frame** with z up. The function `to_glb` of SAM 3D turns
the canonical frame into glTF y up when it writes the mesh. HARPOR stores that mesh as `run/canonical.glb`. The
`vomp` stage reads this first mesh, before the placement and before the agent.

MV-SAM3D also returns a pose that maps the canonical mesh into the camera of view 0. The pose has a rotation as a
quaternion (w, x, y, z), a translation and a scale. The `sam3d` stage stores the pose in `run/pose.json` as
`rotation_wxyz`, `translation` and `scale`. The `frame` key of that file reads
`canonical -> view 0 camera, PyTorch3D axes, row vectors (note 1)`, followed by the unit.

The **PyTorch3D camera axes** differ from OpenCV in two axes. In PyTorch3D, x points left, y points up and z points
forward. A multiplication by (−1, −1, 1) turns PyTorch3D camera coordinates into OpenCV coordinates, and the same
multiplication turns them back. The pose uses the units of the pointmaps of DA3.

PyTorch3D applies transforms to row vectors. SAM 3D applies `Transform3d().scale(s).rotate(R).translate(t)`, which
maps a row vector p to `(p * s) @ R + t`. The rotation therefore multiplies from the right with R and not with the
transpose of R. The section on `harpor/stage_a/place.py` below gives the full conversion.

## Camera conventions

### The intrinsic matrix K

Every camera has an intrinsic matrix K in pixels:

```
K = [[fx,  0, cx],
     [ 0, fy, cy],
     [ 0,  0,  1]]
```

The values fx and fy are the focal lengths in pixels, and (cx, cy) is the principal point. `frames.project` uses fx,
fy, cx and cy, and ignores the skew entry K[0, 1]. The Blender cameras of the reviews also assume that fx equals fy.

### World-to-camera matrices

Every camera pose is an OpenCV **world-to-camera matrix** `w2c`, a 4×4 matrix that acts on column vectors:

```
w2c = [[R, t],          p_cam = R @ p_W + t
       [0, 1]]
```

R is a 3×3 rotation, and t is a translation. The camera looks along its +z axis, with x right and y down in the image.
The center of the camera in W is C = −R^T t. A point lies in front of the camera when its z_cam is positive.

### Column vectors and row vectors

Matrices act on column vectors. Point arrays have the shape (..., 3) and hold one point per row, as row vectors. A
rotation R therefore applies to a point array P as `P @ R.T`. A 4×4 transform T applies as
`P @ T[:3, :3].T + T[:3, 3]`. Both forms give the same numbers, because (R p)^T = p^T R^T.

The pose of SAM 3D is the one exception. Its rotation acts on row vectors from the right, as the section on
`place.py` describes.

### Pixel centers at integer coordinates

Pixel centers sit at integer coordinates. Pixel (0, 0) covers the square [−0.5, 0.5] × [−0.5, 0.5]. An image of
width w spans u from −0.5 to w − 0.5, and its center lies at u = (w − 1)/2. The synthetic cameras of the tests put the
principal point at ((w − 1)/2, (h − 1)/2), the center of the image in this convention.

A resize by the factor s moves a pixel coordinate u to u' = (u + 0.5) × s − 0.5. The rule keeps the image edges at
−0.5 and w' − 0.5. The same rule moves the principal point to cx' = (cx + 0.5) × s − 0.5, while fx' = fx × s. The rule
appears in five places.

- `mvsam3d.cameras` scales the K of DA3 from the processing size of DA3 to the size of each image.
- `place.silhouette` draws the silhouette of a mesh into a downscaled copy of the photo.
- `frames.crop_intrinsics` adds a crop to the resize.
- `crop_camera` in `harpor/agent/blender/crop.py` uses the rule with one scale for both axes, for the crops of the
  review sheet.
- `render_common.place_camera` puts the image center of a Blender camera at ((width − 1)/2, (height − 1)/2).

### Cameras in Blender

`place_camera` in `harpor/agent/blender/render_common.py` turns an OpenCV camera into a Blender camera. The world
matrix of the Blender camera is `inv(w2c) @ diag(1, -1, -1, 1)`. The flip of y and z turns the OpenCV camera axes
into Blender camera axes. A Blender camera looks along its local −z axis with +y up. The function uses a
sensor width of 36 mm with horizontal fit:

```
lens    = fx * 36 / width
shift_x = -(cx - (width - 1) / 2) / width
shift_y =  (cy - (height - 1) / 2) / width
```

Blender world coordinates equal W coordinates after the stock glTF import. The input cameras of a job therefore need
no further change. The chapter "The agent's helper commands and Blender scripts" describes the reviews.

### The files that hold cameras and frames

| File | Keys | Content |
|---|---|---|
| `J/run/cameras.json` | `name`, `K`, `w2c`, `width`, `height`, `image`, `mask` | one entry per view, `K` 3×3 at the image size, `w2c` 4×4 relative to view 0 |
| `J/run/pose.json` | `rotation_wxyz`, `translation`, `scale`, `frame` | the pose of MV-SAM3D from the canonical frame to the camera of view 0, in PyTorch3D axes |
| `J/run/placement.json` | `frame_W`, `glb_axes`, `units`, `metric_scale`, `pose`, `pose_mvsam3d`, `posed_extent_W`, `posed_center_W` | the frame texts, the poses and the size and center of the posed mesh in W |
| `J/agent/s/work/input/manifest.json` | `frame`, `glb_axes`, `w_from_gltf`, `cameras`, `units`, `views` | the frame texts for the agent, the matrix `W_FROM_GLTF` and the `K` and `w2c` of each view |
| `J/run/parts.json` | `frame` | the value `W` |
| the joint specs in the node extras of a GLB | `frame` | `W` or `S` |

In `placement.json`, `frame_W` names the OpenCV camera of view 0 and the unit. `glb_axes` repeats the Prompt 2 rule for
the vertices of `posed.glb`. In the agent's manifest, `cameras` states that `K` and `w2c` follow OpenCV with column
vectors and pixel centers at integer coordinates. `units` reads `meters`, or
`relative: one unknown scale shared by all views` for a session without a metric scale. The chapter "Stage B: the
agent session" describes the manifest.

## The functions of harpor/frames.py

`harpor/frames.py` holds the frame constants and six small functions. The module imports only numpy. Its docstring
states the conventions of this chapter: frame W, the glTF mapping, the OpenCV cameras, the pixel centers and the row
vectors.

### W_FROM_GLTF and GLTF_FROM_W

`W_FROM_GLTF` is the 3×3 matrix [[1, 0, 0], [0, 0, −1], [0, 1, 0]] of Prompt 2. `GLTF_FROM_W` is its transpose,
[[1, 0, 0], [0, 0, 1], [0, −1, 0]]. Both matrices act on column vectors. `controller.prepare_session` writes
`W_FROM_GLTF` into the agent's manifest as `w_from_gltf`.

### rotate(R, p)

`rotate(R, p)` returns `np.asarray(p) @ np.asarray(R).T`. The function applies a 3×3 matrix R to row-vector points of
shape (..., 3). The result has the shape of p, and a single point of shape (3,) works too.

### gltf_to_w(p) and w_to_gltf(p)

`gltf_to_w(p)` returns `rotate(W_FROM_GLTF, p)`, which maps (x, y, z) to (x, −z, y). `w_to_gltf(p)` returns
`rotate(GLTF_FROM_W, p)`, which maps (x, y, z) to (x, z, −y). The two functions are inverse to each other.

`mvsam3d.place` writes `posed.glb` with `w_to_gltf`. `parts.vote.load_mesh` and `physics.align.load_w` read GLB
vertices into W with `gltf_to_w`. `physics.material_transfer` calls `w_to_gltf` before it maps the voxel centers of
VoMP. The fake agent and the test fixtures use both functions.

### rigid(R, t)

`rigid(R, t)` returns a 4×4 matrix with R in the upper left block and t in the last column. The last row is
(0, 0, 0, 1). `physics.align` builds `T_s_from_w` with this function.

### transform_points(T, p)

`transform_points(T, p)` returns `p @ T[:3, :3].T + T[:3, 3]`. The function applies a 4×4 transform to row-vector
points. The function reads only the upper three rows of T and makes no perspective division. The function therefore
suits rigid and affine transforms.

`frames.project` uses the function for the camera transform. `agent.lidar_geometry` moves the LiDAR returns and the
sensor origin of each view from the camera to W with it. `physics.material_transfer` moves the voxel centers with it,
and the LiDAR fixture of the tests uses it throughout.

### project(p_world, K, w2c)

`project` projects world points with an OpenCV camera. The function runs three steps.

1. The function computes `p_cam = transform_points(w2c, p_world)`.
2. The function takes z = `p_cam[..., 2]`, the depth along the optical axis.
3. The function computes u = fx × x / z + cx and v = fy × y / z + cy.

The function returns the pixel coordinates with shape (N, 2) and the depths with shape (N,). The function silences the
warnings of the division, so a point at z = 0 gives an infinite or undefined coordinate. A point behind the camera,
with z < 0, still gets pixel coordinates. The caller must therefore test z. The face-id renders of the face vote,
`harpor.parts.render.face_ids`, keep only faces whose three vertices have z > 1e-6 and finite coordinates.

### crop_intrinsics(K, box, out_size)

`crop_intrinsics` returns the intrinsics after a crop of `box = (x0, y0, x1, y1)` and a resize of the crop to
`out_size = (w, h)`. The box uses edge coordinates, in which pixel i covers [i, i + 1). The box (0, 0, W, H) is
therefore the whole image. K and the pixel coordinates keep the pixel centers at integers.

```
sx  = w / (x1 - x0)                 sy  = h / (y1 - y0)
fx' = fx * sx                       fy' = fy * sy
cx' = (cx + 0.5 - x0) * sx - 0.5    cy' = (cy + 0.5 - y0) * sy - 0.5
```

A pixel center u lies at the edge coordinate u + 0.5. The crop subtracts x0, the resize multiplies by sx, and the final
−0.5 returns to center coordinates. The function copies K as float64 and changes only these four entries.
`harpor.parts.render.scaled` calls the function with the whole image as the box. That call scales a photo so that its
long side is at most 768 pixels.

### Callers of frames.py

| Name | Callers |
|---|---|
| `W_FROM_GLTF` | `controller.prepare_session` (the `w_from_gltf` of the manifest), `physics.mjcf.load_s` |
| `GLTF_FROM_W` | `physics.align.gltf_matrix` |
| `gltf_to_w` | `parts.vote.load_mesh`, `physics.align.load_w`, `agent.fake_agent`, tests |
| `w_to_gltf` | `stage_a.mvsam3d.place`, `physics.material_transfer`, `agent.fake_agent`, `tests/fake_steps.py`, `tests/lidar_fixture.py` |
| `rigid` | `physics.align` |
| `transform_points` | `frames.project`, `agent.lidar_geometry`, `physics.material_transfer`, `tests/lidar_fixture.py` |
| `project` | `parts.render.face_ids` |
| `crop_intrinsics` | `parts.render.scaled` |

`rotate` serves only `gltf_to_w` and `w_to_gltf`.

## The canonical-to-W conversion in place.py

`harpor/stage_a/place.py` holds pose and mask helpers for Stage A. This chapter covers its frame conversion: two
constants and two functions. The chapter "Stage A: masks, views, depth, MV-SAM3D and placement" covers the rest of the
module and the pose fit.

### The constants

| Name | Value | Meaning |
|---|---|---|
| `GLB_TURN` | [[1, 0, 0], [0, 0, −1], [0, 1, 0]] | the turn of SAM 3D's `to_glb` from z up to glTF y up, applied as V = v @ GLB_TURN |
| `P3D_TO_CV` | (−1, −1, 1) | the factor from PyTorch3D camera axes (x left, y up) to OpenCV axes (x right, y down) |

The turn `V = v @ GLB_TURN` maps the canonical point (x, y, z) to (x, z, −y), so the canonical z axis becomes the glTF
y axis. The undo step `v = V @ GLB_TURN.T` maps (X, Y, Z) back to (X, −Z, Y). `GLB_TURN` has the same numbers as
`W_FROM_GLTF`, so the undo step gives the same numbers as `frames.gltf_to_w(V)`. `P3D_TO_CV` is its own inverse.

### quat_wxyz_to_matrix(q)

`quat_wxyz_to_matrix(q)` takes a quaternion in the order (w, x, y, z) and divides it by its norm. The function then
returns the rotation matrix of the unit quaternion:

```
[[1 - 2(y^2 + z^2),  2(xy - zw),        2(xz + yw)      ],
 [2(xy + zw),        1 - 2(x^2 + z^2),  2(yz - xw)      ],
 [2(xz - yw),        2(yz + xw),        1 - 2(x^2 + y^2)]]
```

The docstring states that this matrix equals the matrix of `pytorch3d.transforms.quaternion_to_matrix`, in the
column-vector convention. SciPy orders a quaternion as (x, y, z, w), so a caller with a SciPy quaternion must reorder
the four numbers. A zero quaternion gives a division by zero and a matrix of not-a-number values.

### canonical_glb_to_w(V, pose)

`canonical_glb_to_w(V, pose)` takes the vertices V of a canonical GLB, in glTF axes, and a pose dictionary. The
function returns the vertices in frame W and runs five steps.

1. The function undoes the GLB turn with `v = V @ GLB_TURN.T`. The vertices v lie in the z-up canonical frame.
2. The function builds R with `quat_wxyz_to_matrix(pose["rotation_wxyz"])`.
3. The function reads the scale s from `pose["scale"]`. Three values give one scale per axis. Any other count uses
   the first value for all three axes.
4. The function reads the translation t from `pose["translation"]`, which must hold three values.
5. The function returns `((v * s) @ R + t) * P3D_TO_CV`.

The whole map in one line, with row vectors:

```
x_W = ((v * s) @ R + t) * (-1, -1, 1),    with v = V @ GLB_TURN.T
```

In column-vector form, the same map is x_W = D (R^T (S v) + t), with S = diag(s) and D = diag(−1, −1, 1). The
rotation acts as `p @ R` on row vectors, because SAM 3D applies `Transform3d().rotate(R)` to row vectors. In
column-vector terms, the rotation that SAM 3D applies is therefore R^T. The translation and the scale use the units of
the pointmaps. README note 1 states that this code mirrors `merge_glb_with_da3_aligned` of MV-SAM3D.

### A worked example

Take the canonical GLB vertex V = (0.1, 0, 0). The pose has the identity rotation (1, 0, 0, 0), the scale 2 and the
translation (0, 0, 3).

1. The undo step gives v = (0.1, 0, 0), because the turn leaves x unchanged.
2. The scale gives v * s = (0.2, 0, 0).
3. The identity rotation keeps the point, and the translation gives (0.2, 0, 3).
4. The factor (−1, −1, 1) gives x_W = (−0.2, 0, 3).

The point lies 3 units in front of the camera of view 0 and 0.2 units to the left in the image. The canonical +x axis
points left in this pose, because the x axis of PyTorch3D points left. `posed.glb` then stores the vertex as
`w_to_gltf(x_W)`, which is (−0.2, 3, 0).

### Callers of the conversion

- `mvsam3d.place` maps `run/canonical.glb` into W with `canonical_glb_to_w`. The stage fits the scale and the pose to
  the masks on that mesh. The stage then writes `run/posed.glb` as `frames.w_to_gltf(x_W)`.
- `mvsam3d.scaled_pose` and `mvsam3d.similar_pose` compute new poses whose `canonical_glb_to_w` gives a scaled or moved
  mesh. Both functions use the fact that `P3D_TO_CV` is its own inverse.
- `harpor.physics.material_transfer` maps the voxel centers of VoMP into W with
  `canonical_glb_to_w(frames.w_to_gltf(centers), pose)`. The chapter "Physical properties and simulation models"
  describes that transfer.

## README note 1 and the code

README note 1 holds the frame rules of the project. The list gives each statement of the note and what the code does.

1. The note defines frame W as the OpenCV frame of input view 0, with x right, y down and z forward, in meters.
   `harpor/frames.py` defines the same axes. The code treats the unit as meters, also without LiDAR, where the unit is
   the unit of DA3.
2. The note says that the pose maps the canonical frame to the camera of view 0. The pose uses PyTorch3D camera axes
   and the units of the pointmap. The conversion to W first undoes the GLB rotation with v = V @ A.T. Here A is
   [[1, 0, 0], [0, 0, −1], [0, 1, 0]].
3. The note continues the conversion with the scale, the rotation (quaternion w, x, y, z) and the translation as
   PyTorch3D row vectors. The last step multiplies by (−1, −1, 1). `place.canonical_glb_to_w` has the code, which mirrors
   `merge_glb_with_da3_aligned` of MV-SAM3D.
4. The note names `pose.json` and the `params.npz` of MV-SAM3D as the sources of the pose. The code reads the pose
   from the result of the MV-SAM3D pipeline and writes `run/pose.json`. No HARPOR code reads `params.npz`.
5. The note records that the convention passed the teddy smoke test on ICE, the Slurm cluster of the project.
6. The note says that the GLB of the agent uses the Prompt 2 convention (x, y, z)_W = (x, −z, y)_glTF. Blender's stock
   glTF import uses the same rule. HARPOR writes `frames.w_to_gltf(x_W)` as the GLB vertices, and `mvsam3d.place` does
   so for `posed.glb`.
7. The note says that the pose lives in the vertices. `posed.glb` has no node transform for the pose, and
   `placement.json` stores the pose and the frame. For MV-SAM3D runs, `placement.json["pose"]` is the fitted pose: the
   scale first, then the shift, the size and a small rotation. `pose_mvsam3d`, like `pose.json`, keeps the pose of
   MV-SAM3D itself.
8. The note warns that users of SAM 3D and MV-SAM3D report misaligned results. The first run must therefore inspect
   the overlay of the posed mesh on view 0. The `place` stage writes `run/overlay_<view>.png` for every view.

## The shared file helpers in harpor/fileio.py

`harpor/fileio.py` holds the file helpers that the stages, the web app and the agent's helpers share. The helpers read
and write JSON and text, replace files atomically and guard the private files of `~/.config/harpor`. The module uses
the standard library only, because the stages run in different environments.

### read_json(path)

`read_json(path)` returns the parsed JSON of the file, or `None`. The function returns `None` in three cases. The file
can be missing or unreadable (`OSError`). The text can fail to parse (`ValueError`). The nesting can be too deep for
the json module (`RecursionError`).

A file that holds the JSON value `null` also gives `None`. A caller therefore cannot tell that file from a missing
file.

### write_text(path, text, private=False)

`write_text` writes text atomically, so that a reader never sees a partial file. The function runs three steps.

1. The function names a temporary file `.NAME.XXXXXXXXXXXX` in the same folder. The twelve hexadecimal digits come
   from 6 random bytes.
2. The function creates that file with `O_WRONLY`, `O_CREAT` and `O_EXCL`, and it writes the text as UTF-8.
3. The function renames the temporary file to the path with `os.replace`.

The function follows these rules.

- The exclusive create fails on an existing name. The function therefore never writes through a symbolic link at the
  temporary name.
- `os.replace` swaps the name itself. The call replaces a symbolic link at the target path and does not follow it.
- The default mode is 0666 minus the umask, not the 0600 of `mkstemp`. The docstring gives the reason: the controller
  and the agent can then read each other's files when they run as different users.
- With `private=True`, the mode is 0600.
- The temporary file lies in the same folder, so the rename stays on one file system.
- The function calls no `fsync`. The rename protects readers and interrupted writers, and the code does not address a
  power failure.
- When the write itself fails, the temporary file stays behind, and the target keeps its old content.

### write_json(path, obj, private=False, indent=2)

`write_json` serializes obj with `json.dumps(obj, indent=indent)` and writes the text through `write_text`. The default
indent is 2, and the docstring notes that the files of the web app use 1. An object that JSON cannot hold raises
`TypeError` before the function creates any file. The old file then stays whole, and no temporary file remains.

### replace(path, save, /, *args, **kw)

`replace` calls `save(tmp, *args, **kw)` with a temporary path and then renames the temporary file to `path`. The
temporary name is `.tmp_NAME` in the same folder. A run that stops halfway therefore leaves the old file whole. The
path must be a `pathlib.Path`, because the function calls `path.with_name`.

- The temporary name ends with the original name and keeps its suffix. A saver that picks the format from the suffix,
  such as an image writer, therefore still works.
- The temporary name is fixed and not random. Two calls on the same path at the same time share one temporary file.
- When `save` fails, the temporary file stays behind. A later call on the same path reuses that name.

The callers of `replace` write masks, pools and NumPy archive (NPZ) files: `stage_a.sam3_masks`, `stage_a.part_masks`,
`parts.vote`, `webapp.views`, `webapp.lidar` and `agent.lidar_geometry`.

### config_dir()

`config_dir()` returns `Path.home() / ".config" / "harpor"`. The function reads the home folder at every call, because
the tests change `HOME`.

### private_folder(folder)

`private_folder(folder)` refuses a folder that is not private. The function reads the folder with `os.lstat`, so a
symbolic link counts as a link and not as its target. The function raises `SystemExit` in two cases.

| Case | Message |
|---|---|
| the folder is missing | `FOLDER is missing (mkdir -m 700 FOLDER)` |
| not a folder, another owner, or a permission bit for group or others | `FOLDER must be a folder of this user with mode 0700 (chmod 700 FOLDER)` |

The test is `mode & 0o077`, so a folder with mode 0500 also passes.

### read_private(path)

`read_private(path)` returns the bytes of a private file. The function runs four steps.

1. The function calls `private_folder` on the parent folder.
2. The function opens the file with `O_RDONLY`, `O_NOFOLLOW` and `O_NONBLOCK`. `O_NOFOLLOW` refuses a symbolic link.
   `O_NONBLOCK` keeps a first-in, first-out (FIFO) special file from blocking the open.
3. The function calls `fstat` on the open file descriptor. The file must be a regular file of this user, with no
   permission bit for group or others.
4. The function reads and returns the bytes.

The test and the read use one file descriptor. The file that the function tests is therefore the file that it reads.
Every refusal raises `SystemExit` with a message that names the path and the fix, never the content.

| Case | Message |
|---|---|
| the file is missing | `PATH is missing` |
| a symbolic link, or another error of the open | `PATH must be a file of this user with mode 0600 (chmod 600 PATH)` |
| not a regular file, another owner, or a permission bit for group or others | the same message |

The messages ask for mode 0600, but the test only forbids the bits of group and others. A file with mode 0400 also
passes.

### The private folder ~/.config/harpor

The folder `~/.config/harpor` holds the private files of HARPOR. In the docker image, `HOME` is `/data/home`. The
folder then lies in `$HARPOR_DATA/home/.config/harpor` on the host.

| File | Mode | Written by | Read by | Content |
|---|---|---|---|---|
| the folder itself | 0700, required for the key files | the server or `open_slurm.sh` when missing, or the user | `fileio.private_folder` | the files below |
| `webapp.json` | 0600 | `server.write_info` | `start_slurm.sh` | `node`, `port`, `token`, `url_path`, `slurm_job`, `slurm_node` |
| `openai.env` | 0600 | the user | `run.local_key` for `astra` | the line `OPENAI_API_KEY=...` |
| `anthropic.env` | 0600 | the user | `run.local_key` for `opus` and `fable` | the line `ANTHROPIC_API_KEY=...` |
| `webapp_forward_<port>` | the umask of the user | `open_slurm.sh` | `open_slurm.sh` | `LOCAL_PORT:NODE:PORT` of the last forward |

`server.write_info` creates the folder with mode 0700 when the folder is missing, and it uses an existing folder as it
is. The server writes `webapp.json` with `write_json(..., private=True, indent=1)`. The server deletes the file when
it stops, if the token in the file is still its own. A later start can replace the file in the meantime.

`run.local_key` reads a key file with `read_private`. The function takes the `OPENAI_API_KEY=` line for `astra` and
the `ANTHROPIC_API_KEY=` line for `opus` and `fable`. The function strips a leading `export ` and the quotes around the
value. The key must be one word of letters, digits, `-` and `_`, with at most 512 characters. Errors name the file
and the line, never the key. The chapter "The web app server, the job runner and the command line" describes the
terminal command.

### Callers of fileio.py

| Function | Callers |
|---|---|
| `read_json` | the web app (`steps`, `server`, `run`, `turntable`, `agent_step`, `demos`, `stray`, `estimate_step`, `lidar`) and the agent (`controller`, `evidence`, `validate`, `physics_review`, `lidar_geometry`) |
| `write_json` | most stages: the web app modules, the agent modules, `parts.propose`, `parts.vote`, `parts.stage` and `physics.supervise` |
| `write_text` | `agent.controller`, `agent.physics_review` |
| `replace` | `stage_a.sam3_masks`, `stage_a.part_masks`, `parts.vote`, `webapp.views`, `webapp.lidar`, `agent.lidar_geometry` |
| `config_dir` | `webapp.server`, `webapp.run` |
| `read_private` | `webapp.run.local_key` |

## Tests that cover this chapter

- `tests/test_place.py` verifies four points. `quat_wxyz_to_matrix` matches the rotation of SciPy for a random
  quaternion. An identity pose only undoes the GLB turn, scales, translates and flips the axes. A turn of +90° about z
  sends the canonical x axis to −y before the flip, which confirms the row-vector rule. `gltf_to_w` maps (1, 2, 3) to
  (1, −3, 2), the two mappings are inverse, and `W_FROM_GLTF @ GLTF_FROM_W` is the identity.
- `test_crop_intrinsics_moves_pixels_consistently` in `tests/test_parts_render.py` projects 20 points with K and with
  the result of `crop_intrinsics`. The new pixel coordinates must equal (u + 0.5 − x0) × sx − 0.5. The test uses the
  box (100, 50, 356, 306) and the output size 384 × 384.
- `tests/test_fileio.py` verifies four points. `config_dir` follows `HOME`. `write_json` gives a plain file the mode of
  a plain write and a private file the mode 0600. A failed serialization leaves the old file and no temporary file. `read_json` returns `None` for broken JSON, for a missing file and for a nesting of 100,000 levels. `replace`
  keeps the old file when the saver stops with `KeyboardInterrupt`.
- Many other tests build their scenes with these helpers. `tests/lidar_fixture.py` and `tests/fake_steps.py` write
  GLBs with `w_to_gltf`, and the LiDAR fixture moves its points with `transform_points`.
