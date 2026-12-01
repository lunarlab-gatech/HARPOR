# Stage A: masks, views, depth, MV-SAM3D and placement

Stage A turns the pool of frames into one textured mesh, placed in the camera frame of one chosen view. It starts after the `extract` stage (see the chapter "Inputs: video, rosbag and Stray Scanner"). It masks the object in every pool frame, estimates every camera and depth map, and chooses the views. It then builds the mesh from the chosen views with Multi-View SAM 3D (MV-SAM3D), and it fits the mesh to their masks. Stage B, the agent session, starts from the result (see the chapter "Stage B: the agent session").

Stage A works in two folders. The **pool folder** `J/pool` holds every pool frame that has a mask, under its pool name, such as `f00012`. The **run folder** `J/run` holds only the chosen views, numbered 0 to N − 1. View 0, the **anchor**, defines the world frame of everything after Stage A.

The world frame **W** is the OpenCV camera frame of view 0: x right, y down, z forward. Its unit is the unit of Depth Anything 3 (DA3), which is the meter for the metric model that HARPOR uses. When the `select` stage applies a scale from Light Detection and Ranging (LiDAR), the unit of W is the meter of that measurement. The chapter "Coordinate frames and shared helpers" gives the conventions of all frames.

## The stages

| Stage | Environment | Module | Done when |
|---|---|---|---|
| `masks` | `envs/sam3seg` | `harpor.stage_a.sam3_masks` | `J/scene/sam3_<slug>/sam3.json` exists |
| `prep` | `envs/sam3d` | `harpor.stage_a.mvsam3d prep` | `J/pool/prep.json` exists |
| `da3` | `envs/da3` | `harpor.stage_a.mvsam3d da3` | `J/pool/da3_output.npz` covers every image of `J/pool/input/images/` |
| `lidar` | `envs/web` | `harpor.webapp.lidar scale` | see the chapter "Metric scale from LiDAR" |
| `select` | `envs/web` | `harpor.webapp.views select` | `J/selection.json` has `"ok": true` and `J/run/da3_output.npz` exists |
| `sam3d` | `envs/sam3d` | `harpor.stage_a.mvsam3d sam3d` | `J/run/pose.json` exists |
| `vomp` | `envs/vomp11` | `harpor/physics/vomp_run.py` | see the chapter "Physical properties and simulation models" |
| `place` | `envs/sam3d` | `harpor.stage_a.mvsam3d place` | `J/run/placement.json` exists |

The stage list labels `masks`, `da3`, `sam3d` and `vomp` as GPU stages (`steps.GPU`). The `prep`, `select` and `place` stages use only the CPU. The job pauses for review after `select`, unless `job.json` `auto_continue` is true. The `masks`, `prep`, `da3` and `lidar` stages work on every pool frame. The `select` stage chooses the views, and `sam3d` and `place` work on the run folder.

## The stage scripts

Every stage runs as `bash -c SCRIPT` from `steps.command`, with `set -eo pipefail`, the root G, the job folder J and the repo C. The chapter "Inputs: video, rosbag and Stray Scanner" shows the script frame. The `masks` stage exports only `HF_HOME=$G/.cache/huggingface`. The `prep`, `da3`, `sam3d` and `place` stages export the Stage A environment, `steps.STAGE_A_ENV`.

| Variable | Value | Reason |
|---|---|---|
| `HF_HOME` | `$G/.cache/huggingface` | the Hugging Face (HF) cache with the weights |
| `TORCH_HOME` | `$G/.cache/torch` | the torch cache |
| `TORCH_EXTENSIONS_DIR` | `$G/.cache/torch_extensions` | keeps the nvdiffrast plugin build out of the home folder |
| `OMP_NUM_THREADS` | 16, unless the server's environment sets it | the CPU threads |
| `CONDA_PREFIX` | `$G/envs/sam3d` | SAM 3D's `notebook/inference.py` reads it at import |
| `CPATH`, `LIBRARY_PATH` | the CUDA headers and libraries of `envs/sam3d` | nvdiffrast compiles its plugin at first use |
| `PATH` | `$G/envs/sam3d/bin` first | the tools of `envs/sam3d` |

No stage sets `TORCH_CUDA_ARCH_LIST`. The nvdiffrast library clears it and builds its plugin for the visible GPUs. The environments themselves belong to another chapter (see the chapter "Installation, environments and deployment").

```
masks:  rm -f "$J/scene/sam3_<slug>/sam3.json"
        $G/envs/sam3seg/bin/python -m harpor.stage_a.sam3_masks \
          --scene "$J/scene" --prompt=<noun> [--pick f00012=1 ...]
prep:   rm -rf "$J/pool/input" "$J/pool/masks" "$J/pool/prep.json"
        $G/envs/sam3d/bin/python -m harpor.stage_a.mvsam3d prep \
          --scene "$J/scene" --mask-prompt sam3_<slug> --out "$J/pool"
da3:    $G/envs/da3/bin/python -m harpor.stage_a.mvsam3d da3 \
          --da3-root $G/Depth-Anything-3 --out "$J/pool"
select: $G/envs/web/bin/python -m harpor.webapp.views select --job "$J"
sam3d:  $G/envs/sam3d/bin/python -m harpor.stage_a.mvsam3d sam3d \
          --mv-root $G/MV-SAM3D --sam3d-root $G/sam-3d-objects --out "$J/run"
place:  $G/envs/sam3d/bin/python -m harpor.stage_a.mvsam3d place --out "$J/run"
```

The Python lines run as `cd $C && ...`. The `masks` stage removes `sam3.json` first, so that a failed run does not look done. It writes the prompt as `--prompt=<noun>` in one word, so that the parser never takes a noun such as `-cup` for an option. The `prep` stage removes the earlier pool images, masks and `prep.json`. A view that lost its mask therefore cannot stay in the pool. The module `mvsam3d.py` also runs outside the web app, on any scene folder, with the commands of its docstring.

The server's Start request takes the object noun, with 1 to 60 characters and at least one letter or digit. The runner stores the noun as `job.json` `prompt`, with its slug as `slug` (`sam3_masks.slug`). The chapter "The web app server, the job runner and the command line" describes the Start request.

## SAM 3 masks

The `masks` stage finds the object in every pool frame from the text prompt. It runs `harpor/stage_a/sam3_masks.py` in `envs/sam3seg`. The scene folder is `J/scene`, and its photos are the pool frames in `J/scene/images/`.

```
python -m harpor.stage_a.sam3_masks --scene DIR --prompt NOUN [--pick NAME=K ...]
```

| Flag | Default | Meaning |
|---|---|---|
| `--scene` | required | the folder with `images/` |
| `--prompt` | required | a short noun phrase |
| `--pick` | none, can repeat | `NAME=K`, `NAME=K,L` or `NAME=none` |

### The model

The step uses Segment Anything Model 3 (SAM 3), with the weights `facebook/sam3` from Hugging Face, through transformers 5.20.0. It loads `Sam3Model` and `Sam3Processor`, not `AutoModel`, because the config of `facebook/sam3` describes the video model. `AutoModel` would therefore load `Sam3VideoModel`. The model runs on CUDA when a GPU is present, else on the CPU. README note 2 gives the reason for transformers. Meta's own `sam3` package needs a GPU to build the model, and it does not declare all its dependencies.

The step records the revision of the weights. The revision is the name of the folder that holds the cached `config.json`, a snapshot folder of the Hugging Face cache. It also records the versions of transformers and torch, the device and the load time.

`Segmenter.each(image, prompts)` encodes each photo once for all prompts. For each prompt, it encodes the text and runs the model with the image features. With text alone, transformers skips the geometry encoder and so drops the classification (CLS) token that Meta's code always appends (transformers issue #49592). The step therefore adds one padding box, `[0.5, 0.5, 1.0, 1.0]` with label −10. The box makes the encoder run and append the CLS token, while the box itself stays masked out. According to README note 2, the top scores on real photos come much closer to those of Meta's code with this box.

The processor's `post_process_instance_segmentation` then gives the instances, with a score threshold of 0.5 and a mask threshold of 0.5, at the photo's size. The step sorts the instances by score, highest first. Each instance has a score, a box in pixels as x0, y0, x1, y1, and a boolean mask.

### The prompt and its slug

The output folder is `DIR/sam3_<slug>`. The **slug** is the prompt in lower case, with one `_` for each run of characters outside `a-z` and `0-9`. The slug has no `_` at either end. For example, "Coffee cup" gives `sam3_coffee_cup`. A prompt without letters or digits stops with `prompt '<prompt>' has no letters or digits`.

### Instances and picks

The step numbers the instances of a photo by score, from 0 for the highest. By default, the mask of a photo is instance 0, and the record says `"pick": "top_score"`. The flag `--pick NAME=K` takes instance K of photo NAME instead. `NAME=K,L` takes the union of K and L, for one object that SAM 3 split in two. `NAME=none` writes no mask, because the object is not in that photo. `NAME=0` means the top score again, so the record does not count it as a user pick.

The parser accepts `NAME=K`, `NAME=K,L,...` and `NAME=none`, and it sorts the indices and drops repeats. Any other form stops with `--pick '<item>' is not NAME=K, NAME=K,L or NAME=none`. A pick for a photo that does not exist stops with `--pick names [...], which are not in <DIR>/images`. A pick past the instances of its photo stops with `--pick NAME=K: SAM 3 found N instances`.

In the web app, the review page sets the picks (see "The review" below). The server stores them in `job.json` `overrides.instance`, as {pool name: `"K"`, `"K,L"` or `"none"`}. It accepts a value that matches `none|\d{1,3}(,\d{1,3})*` and whose indices lie below the instance count of that frame. The `masks` stage passes one `--pick NAME=K` for each entry, in the order of the names.

### The files

| File | Content |
|---|---|
| `DIR/sam3_<slug>/<name>.png` | the mask of photo `<name>`: L mode, 0 or 255, at the photo's size |
| `DIR/sam3_<slug>/sam3.json` | every instance of every photo, the picks, the warnings and the model facts |
| `DIR/sam3_<slug>/check/<name>.jpg` | the photo with every instance outlined and numbered |

The step writes a mask only for a photo with a picked instance. The mask is the union of the picked instances. A photo without a mask gets no PNG file, so `prep` leaves it out. `place.load_mask` reads a mask as the object wherever the gray value is above 127.

| `sam3.json` key | Content |
|---|---|
| `transformers`, `torch`, `device` | the versions and the device |
| `model`, `revision`, `load_seconds` | `facebook/sam3`, the snapshot of the weights and the load time |
| `prompt`, `threshold`, `mask_threshold` | the prompt and the two thresholds, 0.5 each |
| `seconds`, `peak_gib` | the segmentation time, and the peak GPU memory in GiB or null on the CPU |
| `views` | one record per photo, in natural order (below) |

| View key | Content |
|---|---|
| `name`, `image`, `size_wh` | the photo's name, its path and [width, height] |
| `instances` | `[{index, score, box_xyxy, mask_px}]` by score, with the score to 4 decimals and the box to 1 decimal |
| `picked` | the picked instance indices, or [] |
| `pick` | `top_score` or `user` |
| `mask`, `mask_px` | `<name>.png` and its pixel count, or null and 0 |
| `warnings` | for example `no instance above score 0.5; no mask written` |

The photos come in **natural order**: names of digits only first, by number, then the other names in alphabetical order (`mvsam3d.natural`). The step reads PNG and JPG photos and skips hidden files, such as the `._` copies of macOS. It reads each photo as stored, without the rotation of its Exchangeable Image File Format (EXIF) data, like every other step. The masks therefore line up with the photos pixel for pixel.

### The check image

`check/<name>.jpg` shows the photo with a long side of at most 1,600 px, with JPEG quality 90. Every instance gets an outline about 2 px wide and a label `<index>: <score>` above its box. The picked instances get a green outline and a green tint of 40%, and the code draws them last. The other instances get a red outline. A photo without instances shows the words `no instance` in red. The review page shows these images (see the chapter "The browser interface and the demo gallery").

### Rerun safety

The step segments every photo and tests every pick before it replaces any file of an earlier run. Each file goes to a temporary name and then a rename. The step writes the masks and the check images first, then `sam3.json`. It then deletes the old mask of each photo that has no mask now, so that `prep` cannot use it. A failure before the writes, such as a pick past the instances or a gated model, leaves the earlier run unchanged.

### Failure cases

| Message | Cause |
|---|---|
| `no PNG or JPG photos in <DIR>/images` | the scene has no photos |
| `prompt '<prompt>' has no letters or digits` | the slug is empty |
| the `--pick` messages above | a bad pick |
| `no mask for '<prompt>'; check the prompt` | no photo gets a mask |

The last message comes after the step writes its files, so `sam3.json` then exists. The runner then applies the guard of the `masks` stage (`steps.guard`). With fewer than 2 masked frames, the stage fails with `SAM 3 found <prompt> in only k frames; try another noun`. README note 2 gives an example with weights revision `3c879f3`. There, "plate" finds no instance above 0.5 in one tabletop photo, while "saucer" finds the same object at 0.97. When a photo gets no mask, another noun is the first thing to try.

At the end, the step prints `'<prompt>': n of N photos masked -> <folder>`, with the range of the top scores. It also prints the user picks and the warnings of each photo.

## The prep step

The `prep` stage gives all views one image size. It runs `mvsam3d prep` in `envs/sam3d` on the CPU. DA3 center-crops a batch of mixed sizes to the smallest size, and the camera code of `mvsam3d.cameras` does not model that crop. So `prep` itself crops and resizes every view to one size.

```
python -m harpor.stage_a.mvsam3d prep --scene DIR --mask-prompt NAME --out RUN \
  [--max-side 1024]
```

| Flag | Default | Meaning |
|---|---|---|
| `--scene` | required | the folder with `images/` and the mask folder |
| `--mask-prompt` | required | the name of the mask folder, `sam3_<slug>` in the web app |
| `--out` | required | the output folder, `J/pool` in the web app |
| `--max-side` | 1024 | the longest side of the output, in pixels |

The step works in this order:

1. It takes the photos of `DIR/images` in natural order. It keeps the photos that have a mask `DIR/<mask-prompt>/<name>.png`.
2. With fewer than 2 such views, it stops with `N views with a mask found; MV-SAM3D needs at least 2`.
3. It takes the median aspect ratio, width divided by height, of the kept photos.
4. It gives each photo a centered crop box with that aspect ratio. A wider photo loses columns at both sides, and a taller photo loses rows at the top and the bottom.
5. It takes the median crop width. It scales that width down to make the long side at most `--max-side`, and never up. The result is the common size of all views.
6. It crops and resizes each photo with Lanczos filtering, and each mask with nearest-neighbour filtering.
7. It writes the three files of each view, then `prep.json`.

A mask of another size than its photo stops the step with `mask <path> is WxH, image <name> is WxH`. Views that already share one size keep the full image and only get a resize. The step writes red-green-blue (RGB) photos and red-green-blue-alpha (RGBA) object images for MV-SAM3D.

| File | Content |
|---|---|
| `RUN/input/images/<name>.png` | the cropped and resized photo, RGB |
| `RUN/input/object/<name>.png` | a white RGBA image whose alpha channel is the mask |
| `RUN/masks/<name>.png` | the mask, L mode, 0 or 255 |
| `RUN/prep.json` | the crop of every view |

MV-SAM3D's loader reads the mask of a view from the alpha channel of `input/object/<name>.png`. The agent's review uses the plain masks in `masks/`.

| `prep.json` key | Content |
|---|---|
| `scene`, `mask_prompt`, `max_side` | the arguments |
| `aspect` | the median aspect ratio |
| `views` | `[{name, size, source, source_size, crop, mask_px}]`: the size, the source photo and its size, the crop box x0, y0, x1, y1, and the mask's pixel count |

The step prints `N views at WxH: <names>`. The `lidar` stage maps LiDAR samples into the prep images with the crop boxes of `prep.json` (see the chapter "Metric scale from LiDAR").

## Depth Anything 3

The `da3` stage gives every pool view a camera and a depth map. It runs `mvsam3d da3` in its own environment, `envs/da3`. README note 4 gives the reason for a separate environment: the unpinned dependencies of DA3 could replace torch in `envs/sam3d`. The step needs CUDA.

```
envs/da3/bin/python -m harpor.stage_a.mvsam3d da3 --da3-root DIR --out RUN \
  [--model M] [--process-res 504]
```

| Flag | Default | Meaning |
|---|---|---|
| `--da3-root` | required | the clone of Depth-Anything-3, whose `src` goes first on `sys.path` |
| `--out` | required | the folder with `input/images/`, `J/pool` in the web app |
| `--model` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | the DA3 weights |
| `--process-res` | 504 | the processing resolution that DA3's `inference` takes |

The step works in this order:

1. It lists the views of `RUN/input/images` in natural order.
2. It requires one size for all images, else it stops with `views have different sizes [...]; rerun prep`. DA3 would center-crop mixed sizes, which `cameras` does not model.
3. It loads `DepthAnything3.from_pretrained(model)` on CUDA. It runs `inference` on all views at once, without gradients.
4. It turns each depth map into a pointmap in the view's own camera: `X = (u - cx) * z / fx`, `Y = (v - cy) * z / fy` and `Z = z`.
5. It saves `RUN/da3_output.npz` in the layout of MV-SAM3D's `scripts/run_da3.py`.

| Array | Shape | Content |
|---|---|---|
| `depth` | (N, h, w) float32 | the depth along the optical axis, in DA3 units |
| `conf` | (N, h, w) float32 | DA3's confidence per pixel, or ones when DA3 gives none |
| `pointmaps` | (N, h, w, 3) float32 | each pixel's point in its own OpenCV camera, in DA3 units |
| `pointmaps_sam3d` | (N, 3, h, w) float32 | the same points with the channels first, as MV-SAM3D takes them |
| `extrinsics` | (N, 3, 4) float32 | OpenCV world-to-camera matrices in DA3's world |
| `intrinsics` | (N, 3, 3) float32 | the camera matrices at DA3's processed size |
| `image_files` | (N,) strings | the path of each view's image |
| `process_res` | scalar | the processing resolution |

Here h and w are DA3's processed size. The module docstring gives the unit: DA3 units, which are meters for the Nested model. DA3's world frame is its chosen reference view, not view 0, so later code always takes the cameras relative to view 0. Later code also matches the views by the stem of `image_files`, never by position. The step prints the model, the view count, the processed size, the time and the peak GPU memory.

The `da3` stage stays done across mask changes. Its done rule requires that `da3_output.npz` covers every image of `J/pool/input/images/`. A rerun from `masks` therefore reruns `da3` only when `prep` made a view that the output of DA3 lacks. The arrays of the pool stay raw, also with LiDAR, because only `select` scales them, in the run folder.

## The metric scale from LiDAR

The `lidar` stage runs between `da3` and `select`, in `envs/web` on the CPU. It runs only for a job with LiDAR, where `job.json` `lidar` is not null, and the runner skips it otherwise. The stage compares the LiDAR depth with the DA3 depth on every pool view and finds one scale factor s. It writes `J/pool/lidar.json` and leaves `J/pool/da3_output.npz` raw. The `select` stage applies s (see "The LiDAR scale in the run folder" below, and the chapter "Metric scale from LiDAR").

## View selection

The `select` stage chooses the views for MV-SAM3D from the pool. It runs `harpor/webapp/views.py` in `envs/web` on the CPU.

```
python -m harpor.webapp.views select --job J
```

The stage reads `J/job.json`, `J/frames/meta.json`, `J/frames/pool.json`, `J/scene/sam3_<slug>/sam3.json` and the pool folder, with its masks, images and `da3_output.npz`. It writes `J/selection.json` and the run folder `J/run`. A new selection makes the later outputs stale. So the stage first deletes `J/run`, `J/agent`, `J/physics` and `J/results.zip`.

One step comes before that deletion. For a job with LiDAR, the stage reads the scale before it deletes anything (`metric_scale`). A missing or failed scale then stops the stage and leaves the earlier outputs unchanged (see "The LiDAR scale in the run folder").

### The facts of each view

`measure` builds the facts of each pool view that has a mask and a DA3 camera. A pool view without a mask, or without an entry in DA3's `image_files`, gets the status `no_mask`. For each view, the function reads the prep mask `J/pool/masks/<name>.png` and the prep image `J/pool/input/images/<name>.png`. It takes the view's pointmap, confidence, extrinsics and intrinsics from `J/pool/da3_output.npz`. It resizes the mask to DA3's size with nearest-neighbour filtering.

The stage works on the **used views**: the masked views that the user did not exclude. The **quality** q of a view is the product of five terms (`quality`).

| Term | Value | Meaning |
|---|---|---|
| `score` | the highest SAM 3 score among the picked instances | how sure SAM 3 is |
| `area` | `min(1, sqrt(a / 0.05))`, with a the mask's share of the image | a mask of 5% or more gets 1 |
| `truncated` | 0.5 when the mask touches the outer 2 px of the image, else 1 | the object can be cut off |
| `sharp` | `min(1, rel / 0.9)`, with `rel` from `meta.json` | motion blur |
| `clipped` | 0.5 when over 2% of the mask's pixels are at 250 or above, or at 5 or below, in gray, else 1 | bad exposure on the object |

### Consistency between views

A wrong mask harms the mesh. SAM 3 can find something else in a frame, or more than the object, such as the table under it. DA3 can also place one camera wrong. `consistency` finds such views from the geometry of all the views.

The function projects the masked DA3 points of each view into every other view, with that other view's camera. It counts the points that land inside the other view's mask, grown by 2% of the image diagonal. Points behind the camera or outside the image do not count. The function thins all views with one stride, to about 100,000 points in total. Each view then gets two shares:

- The **into** share is the share of all the other views' points that land in this view's mask. It is low when the mask misses the object, or when DA3 places this camera wrong.
- The **out** share is the share of this view's own points that land in the other views' masks. It is low when the mask holds more than the object.

The **consistency** of a view is the smaller of the two shares. A view below 0.5 (`MIN_CONSISTENCY`) is **inconsistent**.

### The object center and the view directions

The **object center** c is the median of the masked DA3 points of the consistent views, in DA3's world. Only the points whose confidence is at or above the median confidence of their view count (`masked_points`). When no view is consistent, all used views count. A view with a wrong mask therefore cannot move the center. Without any masked points, the stage stops with `no masked DA3 points in any view`.

The **camera center** of a view is `-R^T t`, from its world-to-camera matrix [R t]. The **view direction** is the unit vector from c to the camera center. The stage compares views by the angle between their directions. The **coverage radius** of a set of picks is the largest angle from any usable view to its nearest pick.

### The statuses

| Status | Meaning |
|---|---|
| `picked` | a chosen view |
| `available` | a usable view that is not chosen |
| `no_mask` | SAM 3 gives no mask, or DA3 has no camera for the view |
| `excluded` | the user excluded the view |
| `small` | the mask covers less than 1% of the image (`MIN_AREA`) |
| `inconsistent` | the consistency is below 0.5 |
| `face_on` | auto mode leaves the view out: it looks straight at one side of a long object |
| `truncated` | auto mode leaves the view out: its mask touches the image border, on a long object |

### The rule for long objects

A long object needs views that show two of its sides. A view that looks straight at one side shows that side's length, but not the depth behind it. MV-SAM3D then makes the hidden side about as long as the visible side, so a box comes out close to a square. README note 4 records this from a box job. A mask that touches the image border harms a long object too. The module docstring reports that one such view among six corner views turns the box back into a square for 2 of 5 seeds.

`face_on_views` applies the rule in three steps:

1. It projects the view directions of the used views onto the ring plane (see "The ring" below) and takes their angles around the object. When two neighbouring angles lie more than 120° apart, with the wrap included, the rule is off (`MAX_GAP_DEG`). Such a gap leaves a side of the object unseen. The footprint record is then null.
2. It finds the smallest rectangle around the object's points, seen from above (`footprint`). It flattens the masked points of the consistent views onto the ring plane, at most about 20,000 of them. For each whole degree from 0 to 89, it measures the extents between the 1st and the 99th percentile. So 1% of the points at each end stay out. The angle with the smallest area wins. The ratio is the long side divided by the short side.
3. With a ratio of at least 1.2 (`LONG_FOOTPRINT`), a view within 25° of the normal of a side is **face-on** (`FACE_ON_DEG`). Otherwise no view is face-on.

In auto mode, the stage leaves out views by this rule while at least 4 other views remain (`MIN_CORNER_VIEWS`). It first tries to leave out the face-on views and the truncated views. When fewer than 4 views would remain, it tries to leave out only the face-on views. When fewer than 4 would still remain, it leaves out nothing. View 0 and the locked views always stay. The truncated views count only when at least one used view is face-on.

### Auto mode

Auto mode chooses the views itself. The number of views comes from `job.json` `n_views`, from 2 to 12, with a default of 6. The stage works in this order:

1. It counts the inconsistent used views. When more than a third of the used views are inconsistent, it fails with `B of U masked views disagree with the others (SAM 3 or DA3 went wrong); pick the frames by hand`.
2. It takes the **available** views, plus the locked views whatever their status. With fewer than 2, it fails with `only N usable views of '<prompt>'`.
3. It applies the rule for long objects (above).
4. It chooses view 0. View 0 is `job.json` `view0` when that view is available. Otherwise it is the view with the highest q among the views whose mask stays off the image border. When every mask touches the border, it is the view with the highest q among all available views.
5. It runs k-center selection on the view directions, with view 0 and the locked views fixed (below).
6. While two picks lie closer than 15° (`MIN_SPACING_DEG`), and one of them is free, it runs k-center again with one view fewer. It stops at 3 views.

### k-center selection

`kcenter(dirs, q, n, anchor, locked)` picks n views that spread around the object. It starts with view 0 and the locked views. It then adds, one at a time, the view farthest from the picks so far, by the angle to its nearest pick. A tie goes to the higher q, then to the lower index.

A local search then improves the picks. It swaps one free pick for another view, and it takes the swap when the coverage radius drops by 1° or more. Within 1° of the best radius so far, it takes a swap that leaves fewer views at that radius. This rule gets past plateaus where two gaps are equally wide. After that, the search prefers a larger smallest angle between picks, then a larger sum of q. The search ends when no swap helps.

`thin` finds the closest pair of picks that has at least one free pick. When that pair lies closer than 15°, the stage reruns `kcenter` with one view fewer. It does not drop the lower-q view of the pair. The test `test_select_thins_a_short_arc` records why: dropping views by q leaves two picks 13.8° apart on a short arc. Two fixed views can stay close to each other.

### Manual mode

Manual mode keeps the user's frames. The user picks 2 to 12 frames at Start. The `extract` stage snaps each pick to a pool frame (see the chapter "Inputs: video, rosbag and Stray Scanner"). The stage works in this order:

1. It maps each pick through `pool.json` `picks` to its snapped frame and its pool name.
2. It drops picks without a mask and excluded picks, with a warning. It keeps picks with another status, such as `small` or `inconsistent`, with a warning.
3. It adds the locked views.
4. With fewer than 2 views, it fails with `only N of your frames have a mask of '<prompt>'; MV-SAM3D needs at least 2`.
5. It takes `view0` as view 0 when that view is among the picks. Otherwise it takes the pick with the highest q, with a warning.

Manual mode leaves out no view by the rule for long objects. It only warns about such views.

### Locked and excluded views, and view 0

The review page lets the user lock and exclude pool frames and set view 0 (see "The review" below). `job.json` `overrides` holds `locked` and `excluded`, as lists of pool names such as `f00012`. A frame number also works, and the stage turns it into its pool name (`pool_name`). Both modes honour the overrides:

- An excluded view is never a pick, and it gets the status `excluded`.
- A locked view is always a pick, also when its status is `small` or `inconsistent`. It then gets the warning `locked view <name> is <status>; kept because it is locked`.
- A locked view without a mask stays out, with the warning `locked view <name> has no mask; left out`.
- A view that is both locked and excluded counts as excluded.

`job.json` `view0` names view 0. In manual mode, a frame number goes through the snapped picks of `pool.json` first. The rule for long objects never leaves out view 0 or a locked view.

### The warnings

The stage collects its warnings in `selection.json` `warnings` and prints them.

| Warning | When |
|---|---|
| `frame <f> has no mask of '<prompt>'; left out` | manual: a pick without a mask |
| `frame <f> is excluded; left out` | manual: an excluded pick |
| `frame <f> is <status>; kept because you picked it` | manual: a pick that is not available |
| `view 0 (<name>) is not among the picks; took the best view` | manual: `view0` is not a pick |
| `view 0 (<name>) is not usable; took the best view` | auto: `view0` is not available |
| `every usable mask touches the image border; the object may be cut off` | auto: no view stays off the border |
| `view 0 and the locked views are F, more than the N requested` | auto: too many fixed views |
| `the video covers only X deg around the object; kept S views instead of N` | auto: the spacing rule drops views |
| `frames that look straight at one side of this long object: <frames>; ...` | a face-on pick |
| `frames that cut this long object off at the image border: <frames>; ...` | a truncated pick, when some used view is face-on |
| `view 0 (frame <f>) looks straight at one side; its pose can come out a quarter turn off` | a face-on view 0 |
| `two picks are only X deg apart` | the smallest spacing is below 15° |

README note 4 explains the warning about a face-on view 0. View 0's pose does not change the shape. A face-on view 0 can still put the pose a quarter turn off, which the pose fit cannot repair.

### Failures

A failed selection (`fail`) writes `selection.json` with `"ok": false`, with the reason as its last warning and without picks. It then exits with code 2. The runner takes code 2 as a request for help. The job goes to review, and the stage gets the note `the automatic selection needs help`. The job's warnings end with `Pick the frames by hand, or lock or exclude views and select again.`

Code 2 has four causes:

- The selection has fewer than 2 used views.
- Too many views are inconsistent, in auto mode.
- Fewer than 2 views are available, in auto mode.
- Fewer than 2 picks have a mask, in manual mode.

With fewer than 2 used views, the reason is `SAM 3 found '<prompt>' in only N usable pool frames; try another noun or other frames`. Other errors exit with code 1 and fail the job. Examples are a failed LiDAR scale and `no masked DA3 points in any view`.

### selection.json

| Key | Content |
|---|---|
| `ok` | true when the stage chooses views |
| `mode` | `auto` or `manual` |
| `n_requested` | `n_views` in auto mode, the number of picks in manual mode |
| `picks` | the picks, view 0 first (below) |
| `anchor` | the pool name of view 0 |
| `candidates` | one record per pool frame (below) |
| `coverage_deg` | the coverage radius over the picked and available views, 1 decimal |
| `min_spacing_deg` | the smallest angle between two picks, 1 decimal |
| `ring` | `{center, points}`: the map of the cameras seen from above (below) |
| `footprint` | `{long_short, face_on}`, or null when the cameras leave a gap |
| `metric_scale` | `{s, views_used, spread_rel}` with LiDAR, else null |
| `warnings` | the warnings |

Each pick holds `name`, `frame`, `time_s`, `q` (4 decimals), `q_terms` (the five terms), `consistency` (3 decimals) and `dir`, the unit view direction. Each candidate holds `name`, `frame`, `time_s`, `status`, `q`, `consistency` and `angle_to_nearest_pick` (1 decimal). The values of a candidate are null where they do not apply.

### The ring

`ring` places the cameras on a map seen from above, for the review page. The stage fits a plane to the camera centers of the used views with a singular value decomposition (SVD). It turns the plane's normal to point up, against the mean of the cameras' y axes, because the OpenCV y axis points down. The first axis u of the plane is the main direction of the camera centers. The second axis v is the cross product of the normal and u.

`ring.center` gives the object center in (u, v), and `ring.points` gives each pool frame's camera in (u, v), or null without a direction. The axis v points up, so a drawing in screen coordinates flips it.

The footprint record holds `long_short`, the ratio of the footprint with 2 decimals, and `face_on`, the list of face-on views.

### The run folder

`build_run` copies the picks into `J/run` as views 0 to N − 1, with view 0 first. The `sam3d` and `place` stages then work on `J/run` as on any run folder of `mvsam3d.py`. The function works in this order:

1. It deletes an earlier `J/run`.
2. It copies `input/images/<name>.png`, `input/object/<name>.png` and `masks/<name>.png` of each pick from the pool to `J/run/<folder>/<i>.png`.
3. With LiDAR, it copies the LiDAR points and returns of the picks (below).
4. It loads `J/pool/da3_output.npz`. It slices every array whose first dimension is the number of pool views to the picks, in pick order. `process_res` stays as it is.
5. With LiDAR, it applies the scale s (below).
6. It points `image_files` at `J/run/input/images/<i>.png`.
7. It writes `J/run/prep.json`, then `J/run/da3_output.npz` last, through a temporary name.

DA3 does not run again for the picks, because the run reuses the arrays of the pool. `J/run/prep.json` differs from the pool's `prep.json`. It holds `source` (`"webapp pool"`), `metric_scale` (s or null) and `views`, a list of `{name, pool_name, frame}`, where `name` is the run index as a string. Together with `selection.json`, `J/run/da3_output.npz` is the done marker of the stage.

### The LiDAR scale in the run folder

For a job with LiDAR, `metric_scale` reads s from `J/pool/lidar.json` before the stage deletes anything. With s, `build_run` multiplies `depth`, `pointmaps`, `pointmaps_sam3d` and the translation column of `extrinsics` by s (`lidar_scale.apply_scale`). The intrinsics, the confidences and the image files stay. The arrays gain `metric_scale`, the product of the scales applied. `build_run` starts from the raw pool every time, so the stage applies s exactly once.

| Message | Cause |
|---|---|
| `LiDAR is on but pool/lidar.json is missing; run the metric scale (LiDAR) stage first` | no record |
| `pool/lidar.json is not valid JSON; run the metric scale (LiDAR) stage again` | a broken file |
| `pool/lidar.json is not a LiDAR record; run the metric scale (LiDAR) stage again` | not a JSON object |
| `the LiDAR metric scale failed: <reason>. Fix it and retry, or build again with LiDAR off` | `ok` is not true |
| `pool/lidar.json has no usable scale (<s>); run the metric scale (LiDAR) stage again` | s is not a positive finite number |

`selection.json` `metric_scale` records `{s, views_used, spread_rel}` from the record's `combine` part, and `J/run/prep.json` records s. From here on, frame W is in meters. The chapter "Metric scale from LiDAR" describes how the `lidar` stage finds s.

With LiDAR, `build_run` also copies each pick's LiDAR points, `J/lidar/cloud/<name>.glb`, to `J/run/lidar/<i>.glb` for the Inputs tab. A pick without a file gets none. `copy_geometry` copies the measured LiDAR returns of the picks from `J/lidar/geometry/` to `J/run/lidar/geometry/<i>.npz`. Its `index.json` names each run view's pool entry, the sha256 of the pool index and the scale. It lists a pick without measured points as unavailable. A job whose `lidar` stage keeps no returns gets no index (see the chapter "Host checks, the judge and LiDAR geometry").

### The review

After `select`, the job stops with the status `review`, unless `auto_continue` is true. The review page shows the picks with their SAM 3 check images, the status of every candidate and the ring of cameras. The page belongs to another chapter (see the chapter "The browser interface and the demo gallery"). The user can lock and exclude pool frames, choose another SAM 3 instance or "none" for a frame, and set view 0. The page sends these choices to `POST /api/jobs/{id}/overrides`.

The server tests the choices. Locked and excluded frames must be pool names, each listed once, and never in both lists. A new instance choice resumes the build from `masks`, and other changes resume it from `select`. The job then stops in review again. The Build button resumes the build from `sam3d` (see the chapter "The web app server, the job runner and the command line").

## MV-SAM3D

The `sam3d` stage builds the mesh from all the views at once. It runs `mvsam3d sam3d` in `envs/sam3d` on the GPU. MV-SAM3D fuses several photos of one object into one generation of SAM 3D Objects. It needs a pointmap per view, all in one frame, which DA3 gives.

```
python -m harpor.stage_a.mvsam3d sam3d --mv-root DIR --sam3d-root DIR --out RUN \
  [--seed 42]
```

| Flag | Default | Meaning |
|---|---|---|
| `--mv-root` | required | the MV-SAM3D clone, `$G/MV-SAM3D` in the web app |
| `--sam3d-root` | required | the SAM 3D Objects clone with `checkpoints/hf`, `$G/sam-3d-objects` in the web app |
| `--out` | required | the run folder |
| `--seed` | 42 | the random seed of the generation |

The step works in this order:

1. It sets `CONDA_PREFIX` to the Python prefix when the environment has no value, because `notebook/inference.py` reads it at import.
2. It puts the MV-SAM3D clone and its `notebook` folder first on `sys.path`. MV-SAM3D's own `sam3d_objects` package then wins over the editable SAM 3D install. The step asserts that the package comes from the clone.
3. It loads `Inference` with `<sam3d-root>/checkpoints/hf/pipeline.yaml` and `compile=False`, and it takes the pipeline.
4. It sets the pipeline's `rendering_engine` to `nvdiffrast`. It wraps `render_utils.render_frames`, so that the bake renders the Gaussians with the `gsplat` backend.
5. It loads the views with MV-SAM3D's `load_images_and_masks_from_path(RUN/input, mask_prompt="object")`. The images come from `input/images`, and the masks from the alpha channel of `input/object`.
6. It requires that the loader's view names equal the run's views in natural order, and that DA3's `image_files` holds them all. Otherwise it stops with `views [...] do not match prep and DA3 ([...])`.
7. It takes `pointmaps_sam3d` of each view and runs `run_multi_view` (below).
8. It writes `canonical.glb`, `splat.ply` and `pose.json`.

The code comments and README note 3 give the reasons for step 4. SAM 3D's `notebook/inference.py` forces pytorch3d and turns texture baking off. Its mesh file therefore has vertex colours only (SAM 3D issues #75 and #146). That file is a GLB file, the binary form of the GL Transmission Format (glTF). The nvdiffrast engine bakes a texture instead. The bake renders the Gaussians, and its default backend, `inria`, needs `diff_gaussian_rasterization`, which SAM 3D does not install.

The settings of `run_multi_view` are the default of MV-SAM3D's `run_inference_weighted.py`, with entropy weighting in both stages.

| Argument | Value |
|---|---|
| `mode` | `multidiffusion` |
| `stage1_inference_steps`, `stage2_inference_steps` | 50 and 25 |
| `decode_formats` | `gaussian` and `mesh` |
| `with_mesh_postprocess`, `with_texture_baking` | true and true |
| `use_vertex_color` | false |
| `weighting_config` | `use_entropy` true, `entropy_alpha` 30.0, `attention_layer` 6, `attention_step` 0, `min_weight` 0.001, `weight_source` entropy |
| `ss_weighting`, `ss_entropy_layer`, `ss_entropy_alpha`, `ss_warmup_steps` | true, 9, 30.0 and 1 |
| `seed` | `--seed`, 42 by default |

A result without a mesh stops the step with `MV-SAM3D returned no mesh`.

### The outputs of MV-SAM3D

| File | Content |
|---|---|
| `canonical.glb` | the textured mesh in the canonical frame of SAM 3D |
| `splat.ply` | the Gaussians of the generation, in the Polygon File Format (PLY) |
| `pose.json` | the pose from the canonical frame to view 0's camera |

The **canonical frame** of SAM 3D is the object's own frame, with z up. The GLB file stores the mesh with y up, as the glTF format does. `place.GLB_TURN` gives that turn: a GLB vertex V equals `v @ GLB_TURN` for a canonical vertex v. The canonical mesh has no pose, and `pose.json` maps it into view 0's camera.

| `pose.json` key | Content |
|---|---|
| `rotation_wxyz` | the rotation as a quaternion w, x, y, z |
| `translation` | the translation, 3 values |
| `scale` | the scale, 1 or 3 values |
| `frame` | `canonical -> view 0 camera, PyTorch3D axes, row vectors (note 1), <units>` |
| `views`, `view0`, `seed` | the view names, view 0's name and the seed |
| `glb_extents`, `glb_faces` | the extents and the face count of the canonical mesh |
| `seconds`, `peak_gib` | the time and the peak GPU memory in GiB |

The pose is in the units of the pointmaps. The units text is `meters (LiDAR scale applied in select)` when `da3_output.npz` holds `metric_scale`, else `DA3 units (meters)`. README note 1 names an MV-SAM3D file `params.npz` for the pose. No HARPOR code writes or reads that file, because the pose lives in `pose.json`.

## VoMP

The `vomp` stage runs between `sam3d` and `place`, on `J/run/canonical.glb`. It estimates the materials of the whole canonical object. Later stages use them for the mass and the inertia (see the chapter "Physical properties and simulation models").

## Pose fit and placement

The `place` stage puts the mesh into frame W and fits it to the masks of all views. It runs `mvsam3d place` in `envs/sam3d` on the CPU. The module docstring gives the reasons for the fit. On its own example, MV-SAM3D's scale comes out 11% too large. On a round table, its position comes out 17 cm off.

```
python -m harpor.stage_a.mvsam3d place --out RUN
```

The step works in this order:

1. It reads `pose.json` and loads `canonical.glb` as one mesh with trimesh, without processing.
2. It builds the cameras of all views and writes `cameras.json`.
3. It reads the masks of all views.
4. It moves the mesh into frame W with MV-SAM3D's pose (`canonical_glb_to_w`).
5. It fits the scale (`fit_scale`), and it applies the fit when the fit gains enough.
6. It fits the shift, the size and a small rotation (`fit_pose`), and it applies the fit when the fit gains enough.
7. It writes `posed.glb`, the overlays, and then `placement.json` last.

### The cameras

`cameras(out)` gives the camera of each view from `da3_output.npz`. DA3's world frame is its chosen reference view, not view 0. So the function takes every camera relative to view 0: `w2c_i = E_i inv(E_0)`, with each extrinsic matrix as 4 × 4. View 0's `w2c` is therefore the identity, and view 0's camera frame is W.

The function scales each K from DA3's processed size (w, h) to the image size (W, H), with `sx = W / w` and `sy = H / h`. The focal lengths scale by sx and sy. The principal point moves as `cx' = (cx + 0.5) * sx - 0.5`, and the same in y, with pixel centres at integers. This rule assumes that DA3 resized the whole image without a crop, which holds because all views share one size.

| `cameras.json` key | Content |
|---|---|
| `name` | the view name, `0` to `N-1` |
| `K` | the 3 × 3 camera matrix at the image size |
| `w2c` | the 4 × 4 world-to-camera matrix relative to view 0, in OpenCV axes |
| `width`, `height` | the image size |
| `image`, `mask` | the paths of `input/images/<name>.png` and `masks/<name>.png` |

`cameras.json` is a list with one entry per view. The agent's session reads it through `mvsam3d.session_views` (see the chapter "Stage B: the agent session").

### From the canonical GLB to frame W

`place.canonical_glb_to_w(V, pose)` maps the GLB vertices V into W. SAM 3D applies `Transform3d().scale(s).rotate(R).translate(t)` to row vectors, in PyTorch3D camera axes, where x points left and y points up. The function therefore works in three steps:

1. It undoes the GLB turn: `v = V @ GLB_TURN.T`.
2. It applies the pose as PyTorch3D row vectors: `(v * s) @ R + t`. R comes from the quaternion with the formula of `pytorch3d.transforms.quaternion_to_matrix` (`quat_wxyz_to_matrix`). One scale value applies to all three axes.
3. It multiplies by (−1, −1, 1) (`P3D_TO_CV`), which turns PyTorch3D axes into OpenCV axes.

README note 1 states that this code mirrors MV-SAM3D's `merge_glb_with_da3_aligned`. The chapter "Coordinate frames and shared helpers" gives the frame conventions.

### Mask agreement per view

The fits score a mesh by its agreement with the masks. `view_ious` draws the mesh's silhouette in every view and compares it with the view's mask. The **intersection over union (IoU)** of two pixel sets is the size of their intersection divided by the size of their union. The **mean IoU** is the mean over all views.

`silhouette` projects the vertices with the view's K and `w2c`, and it fills every face whose three vertices lie in front of the camera. It draws at a smaller copy of the image: a long side of 384 px for the fits and 512 px for the final check. The mask goes to the same size with nearest-neighbour filtering. The silhouette fills boundary pixels, so the fitted scale runs about 0.5% small, as the docstring of `fit_scale` notes.

### The scale fit

MV-SAM3D's predicted scale can be off while the cameras and the depth are right. So `fit_scale` first fits only the size, about the center of the mesh's bounding box. The rotation and the center stay. The search maximizes the mean IoU at 384 px, from coarse to fine:

1. It tries scales from 0.7 to 1.3 in steps of 0.05.
2. While the best scale sits at an edge, it grows the range by 0.05 at that edge, down to 0.3 or up to 3.0.
3. It tries steps of 0.01 within 0.05 of the best scale, then steps of 0.0025 within 0.01.

A tie goes to the scale closest to 1. The fit reports the IoUs at scale 1 and at the best scale. It also reports whether the best scale stops at a limit, 0.3 or 3.0.

### The pose fit

`fit_scale` cannot move the mesh, and MV-SAM3D's position can be off. So `fit_pose` then fits a shift, a size and a small rotation about the box center, again for the best mean IoU at 384 px. It uses coordinate descent over seven coordinates. They are the log of the scale, the shift in units of the box diagonal, and a rotation vector in degrees.

| Coordinate | First step | Smallest step | Bound |
|---|---|---|---|
| log scale | 0.05 | 0.003 | a scale from 0.5 to 2 times the start |
| shift x, y, z | 0.05 diagonals | 0.003 diagonals | 0.25 diagonals |
| rotation x, y, z | 5° | 0.3° | 20° |
| scale about view 0's camera | 0.05 in log scale | 0.003 | the bounds above |

Each sweep tries each coordinate in turn, first the step up, then the step down. It takes the first move that raises the mean IoU by more than 0.000001. When a whole sweep finds no better move, all steps halve. The search stops when every step falls below its smallest step, or after 400 evaluations in all (`max_evals`).

The last row of the table is an extra move, which scales the mesh about view 0's camera. That move keeps view 0's silhouette and changes the size and the distance together. With narrow views, the IoU is nearly flat along that line and drops to both sides, so moves of one coordinate cannot follow it.

The docstring gives a test case. Without the move, a box 5% too large and 5% too far stops 3.4% too large and 1.2 cm too far. Its views lie at 0° and at 10° to each side. The move counts only when it stays within the bounds, because a clipped move would not keep view 0's silhouette.

Shift and rotation are coupled, so a descent over all coordinates at once can trade a missing shift for a false rotation. The search therefore runs twice. The first run holds the rotation at 0 and tries the camera move first in each sweep. The second run starts from that result, frees the rotation and leaves out the camera move. According to the docstring, the camera move costs evaluations there and gains little. The stage keeps the rotation only when it raises the mean IoU by at least 0.005 (`rot_gain`).

The result gives the scale, the rotation, the shift in W and the rotation vector. It also gives the IoUs at the start and at the result, the number of evaluations, and whether a coordinate sits on a bound.

### Applying a fit

`place` applies each fit only when the fit raises the mean IoU by at least 0.005 (`min_gain`). Otherwise the pose of the step before stays. An applied fit becomes a new pose, so `posed.glb` always equals `canonical_glb_to_w` of the recorded pose.

- `scaled_pose(pose, k, c)` gives the pose of a scale k about the point c. The scale becomes `k * s`, and the translation becomes `k * t + (1 - k) * c * P`, with P = `P3D_TO_CV`.
- `similar_pose(pose, k, R_w, shift, c)` gives the pose of a scale k and a rotation `R_w` about c, plus a shift. With D = diag(P), the rotation becomes `Rp @ D @ R_w.T @ D`. The translation becomes `(k * (t * P) @ R_w.T + c + shift - k * c @ R_w.T) * P`.
- `matrix_to_quat_wxyz` turns a rotation matrix back into a quaternion with Shepperd's method, with w ≥ 0.

The derivations use the fact that P is its own inverse. The tests confirm that both poses reproduce the moved mesh.

### posed.glb

The stage writes `posed.glb` with the vertices in W, turned into glTF axes by `frames.w_to_gltf`. The axes follow the paper's Prompt 2 convention: (x, y, z) in W equals (x, −z, y) in glTF. Blender's stock glTF import uses the same convention. The faces and the texture of `canonical.glb` stay, and trimesh writes the mesh without processing. The vertices carry the pose, and `placement.json` records it.

### The checks and the overlays

After the export, the stage measures the result:

- It computes the IoU of every view at 512 px.
- It writes `overlay_<name>.png` for every view, with a long side of 512 px. The silhouette gets a red tint of 45%, and the mask's outline is green.
- It tests the depth of view 0. The DA3 points of view 0 inside the mask must lie on the posed mesh, because both are in view 0's camera. The stage samples 300,000 points on the mesh surface. It finds the nearest sample of each DA3 point with a k-d tree (scipy's `cKDTree`).

Users of SAM 3D and MV-SAM3D report misaligned results. README note 1 therefore asks for a look at the overlay of view 0 on the first run.

### placement.json

| Key | Content |
|---|---|
| `frame_W` | `OpenCV camera of view 0: x right, y down, z forward, in <units>` |
| `glb_axes` | `posed.glb vertices are glTF: (x, y, z)_W = (x, -z, y)_glTF (Prompt 2)` |
| `view0` | view 0's name |
| `metric_scale`, `units` | s from `da3_output.npz` or null, and the units text |
| `pose` | the final pose, which gives `posed.glb` through `canonical_glb_to_w` |
| `pose_note` | a note that `pose_mvsam3d` is MV-SAM3D's own pose |
| `pose_mvsam3d` | the pose of `pose.json` |
| `scale_fit`, `pose_fit` | the two fits (below) |
| `posed_extent_W`, `posed_center_W` | the extent and the box center of the posed mesh in W |
| `check` | the checks (below) |

| `scale_fit` key | Content |
|---|---|
| `applied` | true when the gain reached `min_gain` |
| `scale`, `candidate_scale` | the scale used, 1.0 when not applied, and the best scale found |
| `center_W` | the box center of the scaling |
| `mean_iou_before`, `candidate_mean_iou` | the mean IoU at scale 1 and at the candidate |
| `min_gain`, `at_limit`, `fit_px`, `search` | 0.005, the limit flag, 384 and a text of the search |
| `warning` | `the mesh overlaps no mask at scale 1` or `the fitted scale stopped at a search limit`, when one applies |

| `pose_fit` key | Content |
|---|---|
| `applied` | true when the gain reached `min_gain` |
| `scale`, `shift_W`, `rotation_deg` | the values used: 1, zeros and zeros when not applied |
| `candidate_scale`, `candidate_shift_W`, `candidate_rotation_deg` | the best values found |
| `center_W`, `mean_iou_before`, `candidate_mean_iou` | the box center and the two mean IoUs |
| `min_gain`, `evaluations`, `at_bound`, `fit_px`, `search` | 0.005, the evaluation count, the bound flag, 384 and a text |
| `warning` | `the fitted pose sits on a search bound`, when it applies |

| `check` key | Content |
|---|---|
| `views` | `[{name, mask_iou}]`: the IoU of every view at 512 px |
| `mean_mask_iou` | their mean, 4 decimals |
| `view0_depth_to_mesh_median_over_diag` | the median distance of view 0's DA3 points to the mesh, divided by the mesh's box diagonal |
| `view0_depth_within_2pct_diag` | the share of those points within 2% of the diagonal |

The step prints the scale fit, the pose fit and the whole `placement.json`. The units text is `meters (LiDAR scale applied in select)` when the run's arrays hold `metric_scale`, else `DA3 units (meters)`. README note 9 records that MV-SAM3D is exactly scale-equivariant and that `place` has no thresholds that depend on units.

### What follows

For an articulated object, the `propose` and `parts` stages follow `place` (see the chapter "Articulated objects"). `steps.skip` then reads `check.mean_mask_iou`. Below 0.5 (`steps.MIN_IOU`), the runner skips the agent stage, unless `job.json` `ignore_low_iou` is true. Physics then uses `run/posed.glb`, or `run/parts.glb` for an articulated object. Otherwise the agent starts from `posed.glb` and `cameras.json` (see the chapter "Stage B: the agent session").

## The job folder at the end of Stage A

```
J/
  scene/images/f<idx>.png          the pool frames (extract)
  scene/sam3_<slug>/               masks, sam3.json and check/ (masks)
  pool/input/images/<name>.png     the pool views at one size (prep)
  pool/input/object/<name>.png     the masks as alpha (prep)
  pool/masks/<name>.png            the masks, L mode 0 or 255 (prep)
  pool/prep.json                   the crops (prep)
  pool/da3_output.npz              the raw DA3 arrays of the pool (da3)
  pool/lidar.json                  the LiDAR scale, with LiDAR (lidar)
  selection.json                   the chosen views (select)
  run/input/images/<i>.png         view i (select)
  run/input/object/<i>.png         the mask of view i as alpha (select)
  run/masks/<i>.png                the mask of view i (select)
  run/prep.json                    the pool names and frames of the views (select)
  run/da3_output.npz               the DA3 arrays of the views (select)
  run/lidar/<i>.glb                the LiDAR points of view i, with LiDAR (select)
  run/lidar/geometry/              the LiDAR returns of the views, with LiDAR (select)
  run/canonical.glb                the textured mesh in the canonical frame (sam3d)
  run/splat.ply                    the Gaussians (sam3d)
  run/pose.json                    MV-SAM3D's pose (sam3d)
  run/vomp/                        the materials (vomp)
  run/cameras.json                 K and w2c of every view (place)
  run/posed.glb                    the mesh in frame W, glTF axes (place)
  run/overlay_<i>.png              the silhouette and the mask of view i (place)
  run/placement.json               the fits and the checks (place)
```

## Tests

The tests run without a GPU. They use stand-ins for SAM 3 and MV-SAM3D, and small synthetic scenes.

- `tests/test_sam3_masks.py` uses a fake segmenter.
  - The masks are the top instance, in L mode with 0 and 255, and `prep` reads them. The record holds the scores, the boxes and the pick.
  - A pick takes one instance or a union. Bad picks fail, and the parser rejects bad forms.
  - A photo without an instance gets no mask. A prompt without any mask fails after it writes its record.
  - A rerun replaces the earlier masks and deletes a stale mask. A failed or interrupted rerun leaves the earlier run unchanged.
  - `NAME=none` leaves a photo out, and `NAME=0` is the top score. The slug rule makes the folder names.
  - The segmenter sorts the instances by score and adds the padding box with label −10.
- `tests/test_mvsam3d.py` tests the steps of `mvsam3d.py`.
  - `prep` orders the views naturally, writes both mask forms and gives mixed sizes one size, with the expected crop.
  - `cameras` gives cameras relative to view 0 at the image size, and a projected point agrees with DA3's projection.
  - `fit_scale` recovers wrong sizes of 1.15, 0.8 and 1.6, and it keeps scale 1 without overlap.
  - `scaled_pose` and `similar_pose` reproduce the moved mesh, and `matrix_to_quat_wxyz` inverts the quaternion matrix.
  - `fit_pose` adds no rotation to a shifted mesh, recovers a rotated mesh, and recovers a mesh 5% too large and too far. It keeps a far, small mesh off the bounds.
  - `sam3d` names the units in `pose.json` with stand-ins for MV-SAM3D, and `place` records the metric scale and the units.
- `tests/test_place.py` verifies the quaternion matrix against scipy, the identity pose, the row-vector rotation convention and the glTF round trip.
- `tests/test_webapp_views.py` builds pools of spheres and boxes seen from a circle of cameras.
  - k-center spreads the views and keeps view 0. `thin` drops near duplicates but keeps a close fixed pair.
  - `footprint` finds the long side at several angles, and a square has no long side.
  - The consistency flags a wrong mask and a mask with more than the object, also at another mask size. The quality terms multiply.
  - `build_run` slices the pool, copies the LiDAR points of the picks and applies the scale exactly once.
  - Auto selection gives the statuses, the spacing, the ring and the overrides. Face-on and truncated views of a long box stay out, unless the user chooses them or too few others remain.
  - The rule for long objects turns off when the cameras miss a side. A short arc keeps 3 views at least 15° apart.
  - An oversized mask stays out of the object center. Manual selection warns about its frames, and too many inconsistent views end with code 2.
  - `metric_scale` accepts only a usable LiDAR record. `select` applies the LiDAR scale, and it stops before it deletes anything when the scale failed. `copy_geometry` follows the picks.
