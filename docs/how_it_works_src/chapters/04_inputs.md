# Inputs: video, rosbag and Stray Scanner

HARPOR builds one object from one capture that the user uploads to the web app. This chapter describes the three kinds of capture and how the app reads each kind. It also describes the first three stages of a job: `topics`, `frames` and `extract`. Together these stages turn the upload into a pool of sharp, upright frames in `J/scene/images/`. Stage A starts from that pool (see the chapter "Stage A: masks, views, depth, MV-SAM3D and placement").

The code of this chapter runs in the environment `envs/web` on the GPU machine, but it uses only the CPU. The entry point of the three stages is `harpor/webapp/video.py`. That module reads a video file itself with PyAV. It hands a rosbag to `harpor/webapp/rosbag.py` and a Stray Scanner capture to `harpor/webapp/stray.py`. The job folder J and the runner have their own chapter (see the chapter "The web app server, the job runner and the command line").

## The input kinds

The web app accepts three kinds of input. The server decides the kind by the suffix of the file name, in upper or lower case (`jobs.kind`).

| Kind | Suffixes | job.json "source" | Reader |
|---|---|---|---|
| `video` | `.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv`, `.webm` | `{"kind": "video", "topic": null}` | PyAV, in `video.py` |
| `rosbag` | `.bag`, `.mcap`, `.db3` | `{"kind": "rosbag", "topic": T}` | rosbags, in `rosbag.py` |
| `stray` | `.zip` | `{"kind": "stray", "topic": null}` | `stray.py`, then PyAV |

A **rosbag** is a recording of the Robot Operating System (ROS). The app reads a ROS 1 `.bag` file and a single ROS 2 `.mcap` or `.db3` file. A **Stray Scanner capture** is the export folder of the Stray Scanner iPhone app, which the user zips. The capture holds a color video, Light Detection and Ranging (LiDAR) depth images and the camera poses. For a rosbag, `T` is the camera topic that the job reads. It stays null until the analysis or the user chooses it.

### The upload

The browser sends the file to `PUT /api/upload?name=N` as the raw body. The server tests the request before it creates a job.

| Answer | Condition | Message |
|---|---|---|
| 400 | the name is empty or longer than 200 characters | `name the file: ?name=<file name>` |
| 415 | the suffix belongs to no kind | `upload a video (...), a rosbag (...) or a Stray Scanner export (.zip); <suffix> is none of these` |
| 411 | the request has no Content-Length header | `send the file with a Content-Length header` |
| 413 | the file is larger than 20 GB | `the file is larger than 20 GB` |
| 413 | the runs folder has too little free space | `the server has X GB free and this upload needs Y GB` |
| 400 | the body is empty | `the upload is empty` |
| 400 | the connection drops | `the upload was cut off` |

The free space must be at least 1.2 times the upload plus 2 GB. A zip needs 2.2 times the upload plus 2 GB, because the `frames` stage unpacks the zip next to it. The server streams the body into `J/video/<name>.part` with mode 0600 and renames the file to `J/video/<name>` at the end. A failed upload deletes the whole job folder.

The saved name comes from `jobs.safe_name`. The function replaces each run of characters other than ASCII letters, digits, `_`, `.` and `-` by one `_`. It removes leading dots from the stem, and an empty stem becomes `video`. The suffix stays, so the saved file has the kind of the original name.

The new `job.json` records the input in four keys. `video` holds `name`, the absolute `path` and `bytes`. `source` holds `kind` and `topic`, and the topic starts as null. `lidar` is `{"kind": "stray"}` for a Stray Scanner capture and null for the other kinds. A Stray job therefore starts with the metric scale from LiDAR turned on. `undistort` starts as false.

### The analysis after the upload

The runner starts the analysis as soon as the upload ends (`Runner.upload_done`). The analysis runs in a thread of its own and needs no GPU, so it can run while another job builds. It runs the `topics` stage and then the `frames` stage. A video and a Stray Scanner capture skip `topics`.

For a rosbag, `topics` lists the camera topics in `J/frames/topics.json`. With one usable camera topic, the runner writes that topic into `source.topic` and runs `frames` at once. With more than one, the job waits with the status `choose_topic` until the user picks a topic. With none, the `topics` stage fails with the reason. After `frames`, the job has the status `ready`, and the user can start a build.

A topic choice (`Runner.submit_analyze` with a topic) resets the job like a new upload. The runner sets `source.topic`, clears the picks, `view0` and the overrides, and deletes the outputs of every build stage. It also deletes a calibration file for another camera topic. The transform and the intrinsics of that file belong to the other camera. The runner refuses a new topic while the job waits in review or is done. After the reset, it runs `frames` again.

## The stage commands

Each stage runs as one subprocess, `bash -c SCRIPT`, which `steps.command` builds. The three stages of this chapter use the same script with another subcommand.

```
set -eo pipefail
G=<HARPOR_ROOT, by default ~/harpor>
J=<WEBAPP_RUNS, by default $G/webapp_runs>/<job id>
C=<the repo>
cd $C && $G/envs/web/bin/python -m harpor.webapp.video analyze --job "$J"
```

| Stage | Subcommand | Done when | Skipped when |
|---|---|---|---|
| `topics` | `video topics` | `J/frames/topics.json` exists | the input is a video or a Stray Scanner capture |
| `frames` | `video analyze` | `J/frames/meta.json` exists | never |
| `extract` | `video extract` | every frame of `pool.json` exists in `J/scene/images/`, and `undistort.json` is current | never |

The runner sets `PYTHONUNBUFFERED=1`, so that the `PROGRESS x` lines reach the stage log at once. Each subcommand prints `PROGRESS` lines from 0 to 1. The server shows the last such line of the running stage as its progress. Each subcommand writes its done marker last, so an interrupted run never looks done.

Before a stage runs again, the runner deletes its earlier outputs (`jobs.DERIVED`). For `frames`, these outputs are `frames/meta.json`, `frames/thumbs`, `frames/stamps.json`, `frames/preview.mp4` and `frames/.tmp_preview.mp4`. For `extract`, they are `frames/pool.json`, `frames/undistort.json`, `scene` and `pool`. A done `topics` stage keeps its `topics.json` when the analysis runs again.

## How video.py chooses the reader

Each subcommand starts with `load_job`. The function reads `J/job.json` and the path in `video.path`. A missing `job.json` stops the stage with `<path> not found`. A missing upload stops it with `the uploaded file <path> is missing`.

The function `source(job, path, extra)` returns two functions for the job's input. The first one probes the input and returns a dictionary of facts with the same keys for every kind. The second one yields `(index, time_s, rgb)` for each frame. Here `rgb` is an upright red-green-blue (RGB) image of type uint8 and shape H × W × 3. The rest of `video.py` works the same way for every kind.

| Kind | Probe | Frames |
|---|---|---|
| `video` | `video.probe(path)` plus `"kind": "video"` | `video.frames(path)` |
| `stray` | `stray.probe(root)` after `stray.unpack` | `stray.frames(root, info)` |
| `rosbag` | `rosbag.probe(path, topic)` plus `kind` and `topic` | `rosbag.frames(path, topic, clock=info["clock"])` |

For a rosbag, `extra` is a dictionary that the probe fills with the header stamps and the log times of all frames. An unknown kind stops the stage with `unknown input kind '<kind>' in job.json`. A rosbag job without a topic stops it with `choose the bag's camera topic first`.

## Video files

The app decodes video with PyAV, which bundles FFmpeg, because the cluster has no `ffmpeg` command. The functions are `open_video`, `probe` and `frames` in `video.py`.

### Opening a video

`open_video(path, options)` opens the file with `av.open` and takes the first video stream. The optional `options` are FFmpeg demuxer options, such as the Stray Scanner option below. The stream decodes with `thread_type = "AUTO"`. An unreadable file stops the stage with `cannot read <path>: <error>`. A file without a video stream stops it with `<path> has no video stream`.

### Probing a video

`probe(path)` decodes every frame once and counts the frames, because the frame count in the headers can be wrong. A file without a decodable frame stops the stage with `no frames decoded from <path>`. The function returns the facts below.

| Key | Content |
|---|---|
| `n_frames` | the number of decoded frames |
| `duration_s` | the stream duration, else the container duration, else the frame span, in s, 4 decimals |
| `fps` | `n_frames / duration_s`, 4 decimals, or null for a zero duration |
| `width`, `height` | the upright size in pixels, swapped when the rotation is an odd number of quarter turns |
| `rotation` | the rotation of the first frame in degrees, as PyAV reports it |
| `codec` | the codec name, such as `h264` or `hevc` |
| `hdr` | `"HLG"`, `"PQ"` or null |
| `bit_depth` | the bits of the first component of the pixel format, or null |

The frame span is `(t_last - t_first) * n / max(n - 1, 1)`. The span counts the period of the last frame, so 30 frames at 30 frames per second (fps) give 1 s. The high dynamic range (HDR) key comes from the color transfer characteristic of the codec context, else of the first frame. The value 18 (ARIB STD-B67) gives hybrid log-gamma (HLG). The value 16 (SMPTE 2084) gives perceptual quantizer (PQ).

### Decoding frames

`frames(path, keep, width, turns, options)` yields `(index, time_s, rgb)` in display order. The index counts the decoded frames from 0. The time is the frame's own presentation time from PyAV, in seconds. Phone video has a variable frame rate, so the app never derives a time from the index.

- `keep` is a set of frame indices, or None for all frames. The decoder stops after the largest index in the set.
- `width` is the width of the upright output, or None for the full size. The height follows the aspect ratio, rounded to whole pixels. PyAV scales the frame while it converts the frame to RGB.
- `turns` is a number of counterclockwise quarter turns that replaces the container's rotation. Without it, the frame gives the turn: k = (rotation div 90) mod 4.
- `options` passes FFmpeg demuxer options to `open_video`.

PyAV leaves each frame as stored and reports its rotation. The function turns the frame upright with `np.rot90(rgb, k)`. When the caller gives `turns`, the function ignores the container's rotation, so no frame turns twice. A phone's HDR video becomes 8-bit RGB without tone mapping, so its colors look flat. The probe reports `hdr` so that the browser page can warn the user (see the chapter "The browser interface and the demo gallery").

## Rosbags

The module `rosbag.py` reads camera images, LiDAR scans and transforms from a bag with rosbags 0.11.8. The rosbags package is pure Python, so it needs no ROS installation. This section covers the camera images. The LiDAR scans and the transforms get one paragraph at the end of the section.

### Bag formats and the typestore

The rosbags package reads a ROS 1 `.bag` file, a ROS 2 bag folder and a single ROS 2 `.mcap` or `.db3` file. The web upload sends one file, so a ROS 2 bag arrives as one `.mcap` or `.db3` file. `open_bag(path)` opens the bag with the rosbags `AnyReader`. The package reads only a lower-case `.bag` suffix as ROS 1. A file can have an upper-case suffix, such as `UP.BAG`. The code then links the file into a temporary folder under the name `bag` plus the lower-case suffix, and it opens the link.

A **typestore** is the set of message definitions that rosbags uses to decode messages. `typestore()` builds the ROS 2 Humble typestore once per process. It adds the Livox types `CustomMsg` and `CustomPoint` of the packages `livox_ros_driver`, `livox_ros_driver2` and `livox_interfaces`. `open_bag` passes this typestore as the default. The package uses the default for a bag without message definitions, such as a Humble-era `.db3` file.

The package uses the default typestore only when no topic of the bag has a definition. A bag can define its camera types but not the Livox types. For such a bag, `add_types` registers each type that the bag lacks and the default typestore has, with the field types that the type uses. The bag's own definitions stay. A failure prints `warning: cannot add the message types <names> (<error>)`, and the reading goes on.

Any error while the bag opens stops the stage with `cannot read <path>: <error>`. The causes include the errors of rosbags, `OSError`, and errors of struct, YAML and SQLite.

### Listing the camera topics

`image_topics(path, previews, side, progress)` lists the camera topics in one pass over the bag. It reads every message of the topics of type `sensor_msgs/msg/Image`, `sensor_msgs/msg/CompressedImage` and `sensor_msgs/msg/CameraInfo`. It also reads every message of `/tf` and `/tf_static`, also under a namespace such as `/robot/tf`. For each image topic, it records the message count and the first, middle and last messages. It also records the header stamp of every message and the `frame_id` of the first message. For each camera_info topic, it keeps the first message.

The pass reports its progress to `progress` as the share of the bag's time span behind it. It reports each time that share grows by 0.02. After the pass, the function lists the LiDAR topics from their first messages and lists the transform links. It then builds a record for each image topic, in the order of the topic names.

A topic goes under `"skipped"`, with its `topic`, `type` and `why`, in the cases below.

| Case | `why` |
|---|---|
| the topic has no messages | `no messages` |
| a CompressedImage whose format names `compressedDepth`, or whose first part is a depth encoding | `depth image (<format>)` |
| an Image of width or height 0 | `empty image (WxH)` |
| an Image with the encoding `16UC1`, `32FC1`, `16SC1` or `64FC1` | `depth or float image (<encoding>)` |
| an Image with another encoding that the decoder lacks, such as `yuv422` | `encoding <encoding> is not supported` |
| the middle, first and last messages all fail to decode | `cannot decode: <error>` |

The first message decides the first five cases (`unusable`). The preview decides the last case.

### Rectified topics and the camera_info topic

A **rectified** topic shows images without lens distortion. The value is true when the topic name has a segment that starts with `rect`, such as `image_rect` or `rect_color`. The test is the pattern `(^|[/_])rect`, without regard to case (`named_rect`). Otherwise the camera_info of the topic decides: all-zero distortion coefficients give true, and a nonzero coefficient gives false. The value stays null without a camera_info. It also stays null for an uncalibrated camera_info, which has an empty `D` or an all-zero `K`.

The ROS `camera_info_manager` sends such an uncalibrated message when it has no calibration file. Such a message says nothing about the lens, so the listing does not call the topic rectified.

The **camera_info topic** of an image topic comes from its name (`info_topic`). The function removes the trailing segments `image`, `image_raw`, `image_rect`, `image_color`, `image_mono`, `image_rect_color`, `image_rect_mono` and `compressed`. It then appends `camera_info`. For example, `/cam/image_rect/compressed` gives `/cam/camera_info`.

The listing sorts the topics with the rectified ones first, then by message count, highest first, then by name. Multi-View SAM 3D (MV-SAM3D) and Depth Anything 3 expect pinhole images. The browser page therefore warns about raw topics with lens distortion. The listing itself undistorts nothing. The `extract` stage can undistort the frames with an uploaded calibration (see "Undistortion" below).

### The topic record

| Key | Content |
|---|---|
| `topic`, `type` | the topic name, and `Image` or `CompressedImage` |
| `count` | the number of messages read |
| `duration_s`, `rate_hz` | from `span` over the topic's clock (see below) |
| `width`, `height`, `format` | from the preview message: `jpeg` or `png`, or the Image encoding |
| `rectified` | true, false or null (see above) |
| `camera_info` | the camera_info topic when the bag has it, else null |
| `distortion` | `{"model", "max_abs_d"}` from the camera_info, else null |
| `frame_id` | the first message's `frame_id`, without spaces and a leading `/` |
| `camera_axes`, `camera_axes_from` | optical or body axes, and the rule that decided |
| `tf_links` | for each LiDAR topic: `static`, `dynamic` or null |
| `preview` | `frames/topic_previews/<i>.jpg`, added by the `topics` stage |

`max_abs_d` is the largest absolute distortion coefficient, with 6 decimals. The ROS transform library (TF) links the camera frame to the LiDAR frames. The keys `camera_axes`, `camera_axes_from` and `tf_links` serve the metric scale (see the chapter "Metric scale from LiDAR").

The preview is the middle message (index `count div 2`), else the first, else the last message that decodes. The function scales it to a long side of `side` pixels, 320 in the `topics` stage, and never enlarges it.

### Frame times: header stamps or log time

Each topic has one clock for all its frames. The **header clock** uses `header.stamp`. The **log clock** uses the log time, the time when the recorder writes the message. `stamp_clock` chooses the header clock only when every stamp is set and each stamp comes after the one before.

The function counts the bad stamps as `stamp_warnings`. A bad stamp is a zero first stamp, or a later stamp that is zero or not after the one before. One bad stamp moves the whole topic to the log clock. A topic whose stamps are all zero uses the log clock without a warning, because it has no stamps at all.

`span(t0, t1, n)` gives the duration and the rate of n messages. Here t0 and t1 are the first and the last time, in nanoseconds. The duration is `(t1 - t0) / 1e9 * n / max(n - 1, 1)` seconds, so it counts the period of the last message. The rate is `n / duration`, or null for a zero duration. Both values have 4 decimals.

### Probing one topic

`probe(path, topic, stamps_out)` gives the facts of one image topic, with the keys of the video probe. It first tests the topic with `connections`. A missing topic stops the stage with `the bag has no topic <T>`. A topic of another type stops it with `<T> is <type>, not a camera image topic`.

The probe deserializes every message of the topic. The first message must be usable, else the stage stops with `<T>: <why>`, with a reason of the table above. The size comes from the first message whose size `describe` can read, so a corrupt message before it does no harm. A topic without messages stops with `<T> has no messages`. A topic without a readable message stops with `cannot decode any message of <T>`.

| Key | Content |
|---|---|
| `n_frames` | the number of messages |
| `duration_s`, `fps` | `span` from the earliest to the latest time of the topic's clock |
| `width`, `height` | the size of the first readable message |
| `rotation` | 0, because bag images carry no rotation |
| `codec` | `Image <encoding>` or `CompressedImage <jpeg or png>` |
| `hdr` | null |
| `bit_depth` | 16 for `mono16`, else 8 |
| `clock` | `header` or `log` |
| `stamp_warnings` | the number of bad header stamps |

With `stamps_out`, the probe also returns the header stamp (`header_ns`) and the log time (`log_ns`) of every message, in frame order. The `frames` stage writes both lists into `stamps.json`.

### Decoding compressed images

A CompressedImage message holds a JPEG or PNG file. `codec(msg)` names the codec for the record. The name is `png` when the format string holds `png`, and `jpeg` when it holds `jpeg` or `jpg`. Otherwise the first bytes of the data decide: `FF D8` gives `jpeg`, and `89 PNG` gives `png`. A format string such as `rgb8; jpeg compressed bgr8` therefore gives `jpeg`.

`decode(msg, width)` opens the data with Pillow, whatever the name. With a width, it first sets Pillow's draft mode. A JPEG then decodes at half, a quarter or an eighth of its size when that is enough for the width. A 16-bit PNG goes through `gray8` (below), and any other mode converts to RGB. The function then resizes the image to the width with bilinear filtering.

### Decoding raw images

An Image message holds raw pixels. `unpack(msg)` reads the encodings below.

| Encoding | Bytes per pixel | Conversion to RGB |
|---|---|---|
| `rgb8` | 3 | none |
| `bgr8` | 3 | the channel order reversed |
| `rgba8` | 4 | the alpha channel dropped |
| `bgra8` | 4 | the channel order reversed and the alpha dropped |
| `mono8` | 1 | the gray value copied into three channels |
| `mono16` | 2 | scaled to 8 bits by the frame's maximum (`gray8`) |
| `bayer_rggb8`, `bayer_bggr8`, `bayer_gbrg8`, `bayer_grbg8` | 1 | each 2 × 2 cell gives one RGB value (`debayer`) |

Each row of the message holds `step` bytes, which can include padding at the end. The function reads `height × step` bytes and keeps the first `width × bytes per pixel` bytes of each row. A `mono16` image uses the byte order that `is_bigendian` gives. An empty image stops with `an empty WxH image`. A step or a data size that is too small stops with `a WxH <encoding> image with step S does not fit in N bytes`.

`gray8(a)` multiplies a 16-bit image by 255 divided by its maximum, and a maximum of 0 counts as 1. It rounds the result to uint8 and copies it into three channels. Each frame therefore uses its own scale.

`debayer(a, pattern)` reads the Bayer mosaic in 2 × 2 cells. The pattern names the cell row by row, for example `rggb`. Each cell gives red from its red pixel, blue from its blue pixel, and green as `(g1 + g2 + 1) div 2` of its two green pixels. All four pixels of the cell get that RGB value. An odd last row or column copies its neighbour. The output therefore keeps the full size at half the color resolution.

`decode` resizes a raw image with bilinear filtering only when its width differs from the requested width.

### Reading the frames of a topic

`frames(path, topic, keep, width, clock)` yields `(index, time_s, rgb)` in log-time order, which is the order of recording. The index is the message index. Without a `clock`, the function first reads all the stamps of the topic to choose the clock. The `frames` and `extract` stages pass the clock from the probe, which saves that pass.

The first message sets the time origin, also when `keep` leaves it out. That message must be usable, else the stage stops with `<T>: <why>`. A frame's time is its stamp or its log time minus the origin, in seconds. With `keep`, the function deserializes only the kept messages, and it stops after the largest kept index.

A message that fails to decode becomes a black frame, so that the frame indices stay the message indices. The function prints `warning: cannot decode message <i> of <T> (<error>); it counts as a black frame`. The black frame has the size of the first frame that decodes. Undecodable frames before that frame wait, and they come out black once the function knows the size. When no message decodes at all, the stage stops with `cannot decode message <i> of <T>: <error>`.

### Intrinsics from camera_info

`camera_model(path, topic)` reads the intrinsics of a camera topic from the first message of its camera_info topic. The function returns None without a camera_info or without a usable matrix. Otherwise it returns `{"K", "D", "model", "R", "size", "source"}`. Two callers use the function. The server's Start request tests the intrinsics before any GPU stage runs (`jobs.lidar_settings`). The `lidar` stage projects the LiDAR points with them (see the chapter "Metric scale from LiDAR").

The function first finds the image size: the size of the first message that `describe` can read (`image_size`). Without one, it stops with `cannot decode any message of <T>`. It reads `K` (9 values), the left 3 × 3 block of `P` (12 values) and `D` from the camera_info. It accepts the ROS 2 field names `k`, `p`, `d`, `r` and the ROS 1 names `K`, `P`, `D`, `R`.

The topic decides which matrix the function uses:

- A topic with a `rect` segment in its name uses `P` and no distortion. It falls back to `K` only when `P` is unusable and `D` is all zero.
- Another topic with an all-zero `D` uses `K` and no distortion. It falls back to `P` when `K` is unusable.
- Any other topic uses `K`, `D` and the distortion model. The model names follow `lidar_scale.distortion`: `plumb_bob`, `rational_polynomial`, `equidistant` and their aliases.

A matrix is **unusable** when a value is not finite or when its last row is not [0, 0, 1]. It is also unusable when fx or fy is under 0.1 (`MIN_FOCAL`) times the long side of the camera_info's image. That rule catches zero and identity placeholders. A principal point outside the camera_info's image makes the matrix unusable too. An unknown distortion model raises `ValueError` with the message `<camera_info topic>: <error>; use a rectified topic or give K and D in the calibration`.

The matrix then follows the region of interest (`roi`) and the binning of the camera_info. The function subtracts the `roi` offset from the principal point and divides the matrix by `binning_x` and `binning_y`, each at least 1. A camera_info with a size of 0 × 0 counts as a camera_info for the size of the topic's images. A camera_info for another image size gives a scaled matrix. The aspect ratios must agree within 1% (`ASPECT_TOL`). Otherwise the function raises `<camera_info topic> is for WxH images but <T> has WxH images; give K and D in the calibration`.

`rescale(M, sx, sy)` scales a matrix for an image scaled by sx and sy, with pixel centres at integers. The focal lengths scale by sx and sy, and the principal point moves as u' = (u + 0.5) × sx − 0.5. The record's `source` then ends with `, scaled from WxH`.

`R` turns points from the camera's TF frame into the frame that the matrix projects. It is the camera_info's `R`, the rectification of a stereo pair, when the matrix comes from `P`. Otherwise it is the identity. `rotation(a)` accepts `R` only as a proper rotation: 9 finite values, `R R^T` within 0.001 of the identity (`lidar_scale.ORTHONORMAL_TOL`), and a positive determinant. An unset `R` holds zeros, so it gives the identity.

| `source` | Matrix |
|---|---|
| `<camera_info topic>: P (rectified)` | the left 3 × 3 block of P, no distortion, with R |
| `<camera_info topic>: K (no distortion)` | K, no distortion, R the identity |
| `<camera_info topic>: K and D (<model>)` | K with the distortion coefficients, R the identity |

At Start, for a rosbag job with LiDAR, `jobs.lidar_settings` turns these results into 400 answers. A missing matrix gives `<T> has no usable camera_info (<camera_info topic>); give K (and D) in the calibration`. A failure to read the bag gives `cannot read the intrinsics of <T>: <error>`. A calibration file with its own `K` replaces the camera_info, and then the function does not run (see the chapter "Metric scale from LiDAR").

### LiDAR scans and transforms

`rosbag.py` also lists the LiDAR topics, decodes PointCloud2 and Livox messages and reads the transforms of `/tf` and `/tf_static`. It finds the chain of transforms from a LiDAR frame to the camera frame. It also decides whether the camera frame has optical or body axes. The `topics` stage writes the listing into `topics.json` under `lidar`, `lidar_skipped` and `tf`. A problem with a LiDAR topic or a transform never fails the listing. The functions `lidar_topics`, `decode_pointcloud2`, `decode_livox`, `scans`, `transforms`, `tf_chain`, `camera_axes_from` and `camera_to_lidar` serve the metric scale (see the chapter "Metric scale from LiDAR").

## Stray Scanner captures

The module `stray.py` reads an iPhone LiDAR capture that Stray Scanner exports. It unpacks the zip, probes the capture and yields its frames upright. It also reads the intrinsics and the depth.

### The export

README note 9 describes the export folder as below. The code reads these files, but it cannot confirm the device facts, such as the codec and the size of the video. According to that note, the video uses High Efficiency Video Coding (HEVC) on most phones.

| File | Content |
|---|---|
| `rgb.mp4` | the color video, 1920 × 1440 px on most phones, stored in landscape as the sensor sees it |
| `depth/NNNNNN.png` | z-depth in mm, uint16, 256 × 192 px, aligned with the color camera |
| `confidence/NNNNNN.png` | ARKit's confidence of each depth pixel: 0, 1 or 2 |
| `odometry.csv` | one row per frame: timestamp, frame, x, y, z, qx, qy, qz, qw, and in newer versions fx, fy, cx, cy |
| `camera_matrix.csv` | the intrinsics of the last frame |
| `imu.csv` | the log of the inertial measurement unit (IMU) |

The files `odometry.csv` and `camera_matrix.csv` hold comma-separated values (CSV). The module docstring describes how Stray Scanner writes the files. One counter numbers every saved frame: its row of `odometry.csv`, its frame of `rgb.mp4` and its names in `depth/` and `confidence/`. A frame gets no depth image when ARKit gives it no depth. It gets no confidence image when ARKit gives no confidence map.

The pose is `q_WA q_AC`, with `q_AC` a half turn about x. So the pose is camera-to-world in OpenCV camera axes: x right, y down, z forward. The world is ARKit's world, with +y up.

### Unpacking the zip

`unpack(zip_path, dest)` returns the root of the unpacked export, `dest/export`. `video.source` calls it with `dest = J/video/stray`, the folder next to the zip. The `frames` stage unpacks the zip the first time. Later calls from `extract` and the `lidar` stage return at once. The function treats the zip as untrusted.

The function works in these steps:

1. It reads `dest/.unpacked.json`. When that record holds the zip's size in bytes and its `mtime_ns`, and every listed member exists, the function returns at once.
2. It creates `dest` with mode 0700. It deletes `.unpacked.json`, and it deletes `.tmp/` and `export/` from an earlier zip or an interrupted run.
3. It counts the entries of the zip's central directory itself (`_entries`), before `zipfile` reads the directory. The `zipfile` module builds an object for every entry before any code can count them, so a huge directory could exhaust the memory.
4. It opens the zip with `zipfile` and tests every entry (`members`).
5. It streams each member into a new file under `.tmp/`, with mode 0600, in chunks of 1 MB. It counts the real bytes against the size in the header and against the remaining allowance.
6. It renames `.tmp/` to `export/`. It then writes `.unpacked.json` last, as the done marker.

`.unpacked.json` holds `bytes`, `mtime_ns`, `root` (`"export"`) and `members`, the sorted list of the extracted paths.

The function skips directories, `__MACOSX/` entries and `._*` files. The folder of the single `rgb.mp4` is the root of the export, so the zip can have a top folder or none. The function extracts only `rgb.mp4`, `odometry.csv`, `camera_matrix.csv` and `imu.csv` under that root, and the images `depth/NNNNNN.png` and `confidence/NNNNNN.png`. The six digits must be ASCII digits (`FRAME_FILE`). The function never reads other entries, such as `notes.txt`, so the limits do not apply to them.

| Rule | Message |
|---|---|
| at most 200,000 entries (`MAX_ENTRIES`) | `the zip has more than 200000 entries; zip one Stray Scanner export` |
| a central directory of at most 64 MB (`DIR_MAX`) | `the zip's list of entries takes X, more than 64.0 MB; zip one Stray Scanner export` |
| no name with a backslash, an absolute path, a drive letter, `..` or a NUL byte | `the zip has an entry with <reason> (<name>); zip the export folder again` |
| no symbolic link | `the zip has a symlink (<name>); zip the export folder again` |
| at least one `rgb.mp4` | `the zip has no rgb.mp4; zip the Stray Scanner export folder (with rgb.mp4, depth/ and odometry.csv)` |
| at most one `rgb.mp4` | `the zip has N rgb.mp4 files (<names>); zip one Stray Scanner export` |
| each extracted member once | `the zip holds <name> twice; zip the export folder again` |
| no encryption | `<name> is encrypted in the zip; zip the export without a password` |
| stored or deflated members only | `<name> uses compression method M, not deflate; zip the export again with the usual (deflate) compression` |
| a member at most 200 times its compressed size (`MAX_RATIO`) | `<name> unpacks to more than 200 times its compressed size; this is not a Stray Scanner export` |
| a total of at most min(4 × zip size + 1 GB, 40 GB) | `unpacked, the export would take X, more than Y for a Z zip; this is not a Stray Scanner export` |

The unpacker refuses the bzip2 and Lempel-Ziv-Markov chain algorithm (LZMA) methods, because `zipfile` does not limit their memory while it reads. During the streaming, a member that gives more bytes than its header says stops with `<name> unpacks to more bytes than the zip says; this is not a Stray Scanner export`. A total past the allowance stops with `the export unpacks to more bytes than the zip allows; this is not a Stray Scanner export`.

Other failures delete `.tmp/` and give a plain reason. A file that is not a readable zip stops with `<zip name> is not a readable zip: <error>`. The causes are `BadZipFile`, `zlib.error`, `EOFError`, `NotImplementedError` and `UnicodeDecodeError`. An operating system error, such as a full disk, stops with `cannot unpack <zip name>: <error>`.

### Reading odometry.csv

`read_odometry(root)` reads `odometry.csv` with the `csv` module, as UTF-8 text with an optional byte order mark. It skips empty rows and strips spaces from the header names. It reads those of the columns `timestamp`, `frame`, `x`, `y`, `z`, `qx`, `qy`, `qz`, `qw`, `fx`, `fy`, `cx` and `cy` that the file has. The columns `frame`, `qx`, `qy`, `qz` and `qw` are required. The function sorts the rows by frame number.

The function returns `frame` (int), `timestamp`, `position` (N × 3), `quat` and `intrinsics`. The array `quat` holds qx, qy, qz and qw (N × 4), and `intrinsics` holds fx, fy, cx and cy (N × 4). An optional column that the file lacks gives null. HARPOR uses the quaternions for the upright turn and the timestamps in the `lidar` stage. It reads the positions but uses them nowhere.

| Problem | Message |
|---|---|
| no file | `the export has no odometry.csv, so its frames cannot be turned upright; this export is not supported` |
| not UTF-8 | `odometry.csv is not UTF-8 text; this export is not supported` |
| a `csv` error, such as a field over 131,072 bytes | `odometry.csv cannot be read: <error>; this export is not supported` |
| a required column absent | `odometry.csv has no <columns> column; this export is not supported` |
| a value that is not a number | `odometry.csv has a row that is not all numbers; this export is not supported` |

### Probing a capture

`stray.probe(root)` gives the facts of a capture. It refuses an export whose frames cannot pair one by one with their depth images and poses. It works in this order:

1. It reads `odometry.csv` (see above).
2. It probes `rgb.mp4` with `video.probe`, without the edit list (see below).
3. It requires one odometry row per video frame, and frame numbers 0 to N − 1.
4. It requires depth images, none past the last frame, and depth images for at least half of the frames (`MIN_DEPTH_SHARE`, 0.5).
5. It opens the first depth image for its size, which must be at most 2^20 pixels (`MAX_DEPTH_PIXELS`).
6. It finds the upright turn k from gravity, and it builds the warnings.

The pairing goes by number. Frame i of `rgb.mp4`, the odometry row with frame i and `depth/NNNNNN.png` with NNNNNN = i describe one moment.

| Problem | Message |
|---|---|
| the frame and row counts differ | `rgb.mp4 has N frames and odometry.csv has M rows; ...` |
| the frame numbers are not 0 to N − 1 | `odometry.csv's frame column is not 0 to <N-1>, one row for each frame; ...` |
| no depth images | `the export has no depth images (depth/000000.png, ...); ...` |
| a depth image past the last frame | `depth/NNNNNN.png is past the last of rgb.mp4's N frames; ...` |
| depth for under half of the frames | `only D of rgb.mp4's N frames have a depth image; ...` |
| the first depth image does not open | `<first> cannot be read (<reason>); ...` |
| the first depth image has over 2^20 px | `<first> is WxH, larger than a phone's depth images; ...` |

Each message ends with `this export is not supported`. The messages name images by their path in the export, never by their path on the server.

The probe returns the keys of `video.probe` with these changes and additions:

| Key | Content |
|---|---|
| `kind` | `"stray"` |
| `rotation` | 90 × k, the upright turn from gravity |
| `rotation_source` | `"gravity"` |
| `container_rotation` | the rotation that the mp4 itself reports |
| `width`, `height` | the size after the turn k |
| `n_depth`, `n_confidence`, `n_odometry` | the counts of depth images, confidence images and odometry rows |
| `depth_size` | [width, height] of the first depth image |
| `upright_agreement` | the share of voting frames whose own turn is k, 4 decimals, or null |
| `warnings` | the warnings below |

The warnings do not stop the analysis:

- `D of the N frames have no depth image, so they have no LiDAR samples`.
- `the export has no confidence/ images, so the LiDAR scale uses every depth pixel`.
- `C of the D depth images have no confidence image, so those frames have no LiDAR samples`.
- `the camera looked straight up or down in every frame, so gravity gives no turn; the frames are left as stored`.
- `only P% of the frames are upright when turned X degrees (gravity in the image); the phone turned during the capture, so the other frames come out sideways`. This warning appears when the agreement is under 0.8 (`MAX_DISAGREE`, 0.2).
- `the depth images are WxH but the video is WxH, another aspect ratio; the depth is scaled to the video in each direction`. This warning appears when the aspect ratios differ by more than 1%.

### The edit-list trap

Stray Scanner writes frame 0 one tick before the start time of its writer. The edit list of the mp4 therefore hides frame 0. A reader that follows the edit list gets N − 1 frames that start at saved frame 1. Such a reader pairs every color frame with the next frame's depth and pose.

So `stray.probe` and `stray.frames` read `rgb.mp4` with the FFmpeg demuxer option `ignore_editlist` set to `"1"` (`stray.OPEN`). The probe also requires that the frame count equals the number of odometry rows. Read this way, frame 0 has a time before 0.

### The upright turn from gravity

`rgb.mp4` stores each frame in landscape as the sensor sees it, and it has no rotation tag. The file therefore holds a portrait capture a quarter turn off, and nothing in the file turns it back. `upright_turns(quats)` finds the turn from gravity in the poses.

ARKit's world has +y up. The direction of up in the camera is `R_wc^T (0, 1, 0)`, the second row of the camera-to-world rotation. For a unit quaternion (x, y, z, w), the image x and y parts of that direction are `2 (x y + z w)` and `1 - 2 (x^2 + z^2)`. A frame votes when that vector in the image is longer than 0.1 (`MIN_TILT`) and its quaternion is not empty. A frame that looks straight up or down does not vote, because up then lies along the optical axis.

The function averages the unit up vectors of the voting frames, which gives their circular mean. It then picks the one k of counterclockwise quarter turns that brings the mean closest to (0, −1), the top of the image. One quarter turn maps a direction (dx, dy) to (dy, −dx). The scores of k = 0, 1, 2 and 3 are −dy, dx, dy and −dx, and the largest score wins. The agreement is the share of voting frames whose own up gives the same k. Without a voting frame, k is 0 and the agreement is null.

The capture uses one k for all its frames. `stray.turns(info)` gives k from the probe's `rotation`. `video.frames(..., turns=k)` uses k in place of the container's rotation, so no frame turns twice.

### Frames of a capture

`stray.frames(root, info, keep, width)` calls `video.frames` on `rgb.mp4` with `turns=k` and the option `ignore_editlist`. It yields the frames upright, numbered 0 to N − 1 like the odometry rows and the depth images.

### Intrinsics of a capture

`stray.intrinsics(root, n_frames)` gives a 3 × 3 matrix K for each frame, at the stored size of the video, and its source. The source is `odometry.csv` when that file has fx, fy, cx and cy for every frame 0 to N − 1. These values must be finite, and fx and fy must be above 0.

Otherwise the source is `camera_matrix.csv`, whose one matrix serves every frame. That file must hold at most 4,096 bytes (`MAX_CAMERA_MATRIX`) and three rows of three finite numbers. Its last row must be 0 0 1, and fx and fy must be above 0. Otherwise the function returns (None, None) without an error. Only the LiDAR points of the Inputs tab use these intrinsics. The metric scale of a Stray capture needs no intrinsics (see the chapter "Metric scale from LiDAR").

### Depth and confidence

`stray.depth_points` reads the depth image and the confidence image of one frame. It keeps the pixels with confidence 2, which is ARKit's high confidence (`MIN_CONF`), and a depth from 0.1 m to 5 m (`Z_RANGE`). The depth images hold millimetres (`DEPTH_UNITS`, 1000). The function maps each kept pixel to the upright frame. The `lidar` stage uses these samples for the metric scale, and the Inputs tab shows the camera points (see the chapter "Metric scale from LiDAR").

## The topics stage

The `topics` stage runs `video.topics(J)` for a rosbag job. Another input stops it with `topics is for a rosbag job; this job's input is a video` or `... a Stray Scanner capture`. The runner skips the stage for those inputs, so this message appears only when someone runs the subcommand by hand.

1. The stage calls `rosbag.image_topics` with previews of long side 320 px (`THUMB_SIDE`). It reports the reading as `PROGRESS` from 0 to 0.95.
2. It deletes the previews of an earlier listing, `J/frames/topic_previews/*.jpg`.
3. It saves the preview of each topic as `J/frames/topic_previews/<i>.jpg` with JPEG quality 85. Here i is the place of the topic in the sorted list. Each file goes through a temporary name and a rename.
4. It adds `"preview": "frames/topic_previews/<i>.jpg"` to each topic record.
5. It prints one line for each topic and for each skipped topic.
6. It writes `J/frames/topics.json` last, with indent 1.

`topics.json` holds the keys `topics`, `skipped`, `lidar`, `lidar_skipped` and `tf`. The folders `frames/` and `topic_previews/` get mode 0700. When `topics.json` lists no camera topic, the runner fails the stage (`steps.guard`). The reason is `no camera image topics in the bag`, followed by `; not usable: <topic> (<why>), ...` when the bag has skipped topics.

## The frames stage

The `frames` stage runs `video.analyze(J)`. It decodes the input once. In that pass it measures every frame, keeps a thumbnail of every frame and writes a small preview video. It then chooses the candidate frames and writes `J/frames/meta.json`.

### The decoding pass

1. The stage probes the input. It prints one line with the frame count, the duration, the rate, the size, the codec, the rotation, HDR and the bit depth.
2. For a rosbag, it prints which clock times the frames. For a Stray Scanner capture, it prints the depth and pose counts, the turn, the agreement and each warning.
3. For bad header stamps, it prints `warning: N header stamps are zero, go backwards or repeat; the frames are timed by log time`.
4. It decodes every frame at an upright width of at most 960 px (`METRIC_WIDTH`).
5. For each frame, it computes the sharpness and exposure measures below. It saves a JPEG thumbnail of quality 80 in memory, and it hands the frame to the preview.
6. It prints `PROGRESS` every `max(1, n // 50)` frames, from 0.05 to 0.95.

The stage keeps every thumbnail in memory as JPEG bytes, about 15 kB each, until it knows the candidates. A thumbnail has a long side of at most 320 px and is never larger than the frame.

### Sharpness and exposure

The stage turns each frame into gray as 0.299 R + 0.587 G + 0.114 B (`gray`). `frame_stats` then gives four measures.

| Measure | Definition |
|---|---|
| `lv` | the variance of the 3 × 3 Laplacian of the gray frame: the four neighbours minus 4 times the centre |
| `luma` | the mean gray value, from 0 to 255 |
| `clip_hi` | the share of pixels at 250 or above |
| `clip_lo` | the share of pixels at 5 or below |

The Laplacian variance depends on the texture of the scene. So the stage divides it by the median `lv` of the frames within 0.5 s before and after the frame (`relative`). This **relative sharpness** `rel` shows motion blur as a dip, whatever the texture of the scene. A window median of 0 gives a `rel` of 0.

### Candidates

`candidates(times, rel, luma, duration)` chooses at most one frame per time bin. The number of bins K is 2 per second of video, clipped to the range 16 to 32. The bins cut the duration into K equal parts, from the time of the first frame. Within each bin, only the frames in the central 60% count, so two candidates are never next to each other.

The bin gives the frame with the highest `rel` among those frames. That frame becomes a **candidate** when it is sharp and well exposed: `rel` at least 0.6, and `luma` from 30 to 225. A bin without such a frame gives no candidate. The result is the sorted list of distinct candidates, because the bins of a zero duration all give the same frame.

| Rule | Value | Reason |
|---|---|---|
| bins per second | 2 | K = round(2 × duration) |
| bin count K | 16 to 32 | at least 16 and at most 32 candidates |
| central share of a bin | 60% | the bin leaves out 20% at each end, so candidates are never neighbours |
| sharpness floor | `rel` ≥ 0.6 | a blurred frame gives no candidate |
| exposure range | 30 ≤ `luma` ≤ 225 | a dark or bright frame gives no candidate |
| sharpness window | 0.5 s on each side | the median for `rel` |

### Thumbnails

The stage writes a thumbnail for every frame of an input with up to 600 frames (`MAX_THUMBS`). A longer input gets every `ceil(n / 600)`-th frame plus every candidate. The files are `J/frames/thumbs/<idx>.jpg`. The stage deletes the thumbnails of an earlier analysis that the new list lacks, such as those of another topic of the same bag.

### The preview video

The stage writes `J/frames/preview.mp4` in the same decoding pass, for the Preview of the results page. The class `Preview` takes every frame and keeps every stride-th frame. `preview_plan(info)` gives the size and the stride.

| Property | Value |
|---|---|
| codec | H.264 with libx264, pixel format yuv420p |
| quality | constant rate factor (CRF) 28, preset `veryfast` |
| keyframes | one every 2 s |
| container | MP4 with the index first (`movflags +faststart`), so that it plays before it is all loaded |
| size | the upright size scaled to a long side of at most 640 px, both sides even, never enlarged |
| stride | the smallest stride that brings the mean rate to at most 15 fps, with 1% leeway |
| time base | `Fraction(1, 90000)` s |

The stride is `max(1, ceil(0.99 * fps / 15))`. The 1% leeway exists because the rate comes from a measurement: a 15.1 fps input keeps every frame. The preview takes the analysis frames, which are at most 960 px wide, and scales them with area filtering. The format yuv420p needs even sides. The preview shows the frames upright, and it has no rotation tag.

A kept frame's time in the preview is its time in `meta.json` minus t0, the time of frame 0. So the preview starts at 0, also for a Stray capture, whose frame 0 has a time before 0. A kept frame less than 2 ms after the kept frame before it moves to 2 ms after that frame (`PREVIEW_GAP`, 180 ticks). Bursts of messages in a bag timed by log time cause such frames. The rule makes sure that a seek 1 ms after a frame's time shows that frame. The record's `moved` lists those frames with their times in the preview.

The stage writes the preview under the temporary name `.tmp_preview.mp4` and renames it before it writes `meta.json`. When the encoder fails, the stage prints `warning: no preview video (<type>: <message>)` and goes on without a preview. One cause is a PyAV build without libx264. The record is then `{"error": why}`, and the stage deletes any earlier `preview.mp4`, because that file would not match `meta.json`. When the decoding pass stops with an error, the class deletes the half-written file.

| `preview` key | Content |
|---|---|
| `file` | `frames/preview.mp4` |
| `width`, `height` | the preview size in pixels |
| `fps` | the input rate divided by the stride, 3 decimals |
| `stride` | the step between kept frames |
| `frames` | the number of kept frames |
| `t0` | the time of frame 0 in s, 4 decimals |
| `moved` | {frame index: time in the preview} of the moved frames |
| `bytes` | the file size |

### meta.json

The stage writes `J/frames/meta.json` last, with indent 1, because the server takes it as the done marker. The server sends the file to the page whole, so the file stays small. The absolute stamps of a bag therefore go to `stamps.json`.

| Key | Content |
|---|---|
| `video` | the probe facts of the input (see the probe of each kind above) |
| `times` | each frame's time in s, 4 decimals |
| `lv` | each frame's Laplacian variance, 2 decimals |
| `rel` | each frame's relative sharpness, 4 decimals |
| `luma` | each frame's mean gray, 2 decimals |
| `clip_hi`, `clip_lo` | each frame's clipped shares, 4 decimals |
| `candidates` | the sorted candidate indices |
| `thumbs` | the indices that have thumbnails |
| `thumb_size` | [width, height] of a thumbnail |
| `preview` | the preview record, or `{"error": why}` |

At the end, the stage prints the candidates. It also prints the median of `rel` and the share of frames below 0.6.

### stamps.json

For a rosbag, the stage writes `J/frames/stamps.json` before `meta.json`. The file holds `topic`, `clock`, `header_ns` and `log_ns`. The last two lists give every frame's header stamp and log time in nanoseconds, where index i is frame i. The stage keeps both lists whatever the clock. The `lidar` stage matches LiDAR scans to frames with them (see the chapter "Metric scale from LiDAR").

## The extract stage

The `extract` stage runs `video.extract(J)`. It is the first stage of a build, after the user presses Start. It writes the **pool**: the frames that Stage A works on, as full-size upright PNG files.

### The pool

The pool holds the candidates of `meta.json`. In manual mode, it also holds the user's picks. The user clicks frames on the page, and `job.json` `picks` holds their indices. The stage snaps each pick to the sharpest frame within 0.25 s (`snap`). That frame has the highest `rel` within 0.25 s of the pick, and a tie goes to the frame nearest the pick.

A pick outside the frames stops the stage with `pick <p> is not a frame of the video (0 to <n-1>)`. An empty pool stops it with `no usable frames: every candidate is blurred or badly exposed; pick frames by hand`. The stage sorts the pool and keeps each frame once. Each pool frame gets the **pool name** `f<idx:05d>`, for example `f00012` for frame 12.

### Pool frames

1. The stage deletes `J/frames/undistort.json`. It writes that file again below for a job that undistorts.
2. It creates `J/scene/images/` with mode 0700. It deletes the PNG files of frames that left the pool, because those frames would otherwise get masks too.
3. It decodes the pool frames at full size and upright, with the clock or the turn from `meta.json` `video`.
4. For a job with `"undistort": true`, it remaps each frame to a pinhole image (below).
5. It saves each frame as `J/scene/images/f<idx:05d>.png` with PNG compression level 1, through a temporary name and a rename.
6. It stops with `the input ended before frames [...]` when a pool frame never comes.
7. It writes `undistort.json` for a job that undistorts. It then writes `J/frames/pool.json` last.

`pool.json` holds three keys. `pool` is the sorted list of frame indices. `names` maps each index, as a string, to its pool name. `picks` maps each user pick, as a string, to its snapped frame, and it is empty in auto mode. The stage prints the number of frames and the picks that moved.

### Undistortion

A rosbag job can turn on undistortion with `job.json` `"undistort": true`. The server accepts the setting only for a rosbag job whose calibration file gives `K`, a nonzero `D` and `distortion_model`. Otherwise Start answers 400 with `undistort needs a rosbag job with a calibration that gives K, D and distortion_model`. The calibration file belongs to the metric scale (see the chapter "Metric scale from LiDAR").

`undistortion(job, frame_wh)` builds the remap from the size of the first pool frame:

1. It reads `K`, `D`, `distortion_model`, `image_size` and `sha256` from `job.json` `calibration`. Without `K`, or for another kind of input, it stops with the message of the Start test above.
2. It names the model with `lidar_scale.distortion`. A model error stops with `the calibration: <error>`. A calibration without a model stops with `undistort needs a distortion_model and D in the calibration; these frames have none`.
3. The calibration's K is for its `image_size`, or for the frames' size when the file gives none. For another size, the function scales K to the frames with `rosbag.rescale` when the aspect ratios agree within 1%. Otherwise it stops with `the calibration's K is for WxH images but the frames are WxH`.
4. It builds a pinhole camera of the same size (`lidar_scale.pinhole_like`). Its single focal length is the mean of fx and fy, and its principal point is the image centre, `((W - 1) / 2, (H - 1) / 2)`.
5. It computes, for each output pixel, where the pixel's ray lands in the distorted frame (`lidar_scale.undistort_map`).

The stage then samples each frame bilinearly at those places (`lidar_scale.remap`). An output pixel whose ray lands outside the distorted frame stays black. A later frame of another size stops with `frame <i> is WxH, not WxH as the frames before it`. A wide fisheye lens loses its outer ring, which a pinhole camera of that focal length cannot show.

The reason for undistortion is that MV-SAM3D and Depth Anything 3 expect pinhole images. The `lidar` stage then projects with the pinhole K and no distortion. The thumbnails, the preview and the sharpness measures stay those of the raw frames.

| `undistort.json` key | Content |
|---|---|
| `version` | 1 (`steps.UNDISTORT_VERSION`) |
| `K` | the pinhole matrix of the frames, 6 decimals |
| `size` | [width, height] of the frames |
| `source` | `{K, D, model, size}`: the calibration's matrix scaled to the frames, its coefficients and its model |
| `calibration_sha256` | the sha256 of the calibration file |
| `covered` | the share of output pixels that the distorted frame fills, 4 decimals |

The stage prints `undistorted with the calibration's <model> model: pinhole f <f> px, <p>% of each frame covered`.

### When the extract output goes stale

`steps.done("extract")` requires every frame of `pool.json` in `J/scene/images/`. For a job that undistorts, `undistort.json` must also have version 1 and the sha256 of the job's current calibration. An upload or a delete of the calibration therefore makes the frames stale. The runner then resumes a build from `extract` (see the chapter "The web app server, the job runner and the command line").

## Errors that reach the user

A stage stops with a Python `SystemExit` that holds a plain reason. Python prints the reason to the error stream, and the process exits with code 1. The stage's output and its error stream go to the stage log, `J/logs/<stage>.log`. The runner records the stage as failed. It sets `job.json` `error` to `<stage>: exit 1: <line>`, where the line is the last line of the log that is not a `PROGRESS` line. The job page shows that error.

The tables of the Stray Scanner sections list the reasons of a Stray capture. The tables below list the reasons of a video and of a rosbag.

| Video message | Cause |
|---|---|
| `<path> not found` | the job folder has no `job.json` |
| `the uploaded file <path> is missing` | the file of `video.path` does not exist |
| `cannot read <path>: <error>` | PyAV cannot open the file |
| `<path> has no video stream` | the file holds no video stream |
| `no frames decoded from <path>` | no frame decodes |
| `pick <p> is not a frame of the video (0 to <n-1>)` | a manual pick lies outside the frames |
| `no usable frames: every candidate is blurred or badly exposed; pick frames by hand` | the pool is empty |
| `the input ended before frames [...]` | a pool frame never comes |
| `warning: no preview video (...)` | the encoder fails, and the stage goes on |

| Rosbag message | Cause |
|---|---|
| `cannot read <path>: <error>` | rosbags cannot open the bag |
| `choose the bag's camera topic first` | `source.topic` is null |
| `the bag has no topic <T>` | the topic does not exist |
| `<T> is <type>, not a camera image topic` | the topic has another message type |
| `<T>: <why>` | the first message is unusable |
| `<T> has no messages` | the topic is empty |
| `cannot decode any message of <T>` | no message has a readable size |
| `cannot decode message <i> of <T>: <error>` | no message decodes |
| `no camera image topics in the bag; not usable: ...` | the listing finds no camera topic |
| `warning: cannot decode message <i> of <T> (...); it counts as a black frame` | one message is corrupt, and the stage goes on |
| `warning: N header stamps are zero, go backwards or repeat; ...` | the topic uses the log clock |

The undistortion messages of a rosbag job are in "Undistortion" above. The intrinsics messages appear at Start (see "Intrinsics from camera_info").

## Tests

The tests run without a GPU and without real captures. They build small videos, bags and Stray exports in a temporary folder.

- `tests/test_webapp_video.py` tests the three subcommands on all three kinds.
  - The preview tests cover the size and stride rules and the write before `meta.json`. They also cover an upright preview of a rotated video, a 60 fps video kept every fourth frame, and the 2 ms rule for bursts.
  - A missing encoder or bad encoder options leave no preview file, and `meta.json` gives the reason.
  - The probe tests verify the count, size, codec, duration and times, `keep` and `width`. Rotations of 90, −90 and 180 degrees give upright frames.
  - The blurred test frame gets a `rel` under 0.6. The candidates follow the central-part, blur, exposure and bin-count rules, and `snap` takes the sharpest frame within 0.25 s.
  - The rosbag job test verifies the topic listing, the previews, `stamps.json`, both clocks, exact pool frames and the error for a missing topic.
  - The Stray job test verifies the unpacking next to the zip and the turn from gravity. It also verifies upright thumbnails, preview and pool frames, a `t0` other than 0, and the error for a file that is not a zip.
  - Other tests cover bad inputs and HLG detection. The undistortion test verifies `undistort.json`, frames equal to the remap, the stale rule and the errors.
- `tests/test_webapp_rosbag.py` writes one test bag in five forms: ROS 1, an MCAP folder and file, and a `.db3` folder and file without message definitions.
  - It tests the camera_info topic names, the listing order, the skipped topics, the topic records and the previews.
  - It tests exact decoding of PNG, `rgb8` with row padding, `bgr8`, Bayer, `mono8` and `mono16`. It also tests JPEG decoding within a small error, the clocks and the width scaling.
  - It tests `keep`, the probe facts, bad topics and bad files. It tests raw layouts, Bayer patterns with odd sizes and an upper-case suffix.
  - It tests broken messages, bad stamps and an uncalibrated camera_info. It tests the typestore with missing Livox definitions, and stamps that match the frames.
  - It tests `camera_model` with P and R, with K, with K and D, and with sizes, `roi`, binning and the distortion models.
- `tests/test_webapp_stray.py` builds exports of a fake scene, in landscape and in portrait.
  - The unpacking tests verify that only the export comes out, once, with mode 0600, also from a zip without a top folder. They verify every refusal of the table above.
  - Further unpacking tests verify the entry count before `zipfile` and the refusal of bzip2 and LZMA members. They also cover unreadable members, a full disk and the real byte count.
  - The turn tests cover four turns, a tilted camera, a phone that turned, a camera that looks straight down and empty poses.
  - The probe tests cover k of 0, 1 and 3 and the `odometry.csv` problems. They also cover the intrinsics sources, the edit-list trap, the pairing errors and the warnings.
