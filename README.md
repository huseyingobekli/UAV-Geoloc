# uav-geoloc

Visual localization for UAVs without GPS. Every frame from the drone camera is matched against a
georeferenced satellite map, and the drone's latitude/longitude is recovered from the image alone.

The test area is the Sakarya University Esentepe Campus (Türkiye). Test flights were generated with
Google Earth Studio.

![Live localization](docs/media/live_demo.gif)

*Live view of flight C: camera frame and map match on the left, estimated track on the campus map on
the right, position error at the bottom. Mean error 1.8 m.
Full-resolution video: [docs/media/live_demo.mp4](docs/media/live_demo.mp4)*

## How it works

![Pipeline](docs/images/pipeline.svg)

The core idea is two complementary paths:

- **Map matching** gives an absolute position with no drift, but it is expensive and can fail.
  The search narrows from 256 chunks to 9 (tracking) or 10 (DINOv2) candidates, then to one chunk
  with SuperPoint + LightGlue. MAGSAC++ only accepts it with 30 or more inliers.
- **Visual odometry** runs on every frame and is fast, but it drifts.
- **The EKF** predicts with odometry and corrects with each map fix. When a match is rejected, the
  position keeps going on odometry, and after 3 misses in a row the search goes back to global.

The same steps on real data, numbered as in the flowchart:

![Pipeline steps](docs/images/pipeline_steps.svg)

## Step by step

### 1. Reference map

The satellite image of the campus was exported from the Esri World Imagery layer in QGIS at zoom 18:
0.45 m/pixel, in UTM 36N (EPSG:32636) coordinates. It is 4352 x 4352 pixels, i.e. 1.96 x 1.96 km.

![Reference map](docs/images/01_reference_map.jpg)

`01_prepare_reference.py --repack` rewrites the map as a tiled (512x512), compressed GeoTIFF with
overviews, without touching the pixels. This makes chunk reads faster.

### 2. Chunk grid

The map is cut into 512-pixel (230 m) tiles with 50 % overlap, giving 16 x 16 = 256 chunks. The
coordinates, 8 neighbours and a texture score of each chunk are stored in a SQLite database. Chunks
with a low texture score (forest, fields) are harder to match.

![Chunk grid](docs/images/02_chunks.jpg)

The DINOv2 descriptor and SuperPoint keypoints of every chunk are computed once and stored in
`data/cache`. Nothing is recomputed on the map side during localization.

### 3. Data collection

Instead of real drone footage, synthetic flights were rendered with Google Earth Studio. For every
frame, Earth Studio writes the camera position, heading, tilt and field of view to a "3D tracking"
JSON file.

- **Position (latitude/longitude):** used only for evaluation, as the answer key.
- **Altitude, compass heading, gimbal tilt, field of view:** stand in for the sensors of a real drone.

Rather than drawing flights by hand, `gen_earth_studio_projects.py` designs the routes and writes
`.esp` project files that open directly in Earth Studio. Routes stay inside the map. Altitude,
heading and camera tilt vary from flight to flight.

![Planned flights](docs/images/03_flight_plan.jpg)

| Flight | Scenario |
|---|---|
| E01-E04 | Nadir camera, different altitudes (150-400 m) and routes |
| E05-E06 | Camera that rotates during the flight, or at a fixed angle |
| E07 | Camera facing the direction of travel, zigzag route |
| E08-E10 | Oblique camera (20°-40°), changing altitude |

Earth Studio output is read in two formats:

- **Frame sequence:** `data/sequences/<name>/footage/*.jpeg` + `<name>.json`
- **Video:** `data/sequences/videos/<name>/*.mp4` + telemetry `.json`

A drone frame and its match on the map (the green outline is the frame's footprint on the map):

| Nadir camera (C, frame 100) | Example match (es_01, frame 100) |
|---|---|
| ![Drone frame](docs/images/04_drone_frame.jpg) | ![Match](docs/images/06_match.jpg) |

### 4. Preprocessing and perspective correction

The frame is rotated to north using the compass heading and scaled to the map resolution, using a
scale computed from altitude and field of view. If the camera is oblique, the frame is warped into a
top-down ground view using gimbal tilt, heading and altitude. The position is computed as the ground
point directly under the camera, not as the image centre.

Left: rectified camera frame. Right: the same area on the map.

<img src="docs/images/05_rectify.jpg" width="480" alt="Perspective correction">

### 5. Coarse search and tracking

On the first frame, DINOv2 picks the 10 most similar chunks out of 256. These candidates are
re-ranked with LightGlue. Once the position is known, only the last chunk and its 8 neighbours are
searched. After 3 weak frames in a row the system falls back to global search.

Without a compass (`--heading search`), global search tries 12 angles in 30° steps. While tracking,
the heading comes from the previous homography.

### 6. Fine matching and verification

SuperPoint keypoints are matched between the frame and each candidate chunk with LightGlue.
MAGSAC++ removes wrong matches, and a match is accepted with at least 30 inliers. The homography
maps the frame centre to a map pixel, which is converted to UTM and then to latitude/longitude.

### 7. Visual odometry and EKF

Between map matches, frame-to-frame motion is tracked with KLT optical flow. The EKF fuses both
sources. Besides position, the filter also estimates heading, odometry scale and heading bias.
This allows map matching on only every 5th frame, keeping accuracy while running about 3.5 times
faster.

## Results

Each flight has 211 frames at 1920x1080. Measurements were taken on an RTX 3060 Laptop GPU.
The error is the distance between the EKF output and the true position.

| Sequence | Camera | Successful matches | Median error | 95th pct. error |
|---|---|---|---|---|
| B | nadir, 285 m | 99 % | 1.4 m | 3.9 m |
| C | nadir, 285 m | 100 % | 1.6 m | 3.7 m |
| es_01 | nadir, 285 m | 100 % | 3.1 m | 9.5 m |
| video1 | nadir, 160-250 m | 80 % | 2.2 m | 6.0 m |
| video3 | oblique 20°, 250 m | 99 % | 2.9 m | 6.8 m |
| video2 | oblique 30°, 300 m | 100 % | 7.7 m | 14.7 m |
| D | tilt 0°-82°, 50-250 m | 61 % | 8.3 m | 46.3 m |

| C: nadir camera | D: changing tilt and altitude |
|---|---|
| ![Track C](docs/images/07_traj_C.jpg) | ![Track D](docs/images/08_traj_D.jpg) |

White line: true route. Blue line: EKF estimate. Green dots: accepted map matches. Red crosses:
rejected matches. In flight D, matching weakens as the camera approaches the horizon (80° tilt), and
odometry carries the position through those parts.

**Telemetry-free mode.** The system also runs on video alone, without reading altitude, heading or
tilt. Scale is searched on the first match and heading is searched as well. video1 was tracked in
this mode with a median error of 2.2 m:

<img src="docs/images/09_traj_video1_notel.jpg" width="600" alt="video1 without telemetry">

**Matcher comparison** (`exp_matcher_comparison.py`, 30 frames): SuperPoint + LightGlue reaches
30/30 success and a 1.7 m median error at 0°, at 56 ms per frame. Success drops quickly for heading
errors above 45°, which is why frames are rotated to north before matching. Classic SIFT (ratio test)
found no valid matches across the gap between Earth Studio and Esri imagery. Full table:
`outputs/exp_matcher_comparison/summary.md`.

## Installation

Tested on Windows with Python 3.12 and a CUDA-capable NVIDIA GPU.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
# Install PyTorch with CUDA using the command from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
pip install -e .
python scripts\00_check_env.py
```

A plain `pip install torch` usually installs the CPU build on Windows. Git is required because
LightGlue is installed from GitHub.

## Usage

| Command | What it does |
|---|---|
| `python scripts\00_check_env.py` | Checks the environment and the GPU |
| `python scripts\01_prepare_reference.py --repack` | Rewrites the reference map as a tiled GeoTIFF |
| `python scripts\02_build_chunks.py` | Builds the chunk database, GeoJSON and preview image |
| `python scripts\gen_earth_studio_projects.py` | Generates Earth Studio flight projects (`.esp`) |
| `python scripts\03_match_frames.py` | Matches frames around the true position, without search (diagnostics) |
| `python scripts\04_localize.py --seq C` | GPS-free localization |
| `python scripts\exp_matcher_comparison.py` | Matcher and rotation comparison |
| `python docs\make_pipeline_diagram.py` | Regenerates the pipeline diagram |
| `python -m pytest` | Unit tests |

Common options for `04_localize.py`:

| Option | Effect |
|---|---|
| `--live` | Live view window (SPACE pause, F fullscreen, Q quit) |
| `--record out.mp4` | Records the live view to a video |
| `--match-every 5` | Map match every 5th frame, odometry in between |
| `--heading search` | No compass, the heading is searched |
| `--no-telemetry` | Altitude, heading and tilt are not read |
| `--seq videos/video1 --sample-fps 10` | Video input |
| `--no-fusion`, `--no-rectify`, `--no-tracking` | Turns off that stage |

Each run writes `results.csv`, `trajectory.png` and a `track.kml` for Google Earth to
`outputs/<sequence>_localize/`. All settings live in `configs/default.yaml`.

## Project layout

```
uav-geoloc/
├─ configs/default.yaml     all settings
├─ data/                    reference map, flights, cache (not in git, see data/README.md)
├─ docs/                    README images, demo video, diagram generator
├─ outputs/                 run outputs (not in git)
├─ scripts/                 runnable steps
├─ src/uavgeo/
│  ├─ mapdb/                map, chunks, feature cache
│  ├─ sources/              Earth Studio frames and video input
│  ├─ preprocess/           rotation, scaling, masking, perspective correction
│  ├─ retrieval/            DINOv2 coarse search
│  ├─ matching/             SuperPoint + LightGlue
│  ├─ verification/         MAGSAC++ homography check
│  ├─ geo/                  pixel, UTM and lat/lon conversions
│  ├─ vo/                   KLT visual odometry
│  ├─ fusion/               EKF
│  └─ viz/                  live view
└─ tests/
```

## Limitations

- The test data is synthetic. Earth Studio imagery comes from Google/Airbus, the reference map from
  Esri. There are differences in date and season, but no real camera noise, blur or lighting changes.
- Map matching weakens when the camera gets close to the horizon (above roughly 60° tilt).
- Matching success drops in low-texture areas (forest, fields).
