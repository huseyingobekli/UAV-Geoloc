# uav-geoloc

Visual localization for UAVs without GPS. Every frame from the drone camera is matched against a
georeferenced satellite map, and the drone's latitude/longitude is recovered from the image alone.

The system was tested on two maps in Türkiye: the Sakarya University Esentepe Campus (2 x 2 km) and
the city of Sakarya (10 x 10 km). Most test flights were rendered with Google Earth Studio. Public
drone videos without telemetry were also tried.

- **18 synthetic flights:** median error 1.4-10.0 m, below 5 m in 14 of them.
- **Real video without telemetry:** a 430 m route over central Adapazarı was followed once the first
  position was found. There is no ground truth, so its accuracy is unknown.
- **Weak points:** low altitude over forest or fields, and strongly oblique cameras.

**Paper (PDF):** [Visual Localization of UAVs Without GPS Using a Georeferenced Satellite Map](docs/paper/uav-geoloc-paper.pdf)

**Contents:** [How it works](#how-it-works) · [Step by step](#step-by-step) · [Results](#results) ·
[Installation](#installation) · [Usage](#usage) · [Test areas](#test-areas) ·
[Limitations](#limitations) · [Paper](#paper)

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

![Chunk search](docs/images/12_chunk_search.png)

*Orange: candidates. Green: accepted chunk. Red cross: true position. Small picture: camera frame
turned to north. Real frames: C frame 0, C frame 100 and R001 frame 0.*

- **(a) Global search, campus.** The position is unknown, so DINOv2 ranks all 256 chunks and the
  **top 10** are matched with LightGlue. The one with the most inliers wins. In this frame the correct
  chunk is only 10th in the ranking, but it has 104 inliers and the other nine have at most 7.
- **(b) Tracking.** Once the position is known, only the chunk nearest to the predicted position (0)
  and its **8 neighbours** (1-8) are candidates. The lower number is the inlier count. If chunk 0
  reaches 80 inliers, as it does here, the neighbours are skipped.
- **(c) Global search, city.** The map has 7396 chunks, so the **top 20** are matched. The correct chunk
  was in the top 20 for 80 % of the R001 frames but only 10 % of the M001 frames, so tracking and a
  rough start position (`--init-latlon`) matter more here.

A frame that fails in tracking is searched globally, and 3 failures in a row reset the tracking state.

Without a compass (`--heading search`), global search tries 12 angles in 30° steps. While tracking,
the heading comes from the previous homography.

### 6. Fine matching and verification

SuperPoint keypoints are matched between the frame and each candidate chunk with LightGlue.
MAGSAC++ removes wrong matches, and a match is accepted with at least 30 inliers. The homography
maps the frame centre to a map pixel, which is converted to UTM and then to latitude/longitude.

### 7. Visual odometry and EKF

Between map matches, frame-to-frame motion is tracked with KLT optical flow. The EKF fuses both
sources. Besides position, the filter also estimates heading, odometry scale and heading bias.
This allows map matching on only every 5th frame, keeping accuracy while running about 3.4 times
faster.

## Results

The table shows a selection; the paper lists all 18 flights. Measurements were taken on an RTX 3060 Laptop GPU.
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

### Telemetry-free mode

The system also runs on video alone, without reading altitude, heading or
tilt. Scale is searched on the first match and heading is searched as well. video1 was tracked in
this mode with a median error of 2.2 m:

<img src="docs/images/09_traj_video1_notel.jpg" width="600" alt="video1 without telemetry">

### Comparison with other methods

`05_baselines.py` runs six other methods on the same frames and map. The table gives the share of all
evaluated frames with an error below 10 m:

| Method | B (campus) | C (campus) | R001 (city) |
|---|---|---|---|
| **Full system** | **100 %** | **100 %** | **100 %** |
| Map matching only (no filter) | 94.3 % | 89.6 % | 82.8 % |
| NCC template matching | 85.8 % | 63.2 % | 53.5 % |
| ORB + RANSAC | 6.6 % | 16.0 % | 45.5 % |
| Odometry only | 5.7 % | 6.6 % | 34.3 % |
| Odometry + compass | 5.7 % | 6.6 % | 34.3 % |
| SIFT + RANSAC | 0.0 % | 0.0 % | 3.0 % |
| DINOv2 retrieval only | 1.9 % | 0.9 % | 2.0 % |

![Cumulative error distributions](docs/images/11_baselines.png)

### Real drone video

This public video follows Çark Street in central Adapazarı. It has no telemetry, so scale, heading
and position were all found from the images, on the 7396-chunk city map.

<img src="docs/images/10_real_video_route.png" width="560" alt="Route estimated from the real drone video">

- The camera looks obliquely ahead until about 70 s and then tilts to a near-nadir view. The first
  match came at 73.3 s.
- From there to the scene change at 118.7 s, 125 of 133 matching attempts were accepted (94 %).
- Seven runs started at other times agree with this route to within 0.44 m in the median (maximum
  21.5 m). This shows repeatability, not accuracy.
- The time of the first match varies between runs. One run had found no position when it ended at 85 s.
- Two strongly oblique videos gave 8 matches in 50 attempts and 0 in 16.

### Matcher comparison

In `exp_matcher_comparison.py` (30 frames), SuperPoint + LightGlue reaches
30/30 success and a 1.7 m median error at 0°, at 56 ms per frame. Success drops quickly for heading
errors above 45°, which is why frames are rotated to north before matching. Classic SIFT (ratio test)
found no valid matches across the gap between Earth Studio and Esri imagery. The
script writes the full table to `outputs/exp_matcher_comparison/summary.md`.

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
| `python scripts\gen_earth_studio_projects.py --random 20 --seed 1` | Generates random flights instead (the same seed gives the same flights) |
| `python scripts\03_match_frames.py` | Matches frames around the true position, without search (diagnostics) |
| `python scripts\04_localize.py --seq C` | GPS-free localization |
| `python scripts\exp_matcher_comparison.py` | Matcher and rotation comparison |
| `python scripts\05_baselines.py --seq B,C` | Comparison with literature baselines (VO, retrieval, SIFT/ORB + RANSAC, NCC) |
| `python docs\make_pipeline_diagram.py` | Regenerates the pipeline diagram |
| `python -m pytest` | Unit tests |

Common options for `04_localize.py`:

| Option | Effect |
|---|---|
| `--live` | Live view window (SPACE pause, F fullscreen, Q quit) |
| `--record out.mp4` | Records the live view to a video |
| `--realtime` | Real-time live view: the video plays at its own speed and never waits; each localization step takes the *current* frame and frames in between are skipped (like an onboard system). The HUD shows video time, the last processed frame, the lag and the actual processing rate |
| `--init-latlon LAT,LON` / `--init-radius M` | Approximate start position (take-off point / last GPS fix): the global search is restricted to that area, later to the EKF position |
| `--match-every 5` | Map match every 5th frame, odometry in between |
| `--heading search` | No compass, the heading is searched |
| `--no-telemetry` | Altitude, heading and tilt are not read |
| `--seq videos/video1 --sample-fps 10` | Video input |
| `--no-fusion`, `--no-rectify`, `--no-tracking` | Turns off that stage |

Each run writes `results.csv`, `trajectory.png` and a `track.kml` for Google Earth to
`outputs/<sequence>_localize/`. Settings live in `configs/default.yaml` and the area configs (see Test areas).

## Test areas

Every area has its own config. Area configs inherit `configs/default.yaml` with `extends:` and only
override what differs: map, extent, cache and output folders, ground elevation, flight plan.

| Config | Area | Map | Chunks |
|---|---|---|---|
| `configs/default.yaml` | SAÜ Esentepe Campus | 1.96 x 1.96 km, 4352 px | 256 |
| `configs/sakarya.yaml` | Sakarya: Adapazarı centre, Serdivan and the campus | 10.02 x 10.02 km, 22272 px | 7396 |

Pick an area with `--config` on any script, or for the whole shell session:

```powershell
$env:UAVGEO_CONFIG = "configs/sakarya.yaml"
```

The Sakarya cache and outputs go to `data/cache/sakarya/` and `outputs/sakarya/`, so campus results
are left untouched. The campus lies inside the Sakarya map, so the campus flights (B, C, D, E01-E10,
video1-3) also work as tests on the city-scale map.

**Ground elevation per sequence.** Earth Studio altitude is above sea level. Over a 10 km area the
ground is not flat (Adapazarı plain ~35 m, Esentepe hills ~215 m), so a sequence can set its own
`ground_elevation_m` in its `meta.yaml`. Otherwise the area value is used.

### Setting up Sakarya

1. **Map (QGIS).** Add the Esri World Imagery XYZ layer and set the project CRS to EPSG:32636. Run
   *Processing → Raster tools → Convert map to raster* with
   extent `272900, 282922.4, 4511000, 4521022.4 [EPSG:32636]`, map units per pixel `0.45`, Esri layer
   only. Save it as `data/reference/sakarya_adapazari.tif`. The result should be 22272 x 22272 px.
2. `python scripts\01_prepare_reference.py --config configs\sakarya.yaml --repack` checks CRS, pixel
   size and extent, then rewrites the map as a tiled GeoTIFF. QGIS rounds the output up to its tile
   size (22528 px); the extra strip on the right and bottom is cropped without resampling. If the
   export came out in the wrong CRS (e.g. EPSG:3857), `--reproject` converts it instead.
   In QGIS, set the project CRS to EPSG:32636 before exporting, and do not keep the output file open
   as a layer while overwriting it.
3. `python scripts\02_build_chunks.py --config configs\sakarya.yaml` builds 86 x 86 = 7396 chunks.
4. `python scripts\gen_earth_studio_projects.py --config configs\sakarya.yaml` writes flights
   S01-S12 to `data/es_projects/sakarya/`. S01-S10 mirror the campus scenarios E01-E10, S11 crosses
   farmland and S12 is a 5.7 km route from Serdivan through the city centre. Check `plan.png` on the
   real map before rendering.
5. Render in Earth Studio into `data/sequences/S01/` etc., then
   `python scripts\04_localize.py --config configs\sakarya.yaml --seq S01`.

The first run computes SuperPoint and DINOv2 features for all 7396 chunks (a few minutes on the GPU;
the SuperPoint cache is ~3.7 GB). The 35 m ground elevation is an estimate. Check it on the first
rendered flight the same way the campus value was found (`03_match_frames.py`, homography scale).
`retrieval.top_k` is 20 instead of 10 because global search now picks from 29 times more chunks.

## Project layout

```
uav-geoloc/
├─ configs/                default.yaml (campus, shared settings), sakarya.yaml
├─ data/                    reference map, flights, cache (not in git, see data/README.md)
├─ docs/                    paper (PDF), README images, demo video, diagram generator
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

- All accuracy figures come from synthetic data. Earth Studio imagery comes from Google/Airbus, the reference map from
  Esri. There are differences in date and season, but no real camera noise, blur or lighting changes.
- Map matching weakens when the camera gets close to the horizon (above roughly 60° tilt).
- Matching success drops at low altitude over low-texture areas (forest, fields): below 210 m only 19 %
  of such frames were matched.
- The filter is overconfident: its 95 % confidence circle contained only 64 % of the errors.

## Paper

The method, all experiments and the limitations are described in the paper:
[docs/paper/uav-geoloc-paper.pdf](docs/paper/uav-geoloc-paper.pdf)

Hüseyin Göbekli, *Visual Localization of UAVs Without GPS Using a Georeferenced Satellite Map*,
Sakarya University. Advisor: Assoc. Prof. Dr. İbrahim Delibaşoğlu.
