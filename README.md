# MEDIC

**Monitoring and Early Detection Infrastructure Crafter**

A drone flies over a road and photographs it. MEDIC finds the potholes and
cracks in those photos, measures them, grades how bad they are, works out
where they are on the ground and keeps everything in a database that a road
crew can work from.

This is the software for our senior design project at Stevens Institute of
Technology. The drone is still being built, so everything here also runs on a
laptop with a simulated flight.

![Real drone photos after the trained model went through them, with one crack selected](docs/photos.jpg)

Real drone photos from the RDD2022 test set, analyzed by the trained model.
The simulated flight looks like this:

![MEDIC dashboard after a simulated flight along Hudson St](docs/dashboard.jpg)

## Contents

- [How it works](#how-it-works)
- [Features](#features)
- [What is real and what is simulated](#what-is-real-and-what-is-simulated)
- [Quick start](#quick-start)
- [Usage](#usage)
- [The model](#the-model)
- [Project layout](#project-layout)
- [API](#api)
- [Configuration](#configuration)
- [Tests](#tests)
- [Roadmap](#roadmap)
- [Credits](#credits)

## How it works

```text
camera frame + GPS
      |
  quality check      blurry, dark or broken photos are kept on record but not analyzed
      |
  detection          YOLOv8 finds potholes and cracks, each with a confidence
      |
  measurement        pixels become meters using the flying height and camera angle
      |
  severity           low, moderate or high from the real size
      |
  location           the defect's own position, not the drone's
      |
  database           one record per defect, repeat sightings merged
      |
  dashboard, report, remote database
```

The same code runs on the drone's Raspberry Pi and on a laptop. On the drone
it stores records locally and pushes them to a remote server in the
background, so a dropped connection never loses anything.

## Features

**Detection**
- YOLOv8n trained on about 22,000 real road photos: RDD2022 and three smaller sets of potholes seen up close and from a drone
- Confidence cut-offs chosen per model from validation data instead of guessed
- Anything the model is unsure about is kept but flagged for a person to check
- Falls back to a built-in OpenCV detector if a model file is missing or broken

**Measurement and location**
- Size in meters from altitude and camera angle, with the rule used shown next to the grade
- Each photo is matched to the GPS reading closest in time, and stale or missing GPS is flagged, never replaced with zeros
- The same defect seen in overlapping photos becomes one record with a sighting count

**Database**
- Every photo, every detection box and every hazard is stored, with checksums
- An operator confirms, dismisses or regrades each hazard
- Confirmed hazards can be exported as a labeled dataset to train the next model
- Uploads are safe to repeat: a frame sent twice is stored once

**Drone link**
- An on-board loop reads the camera at a fixed rate through a bounded queue and logs every skipped frame
- Frames that can't be delivered wait on disk and go out on the next run
- Records and photos sync to a remote server in the background, and each record keeps four timestamps so the 30 second requirement can be measured
- Both sides can be compared by checksum to prove nothing was changed on the way

**Dashboard**
- Starts on adding your own photos, which are analyzed one at a time while you watch. The demo flight is one click away
- Three steps across the top of a photo inspection, add, analyze and review, show how far along it is
- Photos without GPS open large with each defect outlined, where a flight would show its map. Selecting an outline opens that defect, and a dismissed one comes off the photo
- The sidebar keeps the photos you added apart from the demo flights
- The pipeline as five numbered steps, each with a chart of how its count built up over the flight, photo by photo
- A map of the flight and the hazards, a repair list sorted worst first, and the photos
- A step by step view of how any photo was processed
- Printable report, GeoJSON and KML exports
- A light gray and a dark graphite theme. It follows the system setting, and the button in the top bar switches it

## What is real and what is simulated

| Part | Status |
| --- | --- |
| Processing, measuring, mapping, storage, sync | Real, and covered by tests |
| Detection model | Real. Trained and tested on public road photos, see [docs/datasets.md](docs/datasets.md) |
| Demo flight | Simulated. Real coordinates on Hudson St, generated road images |
| Our own drone footage | Not yet. Data collection is planned for March 2027 |
| Raspberry Pi, AI accelerator, flight controller | Not yet. The MAVLink reader is written but untested on hardware |
| Severity thresholds | Proposed, waiting for team approval |

Two things to keep in mind when reading any number in this repo. The photos
the model is trained and tested on were shot by other people from cars,
motorbikes, phones and drones, so none of them is our camera or our
altitude. And numbers from the simulated flight only show that the software
works. Neither is evidence yet for the 80% accuracy requirement (SYS-NFR-1).

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/marvinmody/M.E.D.I.C.git
cd M.E.D.I.C
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python backend/main.py
```

Open http://127.0.0.1:5000. The first screen is for adding your own road
photos. To watch everything work without any, click **Fly demo mission**.

The demo needs nothing else. Real photos need the trained model, which is not
in the repo. Once it is in `models/` the server picks it up by itself, see
[The model](#the-model). Until then the first screen says no model is loaded.

## Usage

### Your own photos

Drop photos on the first screen, or choose them. Small previews show what
you picked. Then click **Analyze**. A name is optional. If you know where and
how high they were taken, open "Add where and how high" and fill that in
first. Without a height the size can't be measured, so severity comes back as
uncertain.

The inspection opens right away and fills in one photo at a time. Three steps
across the top, Add photos, Analyze and Review, show how far along it is.
Each photo is shown large with what was found outlined: red for a pothole,
blue for a crack, dashed yellow for anything the model was unsure about.
Select an outline to open that defect on the right, where it can be confirmed
or dismissed. A dismissed defect comes off the photo. The left and right
arrow keys change the photo.

Under the photo are the other photos, the repair list, and the counts for
each step. With no sizes to compare, the repair list shows how sure the model
is instead. **Add photos** at the top of an inspection puts more into
it, and photos dropped anywhere on the page are taken in too. Everything is
saved to the database as it is analyzed.

Photos that come with GPS get the same map view as a flight.

From the command line:

```bash
curl -X POST http://127.0.0.1:5000/inspections -H "Content-Type: application/json" \
  -d "{\"location\": \"Hudson St, Hoboken\"}"

curl -X POST http://127.0.0.1:5000/inspections/1/images \
  -F image=@frame.jpg -F latitude=40.7436 -F longitude=-74.0279 \
  -F altitude_m=8 -F heading_deg=13 -F tilt_deg=0
```

### Demo flight

**Fly demo mission** builds a stretch of road, flies 80 m along Hudson Street
at 8 m and sends each photo through the pipeline while the dashboard updates.
Three faults are injected on purpose: a blurred photo, a GPS dropout and a
stale GPS reading. They show up in the photo strip, and any hazard found
during the last two has its position flagged.

Select a hazard, then **See how it was found**, to step through what the
software did with that photo. `docs/demo-script.md` has a talk track for a six
minute demo.

### On the drone

Start the backend on the Pi, then the capture loop:

```bash
python backend/main.py
python scripts/onboard.py --source 0 --telemetry flight.jsonl --location "Hudson St"
```

`--source` is a camera number, a video file, a stream URL or a folder of
images. `--telemetry` is a file that gets one JSON line per GPS reading:

```json
{"timestamp": 1800000000.0, "lat": 40.7449, "lon": -74.0256, "alt_m": 8.0, "heading_deg": 13.0, "tilt_deg": 0.0, "fix": true}
```

or `mavlink:udp:127.0.0.1:14550` to read the flight controller directly
(needs `pip install pymavlink`, and has not been tried on the Pixhawk yet).

The loop takes 10 frames per second by default and lets at most 10 wait. If
the Pi falls behind, new frames are skipped and counted rather than piling
up. Every 5 seconds it writes frames in, processed and skipped, queue depth,
latency, memory and CPU to `logs/MEDIC_SG-14_<date>_Trial01_ProcessingLog.csv`.

To load test it on a bench without a camera:

```bash
python scripts/generate_samples.py --count 100 --out data/generated/eval
python scripts/onboard.py --source data/generated/eval/images --fps 10 --loop --duration 600
```

### Syncing to a remote database

Run a second copy of the backend as the remote side, then point the first one
at it:

```bash
python backend/main.py --port 5001 --db backend/remote.db --uploads backend/remote_uploads

MEDIC_REMOTE_URL=http://127.0.0.1:5001 python backend/main.py
```

With `MEDIC_REMOTE_URL` set, anything pending is pushed every 10 seconds.
Hazard records go first, then photos with their detections. The remote side
checks each photo against its checksum before storing it. To push by hand or
check that both sides match:

```bash
python scripts/sync_records.py --remote http://127.0.0.1:5001
python scripts/sync_records.py --remote http://127.0.0.1:5001 --verify
```

Each record keeps when it was classified, stored, sent and confirmed.
`GET /sync/status` reports the average and longest time from classification
to confirmed remote storage, and how many took over 30 seconds.

### Turning reviews into training data

Every hazard an operator confirms or dismisses is a label. Export them:

```bash
python scripts/export_dataset.py
```

This writes a dataset to `data/collected/<date>/` in the layout the training
script reads. Confirmed hazards become labels, dismissed ones are left out,
and a photo with anything unreviewed is skipped. Whole inspections go to
either the training or the validation side so the same pothole never ends up
in both. Defects the model missed completely are not in the database, so
those still need to be drawn in a labeling tool.

## The model

### Results

The model is `medic-yolov8n-v4`, and it is the one the server uses. It is
YOLOv8n trained for 50 epochs on RDD2022 and on three smaller public sets of
potholes photographed up close, full of water, and from a low-flying drone.
[docs/datasets.md](docs/datasets.md) lists every dataset with its license,
what we changed in it, and the ones we looked at and left out.

On the 4,561 RDD2022 test photos the model never saw (885 potholes, 5,608
cracks, 1,446 photos with no damage), matched one-to-one at IoU 0.5:

| Detector | Precision | Recall | Pothole recall | Crack recall | False alarms on clean photos |
| --- | --- | --- | --- | --- | --- |
| OpenCV baseline (1,500 photo subset) | 0.2% | 3.2% | 2.7% | 3.3% | 99.4% |
| YOLOv8n, reported detections | 80.2% | 43.4% | 31.5% | 45.3% | 3.7% |
| YOLOv8n, including flagged for review | 66.0% | 59.8% | 44.5% | 62.3% | 11.3% |

Its mAP@0.5 is 57.4% and its mAP@0.5:0.95 is 27.1%. For potholes alone they
are 49.2% and 21.7%, for cracks 65.7% and 32.4%. Reported means a confidence
of 0.40 or more, flagged for review means 0.23 to 0.40. Both cut-offs are
picked on the validation photos, see
[Choosing the confidence cut-offs](#choosing-the-confidence-cut-offs).

When the model reports something it is right four times out of five, and it
almost never confuses a pothole with a crack. What it does not do is find
most of them in these photos. It reports about one labeled pothole in three,
and under half when the ones flagged for review are counted. That is well
short of the proposed 90% recall.

How many it finds depends on where the photo is from. Half of the test
potholes, 445 of 885, are in the photos from India, where the labels often
cover a whole stretch of broken or unpaved road. It reports 24% of those,
38% of the 331 in the photos from Japan and 33 of the 37 on the Chinese
motorbike photos. Without India it is 39%. The size of the pothole matters
less: it reports 28% of the potholes that are 16 to 32 pixels long in the
640 pixel picture the model sees, and 38% of those over 160 pixels. Until 3
December we wrote here that most misses are small and far away. Counting
them showed that this is not the reason.

### Potholes photographed up close

The model before this one, `rdd2022-yolov8n-v3`, was trained on RDD2022
alone. A photo taken standing on the road is not what RDD2022 holds, and it
showed. On a photo with three potholes that model reported the dry one and
missed the two that were full of water, at every image size we tried. That
was a gap in the training photos and not in the cut-offs, so we added photos
of that kind and trained again. Pothole recall and precision of the reported
detections, each model at its own cut-offs:

| Test photos | Potholes | Recall before | Recall now | Precision before | Precision now |
| --- | --- | --- | --- | --- | --- |
| RDD2022 test, 4,561 photos | 885 | 27.2% | 31.5% | 81.4% | 78.2% |
| Kent close-ups, 53 photos | 106 | 16.0% | 74.5% | 73.9% | 86.8% |
| Low drone flights, 53 photos | 138 | 19.6% | 63.8% | 58.7% | 65.7% |
| UNETI phone photos, 19 photos | 21 | 4.8% | 61.9% | 1 of 1 | 81.2% |
| Bandung phone photos, 161 photos, not trained on | 263 | 42.6% | 67.3% | 66.7% | 79.4% |
| Albania phone photos, 94 photos, not trained on | 23 | 30.4% | 47.8% | 63.6% | 37.9% |
| India check, 438 photos, not trained on | 625 | 13.1% | 31.7% | 54.3% | 63.7% |

The Kent, drone and UNETI rows are photos held back from the sets the model
was trained on, with photos of the same spot kept on the same side. They
show that it learned that kind of photo. The last three rows are sets
neither model was trained on, and they show how much of that carries over:
recall goes up on all three, and stays under the rows above. On the India
check a "surface depression" has no class of ours, so a hole reported on one
counts as a false alarm and precision reads low there for both models.

On the Albania photos the new model raises more false alarms, 18 against 4.
We looked at all 18. Three are on a labeled pothole with a box of another
size, six on damage the labels call a crack or a broken edge, four on repair
patches, two on the photographer's shadow, two on worn paint and one on a
drain grate.

We also ran both models on 39 photos from Wikimedia Commons, after writing
down for each one what it shows. Of the 14 that clearly show a road pothole,
the new model reports it in 12 and the old one in 5. The other two are
flagged for review by both. Of the 8 that clearly show none, the new model
raises a false alarm in 3 and the old one in 1: a footprint in fresh
concrete (both models), a sunken manhole cover and holes in a rock.
[docs/commons_check.csv](docs/commons_check.csv) has every photo with its
author and license.

On the photo with three potholes the new model reports all three, and a
fourth box on a water-filled hole at the edge of the road.

What it still gets wrong:

- In the RDD2022 photos it reports a third of the potholes.
- Things shaped like a hole can be reported as one: a sunken manhole cover,
  a drain grate, a repair patch, a footprint in concrete, a dark shadow. On
  49 photos of covers, drains and plain road from Wikimedia Commons it
  reports a pothole on 13, and something on 5 of 52 photos of manhole covers
  in India.
- A pothole that fills most of the photo can get two overlapping boxes and
  is then counted twice.
- Crack recall on RDD2022 is a point lower than before, 45.3% against 46.6%.
- Cracks photographed up close are mostly missed. On the Albania photos it
  reports 12% of them.

The validation score rose by a quarter of a point over the last five epochs,
so training this model longer on the same photos will not close these gaps.
The weights are not in the repo, so train them as below.

### A try at fewer false alarms

`medic-yolov8n-v5` is v4 trained for 12 more epochs at a low learning rate,
with 212 photos of manhole covers, drains and plain or patched road added as
photos with no pothole. On other photos of that kind, held back from
training, it raises a false alarm on 5 of 49 instead of 13 (Commons) and on
3 of 52 instead of 5 (India). But it also finds fewer real potholes. Each
model is at its own cut-offs, 0.40 for v4 and 0.42 for v5:

| Test photos | Potholes | Recall v4 | Recall v5 | Precision v4 | Precision v5 |
| --- | --- | --- | --- | --- | --- |
| RDD2022 test | 885 | 31.5% | 33.7% | 78.2% | 77.0% |
| Kent close-ups | 106 | 74.5% | 70.8% | 86.8% | 88.2% |
| Low drone flights | 138 | 63.8% | 58.7% | 65.7% | 68.1% |
| UNETI phone photos | 21 | 61.9% | 61.9% | 81.2% | 86.7% |
| Bandung phone photos | 263 | 67.3% | 65.4% | 79.4% | 79.6% |
| Albania phone photos | 23 | 47.8% | 43.5% | 37.9% | 35.7% |
| India check | 625 | 31.7% | 28.6% | 63.7% | 65.3% |

Recall is lower on five of the seven sets and precision a little higher on
five. The mAP@0.5 does not depend on the cut-offs. It is the same on RDD2022
(57.3% against 57.4%) and 1.7 to 5.7 points lower on each of the other six.
The rule we set before measuring was that a new model has to be better
overall to replace the old one, so v4 stays. The false alarms on covers and
drains are still open.

Until 3 December the first table showed two earlier models with a pothole
recall of 56% and 62%. Those numbers were wrong. The dataset export they
were trained and tested on calls its fourth class "pothole", but the boxes
in it are worn lane lines, manhole covers and repair patches, and the real
potholes are left out. We found this when a clear pothole photo came back
with nothing. `prepare_rdd2022.py` now takes the labels from the official
RDD2022 files, and every number above comes from models trained and tested
on those. Crack recall was not affected by the wrong labels: it was 45.9%
then and 46.6% for the first model trained on the official ones.

### Training

```bash
pip install -r requirements-yolo.txt
python scripts/prepare_rdd2022.py
python scripts/prepare_extra_datasets.py
python scripts/train_yolo.py --data data/extra/data.yaml --base yolov8n.pt \
    --epochs 50 --batch 32 --workers 2 --val-workers 0 --name medic-yolov8n-v4
```

`prepare_rdd2022.py` downloads the RDD2022 photos (about 2.3 GB without
Norway) and writes 21,161 training, 4,502 validation and 4,561 test photos.
The labels come from the official RDD2022 archive. That is 13 GB, but only
the small annotation files are read out of it.

`prepare_extra_datasets.py` downloads the seven smaller sets (about 4.2 GB,
3 GB of it for the manhole photos from India) and writes 1,181 training, 145
validation and 481 test photos to `data/extra/`, with a `data.yaml` that
trains on both folders. Two of the seven sets are never trained on and only
add test photos. The extra training photos are about 5% of all training
photos, so `data.yaml` lists their folder three times and the model sees
each of them three times per epoch. The top of the script says what we left
out of each set and why.

v4 was trained before `india_manholes` and `commons` were added, on 969
extra training photos. The scripts as they were then are in commit
`af6c11f`. The photos of the other five sets and their splits have not
changed since. v5 was trained on all of it, starting from v4:

```bash
python scripts/train_yolo.py --data data/extra/data.yaml --base models/medic-yolov8n-v4.pt \
    --epochs 12 --batch 32 --workers 2 --val-workers 0 --lr0 0.002 --optimizer SGD \
    --warmup-epochs 0 --close-mosaic 4 --name medic-yolov8n-v5
```

Fifty epochs take about three and three quarter hours on an RTX 4060 laptop
GPU. `--workers 2 --val-workers 0` keeps the memory use down on a 16 GB
laptop. Without `--val-workers 0` the run can stop with an out of memory
error at its first validation pass. Keep the laptop plugged in and stop it
from going to sleep. Training runs at half speed on battery and stands still
while the laptop sleeps. If a run is interrupted,
`--resume data/generated/runs/<name>/weights/last.pt` continues it.

Each run saves the weights and a JSON record of the dataset checksum, seed,
settings and library versions next to them.

### Choosing the confidence cut-offs

```bash
python scripts/calibrate_thresholds.py --model models/medic-yolov8n-v4.pt \
    --data data/rdd2022 data/extra --write
```

This runs the model over the validation photos of both folders and picks the
lowest cut-off where reported detections are still right at least 80% of the
time and at most 5% of defect-free photos get a false alarm. The values are
saved next to the weights and used from then on.

### Evaluating

```bash
python scripts/evaluate.py --data data/rdd2022 --annotations test_annotations.json \
    --detector models/medic-yolov8n-v4.pt
python scripts/evaluate.py --data data/extra --annotations test_annotations.json \
    --detector models/medic-yolov8n-v4.pt --condition kent

python scripts/prepare_india_check.py
python scripts/evaluate.py --data data/india_check --annotations test_annotations.json \
    --detector models/medic-yolov8n-v4.pt
```

Prints classification accuracy, precision, recall, F1, mAP@0.5,
mAP@0.5:0.95, the false alarm rate on defect-free photos, a confusion matrix
and recall per class for each country, and saves it all as
`MEDIC_MM-02_<date>_Trial01_<detector>_Evaluation.json` with the model
checksum, thresholds and git commit.

`--condition` picks one of the extra sets: `kent`, `uav_potholes`, `uneti`,
`bandung`, `albania`, `india_manholes` or `commons`. Measure them one at a
time and read only the pothole row, except for `albania`, the one set with
crack labels. The last two have no potholes in them, so read only the false
alarm rate there. `--include-review`
also counts what was flagged for review, and `--trial` sets the number in
the file name. The India check is a 3 GB download of photos we do not train
on, see [docs/datasets.md](docs/datasets.md).

### Running with the model

```bash
python backend/main.py
python scripts/load_real_samples.py
```

The server looks in `models/` for models saved by `train_yolo.py` and uses
the one with the best validation score. A `.pt` file without the JSON record
that training writes next to it is never picked. Set `MEDIC_DETECTOR` to a
path to choose one yourself, or to `baseline` for the OpenCV detector. The
top bar and the first screen say which one is in use.

The second command loads 12 held-out drone photos into an inspection. The
demo flight keeps the OpenCV detector, because the model has never seen
generated images and finds nothing in them.

Only load `.pt` files you trained yourself or got from a source you trust.
They are Python pickles and can run code when loaded.

## Project layout

```text
backend/
  main.py           app setup and entry point
  api.py            inspections, hazards, photos, reports, stats
  ingest.py         stores an uploaded photo, its detections and hazards
  sync.py           records and photos to a remote server, with verification
  dataset.py        reviewed photos to a labeled dataset
  missions.py       demo flight started from the dashboard
  walkthrough.py    step by step view of one photo
  database.py       SQLite schema and upgrades
  templates/        dashboard, walkthrough and report pages
  static/           CSS and JavaScript
medic/
  pipeline.py       runs one photo through every step
  onboard.py        capture loop for the drone
  detectors/        YOLO wrapper, OpenCV baseline, model loading
  quality.py        input checks and image quality
  camera.py         pixel to ground projection
  severity.py       measurement and severity rules
  geo.py            GPS matching, defect location, duplicate matching
  metrics.py        evaluation metrics, mAP, threshold selection
  reports.py        report summary, GeoJSON, KML
  simulation.py     simulated flight
  synthetic.py      generated road images
  config.py         every threshold, with where it came from
scripts/            command line tools used above
tests/              pytest suite
docs/               demo script, screenshots and the list of datasets
models/             weights go here (not committed)
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Status and the detectors in use |
| GET | `/stats` | What the database holds and how much is reviewed |
| GET, POST | `/inspections` | List or create inspections |
| GET, PATCH | `/inspections/{id}` | One inspection, or update its status and notes |
| GET | `/inspections/{id}/hazards` | Hazards for one inspection |
| GET, POST | `/inspections/{id}/images` | List photos with the boxes found in each, or upload one with telemetry |
| GET | `/inspections/{id}/report` | Printable report (`?format=json` for data) |
| GET | `/inspections/{id}/export.geojson`, `export.kml` | Map exports |
| GET, POST | `/hazards` | List hazards or add one by hand |
| GET, PATCH | `/hazards/{id}` | One hazard with its sightings, or review it |
| GET | `/hazards/{id}/crop.jpg` | Close-up of a hazard |
| GET | `/images/{id}`, `/images/{id}/file` | Photo details with detections, and the image |
| GET | `/frames/{id}` | Step by step page for one photo |
| POST, GET | `/missions/demo`, `/missions/{id}` | Start a demo flight and follow it |
| POST | `/sync/push`, `/sync/verify` | Send pending data, or compare with the remote side |
| GET | `/sync/status` | Pending counts and upload times |
| POST | `/sync/records`, `/sync/images`, `/sync/digests` | Receiving side of a sync |

An upload can carry a `frame_uuid`. Sending the same one again returns the
stored result instead of processing the photo twice. Severity is `low`,
`moderate`, `high` or `uncertain`.

## Configuration

| Variable | Default | What it does |
| --- | --- | --- |
| `MEDIC_DETECTOR` | `auto` | `auto` (best trained model in `models/`, else the OpenCV baseline), `baseline`, or a path to YOLO weights |
| `MEDIC_DEMO_DETECTOR` | `baseline` | Detector for the demo flight, `same` to share `MEDIC_DETECTOR` |
| `MEDIC_DEVICE` | automatic | `cpu` or `cuda:0` for the model |
| `MEDIC_CONF_ACCEPT`, `MEDIC_CONF_REVIEW` | from the model, else 0.50 and 0.30 | Confidence cut-offs |
| `MEDIC_DB` | `backend/medic.db` | SQLite file |
| `MEDIC_UPLOAD_DIR` | `backend/uploads` | Where photos are stored |
| `MEDIC_API_KEY` | not set | If set, write requests need an `X-API-Key` header |
| `MEDIC_REMOTE_URL` | not set | Remote server to sync to |
| `MEDIC_REMOTE_API_KEY` | not set | API key for that server |
| `MEDIC_SYNC_INTERVAL` | `10` | Seconds between background pushes, `0` to turn them off |
| `MEDIC_DEBUG` | off | `1` for Flask debug mode, never on a shared network |

Image quality limits, severity rules and GPS timing are in `medic/config.py`.

## Tests

```bash
pytest
```

About 210 tests, around 20 seconds. Test names start with the ID from our
Milestone 2.4 test plan that they cover, for example
`test_ja09_four_timestamps_and_latency`.

| Test plan IDs | Covered in |
| --- | --- |
| SG-01, SG-02, SG-03 | `test_quality.py`, `test_preprocess.py` |
| SG-04, SG-06, SG-16, MM-05 | `test_models.py` |
| SG-05, SG-06 | `test_detector.py` |
| SG-07, SG-08 | `test_severity.py` |
| SG-09, SG-10, SG-11 | `test_geo.py` |
| SG-12, SG-13 | `test_pipeline.py`, `test_images_api.py` |
| SG-14, SG-15 | `test_onboard.py` |
| MM-01 (data collection) | `test_dataset.py`, `test_extra_datasets.py`, `test_india_check.py` |
| MM-02, MM-03 (metric definitions) | `test_metrics.py` |
| MM-06 to MM-09, MM-13, MM-14 | `test_api.py` |
| MM-10, JA-09, JA-10, JA-12 | `test_sync.py` |
| MM-12, JY-11 | `test_reports.py` |
| SYS-03, SYS-04 (simulated) | `test_simulation.py` |

Passing here does not mark a test as passed in the test register. Most of
them have to be repeated with real data and hardware.

## Roadmap

- Fly and label our own footage, then fine-tune the model on it
- Convert the model for the AI HAT+ and measure speed and accuracy on the Pi
- Try the MAVLink reader against the Pixhawk and calibrate the camera
- Pick the hosted database for the remote side
- Add logins before anyone outside the team uses the dashboard
- Get the severity thresholds approved

## Credits

Built by the MEDIC senior design team at Stevens Institute of Technology.

The model is trained on photos other people published. Most are from
RDD2022: Arya, Maeda, Ghosh, Toshniwal and Sekimoto, "RDD2022: A
multi-national image dataset for automatic Road Damage Detection", 2022,
licensed CC BY-SA 4.0. The rest are from three smaller sets:

- An Annotated Water-Filled, and Dry Potholes Dataset, by Dib, Sirlantzis
  and Howells (University of Kent), CC BY 4.0
- Pothole UAV Image Dataset, by Pardede, Nugraha, Milenio and Premitasari
  (Institut Teknologi Nasional Bandung), MIT
- UNETI Road Damage Segmentation Dataset, by Le, Bui, Tran, Do, Nguyen, Tran
  and Dao (University of Economics - Technology for Industries, Vietnam),
  CC BY 4.0

It is tested on photos from those four and from the Bandung Pothole Image
Dataset (Jamaludin, CC BY 4.0), the Albanian road damage test set (Pysqyli,
CC BY 4.0), RoadAb-India 2026 (Puneet, Saini, Pise, Easwaramoorthy and
Upadhye, CC BY 4.0) and Wikimedia Commons. The full credits with links are
in [docs/datasets.md](docs/datasets.md), and
[docs/commons_check.csv](docs/commons_check.csv) names the author and
license of every Commons photo.

Detection uses
[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). Maps are
[Leaflet](https://leafletjs.com) with tiles from
[OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.
