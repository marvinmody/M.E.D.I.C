# M.E.D.I.C

**Monitoring and Early Detection Infrastructure Crafter**

MEDIC is our senior design project at Stevens. A drone flies over a road, a
camera on a Raspberry Pi takes pictures, and software finds potholes and
cracks, estimates how bad they are, works out where they are on the ground
and sends the results to a dashboard that a city maintenance crew could use.

This repository is the software side. The drone and payload are still being
built, so everything here can be run on a laptop. The demo flight is
simulated over generated road images, and real road photos go through a
YOLO model we trained on about 30,000 labeled street photos from RDD2022, a
public road damage dataset. The code is organized around the test cases in our Milestone
2.4 test plan, and the automated tests are named after those test IDs.

![MEDIC dashboard after a simulated flight along Hudson St](docs/dashboard.jpg)

## What it does

Each camera frame goes through the same steps:

1. The image is checked. Empty, corrupt or unsupported files are rejected,
   and frames that are blurry, too dark or overexposed are kept on record but
   not analyzed (SG-01, SG-02).
2. A detector looks for potholes and cracks. Real photos go to a YOLOv8n
   model trained on RDD2022. The simulated flight uses a hand-tuned OpenCV
   detector, because it was built for the generated images and the model
   has never seen anything like them. If a model file is broken the system
   falls back to the OpenCV one instead of stopping (SG-04 to SG-06, MM-05).
3. The defect is measured in meters using the drone's altitude and the
   camera's field of view, then graded low, moderate or high. Detection
   confidence and severity are kept separate (SG-07, SG-08).
4. The frame is matched to the GPS sample closest in time and the defect is
   placed on the map from its position in the image, so the location is the
   defect and not the drone. Missing or stale GPS is flagged, never filled in
   with zeros (SG-09, SG-10).
5. The record is stored in SQLite. If the same defect shows up in the next
   frame it is merged into one record with a sighting count (SG-11, SG-12).

From there the dashboard shows what happened to the photos (how many were
taken, usable, had defects, and how many hazards came out of it), the route
and hazards on a map, the photos the camera took, and a repair list sorted
worst first, where an operator can confirm, dismiss or regrade each hazard.
Severity has a sign shape as well as a color, an octagon for high, a diamond
for moderate and a circle for low, so it reads in print and for color-blind
viewers. Each inspection has a printable
report and can be exported as GeoJSON or KML. Records can also be pushed to
a second MEDIC server standing in for the cloud database, and retries never
create duplicates.

## What is not real yet

We want to be upfront about this since it matters for the test plan:

- The demo flight's road images are synthetic. They look like asphalt with
  dark potholes and thin cracks, plus shadows, lane paint and grass to make
  detection harder. The OpenCV detector was tuned on them and does not work
  on real photos (2.9% recall on RDD2022).
- The YOLO model is trained on RDD2022, not on our own footage. Those photos
  come from cars, motorbikes and one drone set in China, at heights and
  angles that aren't ours, and they have no GPS or altitude. Our own data
  collection is scheduled for March 2027, and the model should be fine-tuned
  on it then. The weights aren't committed; see below for how to train them.
- The model finds about half of the labeled defects at best (see the results
  below), well short of the proposed 90% recall.
- Severity thresholds are our proposal and still need team approval. Depth
  can't be measured from a single aerial photo, so potholes are graded by
  their largest dimension and cracks by visible length.
- Nothing runs on the Raspberry Pi or the AI HAT+ yet, and telemetry comes
  from the simulator, not MAVLink.

Numbers from the synthetic data only show that the software works. The
RDD2022 numbers are real, but they come from someone else's cameras and
labels, so they are a starting point rather than evidence for SYS-NFR-1.

## Running the demo

You need Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python backend/main.py
```

Open http://127.0.0.1:5000 and click **Fly demo mission**. The simulator
builds a road, flies 80 m along Hudson Street next to campus at 8 m altitude
and sends each frame through the pipeline while the dashboard updates. Three
problems are injected on purpose: one motion blurred frame, one frame during a
GPS dropout and one with stale telemetry. In the photo strip they show up as
"Blurry", "no GPS" and "stale GPS", and any hazard found in the last two has
its location flagged.

The map tiles and the Barlow font load from the internet. Without a
connection the map area shows a message and everything else still works.

Click any photo and then **See every step** to open the walkthrough. It re-runs that frame and shows each step with the picture the
software actually worked from: the quality check, the road surface mask, the
pothole and crack maps, which detections were kept and why, the measurement,
where it lands on the map and the database record it became. The arrow keys
move between steps, which makes it easy to talk through during a demo.
`docs/demo-script.md` has a suggested order for a five minute demo.

The same flight can be run from a second terminal, which is closer to how
the Pi will talk to the server:

```bash
python scripts/run_mission.py
```

It prints what happened to each frame and, because the simulator knows where
it put every defect, how far off the stored positions are. On our machines
that is usually around 0.4 m on average.

## Running it with the trained model

The model needs PyTorch and Ultralytics (`pip install -r requirements-yolo.txt`,
plus a CUDA build of PyTorch if you have an NVIDIA GPU). Train it once as
described under "Training on real road photos", then:

```bash
MEDIC_DETECTOR=models/rdd2022-yolov8n.pt python backend/main.py
python scripts/load_real_samples.py
```

The second command uploads 12 drone photos from the RDD2022 test split, which
the model never saw in training, into a new inspection and prints what was
labeled next to what was found. Those photos have no GPS or altitude, so the
hazards have no map position and no size, and they all come back as
"uncertain" and flagged for a second look. The demo flight still uses the
OpenCV detector unless `MEDIC_DEMO_DETECTOR` says otherwise.

## Using your own photos

Create an inspection in the dashboard and drop photos into "Add road photos".
If you know the GPS position and altitude, open "Add where and how high these
photos were taken" first.
Without altitude the size can't be measured, so severity comes back as
uncertain and the hazard is flagged for review.

The API works the same way:

```bash
curl -X POST http://127.0.0.1:5000/inspections -H "Content-Type: application/json" -d "{\"location\": \"Hudson St, Hoboken\"}"

curl -X POST http://127.0.0.1:5000/inspections/1/images \
  -F image=@frame.jpg -F latitude=40.7436 -F longitude=-74.0279 \
  -F altitude_m=8 -F heading_deg=13 -F tilt_deg=0
```

To run the detector on a folder without the server:

```bash
python scripts/detect_image.py path/to/photos --out data/generated/detections
```

## Evaluating a detector

```bash
python scripts/generate_samples.py --count 100 --out data/generated/eval
python scripts/evaluate.py --data data/generated/eval
```

The evaluation follows Section XII.C of the test plan: one-to-one matching at
IoU 0.5, classification accuracy, precision, recall, F1, the false positive
rate on defect-free images, a confusion matrix, severity agreement and a
breakdown by condition (shadows, lane paint and so on). Results are saved as
`MEDIC_MM-02_<date>_Trial01_<detector>_Evaluation.json` with the detector
version, thresholds, dataset checksum and git commit.

For reference, the OpenCV detector on 100 synthetic images currently gets
88% precision and 86% recall overall (95% recall on potholes, 75% on cracks)
and has a 3.7% false positive rate on defect-free images. Recall is under the
proposed 90% target, mostly because cracks get split up where they cross lane
paint or run into a pothole.

## Training on real road photos

```bash
pip install -r requirements-yolo.txt
python scripts/prepare_rdd2022.py
python scripts/train_yolo.py --data data/rdd2022/data.yaml --base yolov8n.pt \
    --epochs 12 --batch 32 --name rdd2022-yolov8n
```

`prepare_rdd2022.py` downloads RDD2022 (Arya et al., CC BY-SA 4.0) from the
YOLO export on Hugging Face, skipping Norway, whose photos are 80% of the
download. That leaves 21,161 training, 4,502 validation and 4,561 test photos
from Japan, India, the US, Czechia and China, about 2.3 GB in `data/rdd2022/`.
It also writes the test split in the format `evaluate.py` reads, with the
three crack types merged into one crack class.

We started from the official YOLOv8n weights. Twelve epochs took about an hour
on an RTX 4060 laptop GPU and reached 0.60 mAP50 on the validation split, still
rising when it stopped, so more epochs would likely help. If a run gets
interrupted, `--resume data/generated/runs/<name>/weights/last.pt` picks it up
where it left off, and `--workers 2` keeps memory use down on a 16 GB machine.

Each run saves the weights plus a JSON file recording the dataset checksum,
seed, settings and weight checksum (MM-01). Only load `.pt` files we trained
ourselves or got from a source we trust, since they are Python pickles. See
`models/README.md`.

To evaluate on the test photos the model never saw:

```bash
python scripts/evaluate.py --data data/rdd2022 --annotations test_annotations.json \
    --detector models/rdd2022-yolov8n.pt
```

Results on the 4,561 test photos, matched one-to-one at IoU 0.5:

| Detector | Precision | Recall | Pothole recall | Crack recall | False alarms on clean photos |
| --- | --- | --- | --- | --- | --- |
| OpenCV baseline (1,500 photo subset) | 0.2% | 2.9% | 1.6% | 3.3% | 100% |
| YOLOv8n, reported detections only | 85% | 31% | 49% | 26% | 2.0% |
| YOLOv8n, including ones flagged for review | 73% | 51% | 63% | 48% | 9.4% |

"Reported" means a confidence of at least 0.50. "Flagged for review" adds the
ones between 0.30 and 0.50 that the dashboard marks for a second look. On the
377 drone photos alone, recall is 33% and 57% for the two settings.

The model rarely raises false alarms and almost never mixes up potholes and
cracks (99.5% of matched detections get the right class), but that
classification figure only counts defects it found, so it says little about
SYS-NFR-1 on its own. Most of the misses are cracks, which are long and thin
and hard to box consistently, in RDD2022's labels as much as in the model's
output. The same model finds none of the synthetic potholes, which is why the
demo flight keeps the OpenCV detector.

`train_yolo.py` also works on any folder in the standard YOLO layout, including
the synthetic set from `generate_samples.py`.

## Syncing to a remote database

Start a second server as the stand-in for the cloud, then push:

```bash
python backend/main.py --port 5001 --db backend/remote.db
python scripts/sync_records.py --remote http://127.0.0.1:5001
```

Records stay marked as pending until the remote side confirms them, so
anything recorded while offline goes out on the next push. The dashboard
server can also push on its own with `POST /sync/push` if `MEDIC_REMOTE_URL`
is set.

## Tests

```bash
pytest
```

There are about 160 tests and they take around 30 seconds. Test names start
with the test plan ID they cover, for example
`test_mm06_invalid_hazard_requests_rejected` or
`test_sg03_box_round_trip_under_2px`.

| Test plan IDs | Covered in |
| --- | --- |
| SG-01, SG-02 | `tests/test_quality.py` |
| SG-02, SG-03 | `tests/test_preprocess.py` |
| SG-04, SG-16, MM-05 | `tests/test_models.py` |
| SG-05, SG-06 | `tests/test_detector.py` |
| SG-07, SG-08 | `tests/test_severity.py` |
| SG-09, SG-10, SG-11 | `tests/test_geo.py` |
| SG-12, SG-13 | `tests/test_pipeline.py`, `tests/test_images_api.py` |
| MM-02, MM-03 (metric definitions) | `tests/test_metrics.py` |
| MM-06 to MM-09, MM-13, MM-14, Table XXXVII | `tests/test_api.py` |
| MM-10, JA-10, JA-12 | `tests/test_sync.py` |
| MM-12, JY-11 | `tests/test_reports.py` |
| SYS-03, SYS-04 (simulated) | `tests/test_simulation.py` |

Passing these on synthetic data does not mark a test as passed in the test
register. Most of them still have to be repeated with real data and hardware.

## Project layout

```text
backend/
  main.py           app setup and entry point
  api.py            inspections, hazards, images, reports
  ingest.py         stores an uploaded frame and its hazards
  missions.py       demo mission started from the dashboard
  walkthrough.py    step by step view of how one frame was processed
  sync.py           sending and receiving records between servers
  database.py       SQLite schema and upgrades
  logs.py           request and error logging
  templates/        dashboard and report pages
  static/           dashboard CSS and JS
medic/
  pipeline.py       runs one frame through every step
  explain.py        re-runs a frame and renders what each step saw
  quality.py        input validation and image quality checks
  preprocess.py     letterbox resize for the model and the reverse mapping
  detectors/        OpenCV baseline, YOLO wrapper, model loading
  camera.py         pixel to ground projection
  severity.py       measurement and severity rules
  geo.py            GPS matching, defect location, duplicate matching
  metrics.py        evaluation metrics
  reports.py        report summary, GeoJSON and KML
  synthetic.py      synthetic road images
  simulation.py     simulated flight
scripts/            command line tools described above
tests/              pytest suite
models/             model weights go here (not committed)
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Status, and the detectors for photos and for the demo flight |
| GET, POST | `/inspections` | List or create inspections |
| GET, PATCH | `/inspections/{id}` | Inspection with summary, or update status and notes |
| GET | `/inspections/{id}/hazards` | Hazards for one inspection |
| GET, POST | `/inspections/{id}/images` | List frames, or upload a frame with telemetry |
| GET | `/inspections/{id}/report` | Printable report (`?format=json` for data) |
| GET | `/inspections/{id}/export.geojson` | GeoJSON export |
| GET | `/inspections/{id}/export.kml` | KML export |
| GET, POST | `/hazards` | List hazards or add one by hand |
| GET, PATCH | `/hazards/{id}` | One hazard, or review it (confirm, dismiss, regrade) |
| GET | `/hazards/{id}/crop.jpg` | Close-up of a detected hazard |
| GET | `/images/{id}`, `/images/{id}/file` | Frame details and the original or annotated image |
| GET | `/frames/{id}`, `/images/{id}/walkthrough` | Frame walkthrough page and its step data |
| POST | `/missions/demo`, GET `/missions/{id}` | Start a simulated flight and follow it |
| POST | `/sync/records` | Receive records (remote side) |
| POST | `/sync/push`, GET `/sync/status` | Send pending records and check sync state |

Severity is one of `low`, `moderate`, `high` or `uncertain`. The old value
`medium` from the first version of the API is still accepted and stored as
`moderate`.

## Configuration

| Variable | Default | What it does |
| --- | --- | --- |
| `MEDIC_DB` | `backend/medic.db` | SQLite file |
| `MEDIC_UPLOAD_DIR` | `backend/uploads` | Where frames are stored |
| `MEDIC_DETECTOR` | `baseline` | `baseline` or a path to YOLO weights, used for uploaded photos |
| `MEDIC_DEMO_DETECTOR` | `baseline` | Detector for the simulated demo flight, `same` to use `MEDIC_DETECTOR` |
| `MEDIC_API_KEY` | not set | If set, write requests need an `X-API-Key` header |
| `MEDIC_REMOTE_URL` | not set | Server that `/sync/push` sends records to |
| `MEDIC_REMOTE_API_KEY` | not set | API key for that server |
| `MEDIC_DEBUG` | off | Set to `1` for Flask debug mode, never on a shared network |

Thresholds for image quality, confidence, severity and GPS timing are in
`medic/config.py`, with a note on where each value came from.

## Next steps

Collect and label our own roadway images in March, fine-tune the RDD2022
model on them and evaluate it with the scripts above, then move the pipeline
onto the Pi 5 with the AI HAT+ and read telemetry from the Pixhawk over MAVLink instead of the
simulator. On the server side the remote database still has to be picked,
and the dashboard needs logins before anyone outside the team uses it.
