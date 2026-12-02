# Models

Weights are not committed (they are large and change often). Put `.pt`
files in this folder and point the backend at one:

```bash
MEDIC_DETECTOR=models/medic-20270302-1400.pt python backend/main.py
```

If the variable is not set, or the file can't be loaded, MEDIC uses the
OpenCV baseline detector instead and logs why.

## Training our own

```bash
pip install -r requirements-yolo.txt
python scripts/train_yolo.py --data path/to/dataset/data.yaml --epochs 100
```

The dataset folder uses the YOLO layout that `scripts/generate_samples.py`
also produces (images/, labels/, data.yaml). Each run saves
`models/<name>.pt` and `models/<name>.json`. The JSON records the dataset
manifest checksum, seed, epochs, image size and the weights checksum, which
is what MM-01 and TR-02 ask us to keep.

A model trained on the synthetic images is only useful for checking that the
code path works. It will not detect real potholes.

## The RDD2022 model

`rdd2022-yolov8n.pt` is what the main README's "Training on real road
photos" section produces: YOLOv8n fine-tuned for 12 epochs on the RDD2022
photos (all countries except Norway), four classes (longitudinal, transverse
and alligator cracks, and potholes) that MEDIC reports as crack or pothole.
Its JSON file has the checksums and the final validation scores. It was
trained on RDD2022 (Arya et al., CC BY-SA 4.0), so credit the dataset if you
share the weights or results from it.

## A note on downloaded weights

`.pt` files are Python pickles, and loading one can run arbitrary code. Only
use checkpoints we trained ourselves or ones from a source we trust (for
example the official Ultralytics base models when fine-tuning).
