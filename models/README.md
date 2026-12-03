# Models

Weights are not committed (they are large and change often). The server
looks in this folder for models saved by `scripts/train_yolo.py` and uses the
one with the best validation score. To choose one yourself, point the backend
at it:

```bash
MEDIC_DETECTOR=models/medic-20270302-1400.pt python backend/main.py
```

With no trained model here, or if the file can't be loaded, MEDIC uses the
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

`rdd2022-yolov8n-v3.pt` is what the main README's "Training" section
produces: YOLOv8n fine-tuned for 50 epochs on the RDD2022 photos (all
countries except Norway), four classes (longitudinal, transverse and
alligator cracks, and potholes) that MEDIC reports as crack or pothole. Its
JSON file has the checksums, the final validation scores and the confidence
cut-offs. It was trained on RDD2022 (Arya et al., CC BY-SA 4.0), so credit
the dataset if you share the weights or results from it.

Two earlier models, `rdd2022-yolov8n.pt` and `rdd2022-yolov8n-v2.pt`, were
trained on labels where the "pothole" class was really worn lane lines,
manhole covers and repair patches. They do not find potholes. If you still
have them, keep them out of this folder (we moved ours to `models/retired/`).
Their validation scores were measured on those same labels and look higher
than the v3 score, so the server would pick them first.

## A note on downloaded weights

`.pt` files are Python pickles, and loading one can run arbitrary code. Only
use checkpoints we trained ourselves or ones from a source we trust (for
example the official Ultralytics base models when fine-tuning).
