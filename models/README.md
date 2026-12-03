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

## The current model

`medic-yolov8n-v4.pt` is what the main README's "Training" section
produces: YOLOv8n fine-tuned for 50 epochs on the RDD2022 photos (all
countries except Norway) and on three smaller sets of potholes seen up close
and from a drone. It has four classes (longitudinal, transverse and
alligator cracks, and potholes) that MEDIC reports as crack or pothole. Its
JSON file has the checksums, the folders it was trained on, the final
validation scores and the confidence cut-offs.

It was trained on RDD2022 (Arya et al., CC BY-SA 4.0), An Annotated
Water-Filled, and Dry Potholes Dataset (Dib et al., CC BY 4.0), the Pothole
UAV Image Dataset (Pardede et al., MIT) and the UNETI Road Damage
Segmentation Dataset (Le et al., CC BY 4.0). Credit them if you share the
weights or results from it. The full credits are in `docs/datasets.md`.

## Models we tried

`models/candidates/` is for a model that is still being tested. The server
does not look there. `medic-yolov8n-v5.pt` is v4 trained further with photos
of manhole covers and drains, and also used the photos from RoadAb-India
2026 and Wikimedia Commons credited in `docs/datasets.md`. It raises fewer
false alarms on those and misses more potholes, so it did not replace v4.
The main README has the numbers.

## Older models

If you still have these, keep them out of this folder (we moved ours to
`models/retired/`). The server picks the model with the best validation
score. Their scores were measured on other photos or other labels than the
current model's, so they say nothing about which model is better.

- `rdd2022-yolov8n-v3.pt` was trained on RDD2022 alone. It works, but it
  misses most potholes photographed up close, above all the ones full of
  water. The main README compares it with the current model.
- `rdd2022-yolov8n.pt` and `rdd2022-yolov8n-v2.pt` were trained on labels
  where the "pothole" class was really worn lane lines, manhole covers and
  repair patches. They do not find potholes. The score of the second one
  was measured on those same labels and is higher than the current
  model's, so the server would pick it first.

## A note on downloaded weights

`.pt` files are Python pickles, and loading one can run arbitrary code. Only
use checkpoints we trained ourselves or ones from a source we trust (for
example the official Ultralytics base models when fine-tuning).
