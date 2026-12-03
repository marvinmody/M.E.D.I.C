# Datasets

What the detector is trained and tested on, and the other public road damage
datasets we looked at before choosing. We searched Zenodo, Mendeley Data,
figshare and Hugging Face on 2 and 3 December 2026. None of the photos are in
this repo, the prepare scripts download them.

## What we use

| Name in our scripts | Dataset | Photos we use | License | Used for |
| --- | --- | --- | --- | --- |
| `rdd2022` | RDD2022, all countries except Norway. Cars, motorbikes and drones | 30,224 | CC BY-SA 4.0 | training, validation, testing |
| `kent` | An Annotated Water-Filled, and Dry Potholes Dataset. Close-ups, many full of water | 524 of 713 | CC BY 4.0 | training, validation, testing |
| `uav_potholes` | Pothole UAV Image Dataset. A drone flying low over patched lanes | 500 | MIT | training, validation, testing |
| `uneti` | UNETI Road Damage Segmentation Dataset. Phone photos in Vietnam | 191 of 1,095 | CC BY 4.0 | training, validation, testing |
| `india_manholes` | RoadAb-India 2026, only the photos that show a manhole cover and no damage. Phone and dashboard photos of Indian streets | 94 of 2,074 | CC BY 4.0 | training, testing, as photos with no pothole |
| `commons` | Photos from Wikimedia Commons: manhole covers in nine countries, storm drains, drain covers, and plain or patched road | 243 of 472 | each photo its own: CC0, CC BY, CC BY-SA or public domain | training, validation, testing, as photos with no pothole |
| `bandung` | Bandung Pothole Image Dataset (BPID). Phone photos in sun, cloud, after rain and at night | 161 | CC BY 4.0 | testing only |
| `albania` | Albanian road damage test set. Phone photos with the RDD2022 classes | 94 of 200 | CC BY 4.0 | testing only |

`scripts/prepare_rdd2022.py` prepares the first one and
`scripts/prepare_extra_datasets.py` the other seven. The top of each script
says what it changes and why.

`india_manholes` and `commons` were added on 3 December, after
`medic-yolov8n-v4` was trained. Only the trial model `medic-yolov8n-v5` was
trained on them, and it did not replace v4. The main README says why.

Credits:

- RDD2022. Arya, Maeda, Ghosh, Toshniwal and Sekimoto, "RDD2022: A
  multi-national image dataset for automatic Road Damage Detection", 2022.
- Kent. Jihad Dib, Konstantinos Sirlantzis and Gareth Howells (University of
  Kent), Mendeley Data, 2023, https://doi.org/10.17632/tp95cdvgm8.1. Paper:
  Data in Brief 48 (2023) 109206, https://doi.org/10.1016/j.dib.2023.109206
- Pothole UAV Image Dataset for YOLOv8 Instance Segmentation and Depth
  Estimation. Jasman Pardede, Noval Rizky Nugraha, Rizka Milandga Milenio and
  Marisa Premitasari (Institut Teknologi Nasional Bandung), Zenodo, 2026,
  https://doi.org/10.5281/zenodo.23154352
- UNETI Road Damage Segmentation Dataset. Hang Anh Le, Viet Hoa Bui, Duc Co
  Tran, Manh Huan Do, Thi Hai Yen Nguyen, Thi Thuy Linh Tran and Thi Quyen
  Dao (University of Economics - Technology for Industries, Vietnam), Zenodo,
  2026, https://doi.org/10.5281/zenodo.22830366
- Bandung Pothole Image Dataset (BPID). Sabdaul Ulum Jamaludin (Binus
  University), Mendeley Data, 2026, https://doi.org/10.17632/rgymy6dwdd.1
- Albanian road damage test set. Lirije Pysqyli, Zenodo, v1.0, 2026,
  https://doi.org/10.5281/zenodo.23351414
- RoadAb-India 2026. The full credit is with the India check below.
- Wikimedia Commons. Every photo has its own author and license.
  [scripts/commons_photos.csv](../scripts/commons_photos.csv) lists them
  with a link to each photo's page.

CC BY and MIT ask for credit. CC BY-SA also asks that adapted material is
shared under the same license. We do not pass the photos on, and the weights
are not in the repo. If you share weights or results, credit the datasets
above. `prepare_extra_datasets.py` writes the same credits to
`data/extra/ATTRIBUTION.txt` and puts a copy of the Commons list next to it.

## How we check a dataset before using it

We learned this the hard way. Our first two models were trained on an export
of RDD2022 whose "pothole" class turned out to be worn paint, manhole covers
and repair patches. Since then every set goes through the same steps:

1. Draw every label on its photo and look at all of them, not a sample.
2. Look for copies of the same photo, also resized and turned ones.
3. Keep photos of the same spot in the same split, so a pothole in the test
   photos was never trained on from another angle.
4. Check that the photos we test by hand are not in the set.

What that found in the sets we use:

- Kent. The YOLO text labels are wrong for 175 of the 713 photos, the boxes
  sit next to the potholes. The XML labels in the same archive are right, so
  we read those. 160 photos are copies of other photos, 86 of them turned on
  their side. 29 more are left out because the box is on a manhole cover, a
  repair patch, roadworks, a watermarked picture or something else that is
  not a road pothole. The paper describes phone photos taken in the UK. Many
  of the photos look like press and web pictures from other places.
- UNETI. Its three classes are ravelling, rutting with cracks, and potholes.
  Only the last maps onto ours, so we use the 88 photos labeled as potholes
  alone and the 103 with no damage. 18 pothole photos are left out because
  the box is on a manhole cover, along a joint or on a worn surface.
- Drone set. The outlines are accurate. We turn them into boxes and split
  the photos again by flight time.
- Albania. The archive on Zenodo holds 94 of the 200 photos.
- India manholes. 117 JPEG and PNG photos of RoadAb-India 2026 have only
  manhole boxes, and we looked at all of them. 23 are left out. In 8 no
  cover can be seen, only a round hole full of dirt, water or gravel. In 13
  the road or the collar next to the cover is broken away. One has cracks
  next to the cover and one is a second photo of the same cover. A pothole
  reported on those would not be wrong. The set's table of places does not
  match its photos: the batch it lists under Sangli in Maharashtra shows
  Tamil shop signs and Tamil Nadu number plates. So we split by the batches
  the photos are numbered in, one or two phones and one area each. The 42
  photos of one batch are trained on, the 52 of the other batches are test
  photos.
- Commons. We fetched 472 photos from the categories for manhole covers in
  nine countries, storm drains, drain covers, road patches, asphalt, speed
  bumps and skid marks, and looked at every one. 243 are kept: a road,
  pavement or other ground with a cover, a grate or nothing on it, and no
  pothole, broken surface or clear crack. 197 of them show covers and
  drains, 46 plain or patched road. The other 229 are left out: open
  manholes, roadworks, cracked or broken road, unpaved tracks, drawings, old
  photographs, indoor drains, and the "utility covers" that turned out to be
  army caps. One author's photos in one category stay in one split, and a
  fifth of the photos is held back for testing. None of them is among the 40
  photos of the hand check below.
- Cracks are only labeled in RDD2022 and Albania. For Kent, the drone set
  and UNETI we added 99 crack boxes ourselves, see the top of
  `prepare_extra_datasets.py`. On the test photos of those sets, and on
  Bandung, read only the pothole numbers.

## Two more checks, on photos from elsewhere

A model can do well on the test photos of the sets it was trained on and
still miss a pothole in a photo from somewhere else. So a new model is also
run on two groups of photos that no model of ours was trained on.

**India check.** RoadAb-India 2026 has 2,074 phone and dashboard photos of
Indian streets (3 GB) with 639 potholes, and also manholes, patch failures
and 1,837 "surface depressions" that have no class of ours.
`scripts/prepare_india_check.py` takes the JPEG and PNG photos that have a
pothole box, 438 photos with 625 potholes, and writes them to
`data/india_check/`. We do not train on these, because we have drawn and
looked at the pothole labels of only 60 of them. All but two of those boxes
were on a pothole. The other classes are left out, so a hole the model
reports on a labeled depression counts as a false alarm. Read the pothole
recall, and use precision only to compare two models. The photos that show
only manhole covers are the `india_manholes` set above, and none of them is
in this check. 45 of the 438 check photos come from the batch whose manhole
photos we train on.

- RoadAb-India 2026: A Multi-Layer Road Abnormality Dataset with Object
  Annotations, Severity Labels, and Geospatial Context. Puneet, Saransh
  Saini, Prathamesh Pise, Sathishkumar Veerappampalayam Easwaramoorthy and
  Neelesh Shankar Upadhye (Indian Institute of Technology Madras, Sunway
  University), Zenodo, v1.0.0, 2026, https://doi.org/10.5281/zenodo.21701636,
  CC BY 4.0

**Photos from Wikimedia Commons.** 40 photos picked evenly from the
"Potholes" category and its categories for the United States, the United
Kingdom, India, Germany and Canada, taking only JPEG files under CC0, CC BY,
CC BY-SA or in the public domain. They have no labels. Before any model ran
on them we wrote down for each photo whether it clearly shows a road
pothole (14), clearly shows none (8), or is unclear (17: sinkholes, filled
holes, a pothole behind a barrier). One turned out to be a copy of a Kent
training photo and is not counted. Then we looked at what each model drew.
[commons_check.csv](commons_check.csv) lists every photo with its author,
license and link, what we wrote down, and what the models reported. The
photos themselves are not in the repo.

## Looked at and not used

We downloaded these and drew their labels.

| Dataset | License | What we saw |
| --- | --- | --- |
| Bangladesh Road Damage Detection Dataset, Mendeley [ktnx66vtmc](https://doi.org/10.17632/ktnx66vtmc.1) | CC BY 4.0 | Cracks, broken road edges and ravelling are all labeled "pothole" |
| A Curated RGB Dataset for Real-Time Road Damage Detection using YOLO, Mendeley [s3k75x9zf4](https://doi.org/10.17632/s3k75x9zf4.2) | CC BY 4.0 | Contains RDD2022 photos from Japan, stretched to 640 x 640. Very large crack boxes, and some potholes are labeled "erosion" |
| Multi-Weather Pothole Detection (MWPD), Mendeley [s5hx9n2jc3](https://doi.org/10.17632/s5hx9n2jc3.2) | CC BY 4.0 | Stock agency watermarks on some photos. 855 original photos are blown up to 3,087 files by augmentation, and 137 of the originals are in more than one split |
| BD-RoadDamage, Mendeley [rdmgxzcfsz](https://doi.org/10.17632/rdmgxzcfsz.1) | CC BY 4.0 | One folder per class, no boxes |
| Ecuador Pavement Damage Dataset (EPDD), Zenodo [20454801](https://doi.org/10.5281/zenodo.20454801) | CC BY 4.0 | 1,295 phone photos. Pothole boxes on cracking, drain caps and mud, some boxes in the wrong place |
| Road Damage Dataset: Potholes, Cracks and Manholes, Zenodo [18528034](https://doi.org/10.5281/zenodo.18528034) | CC BY 4.0 | 2,009 dashcam frames at 640 x 360 with 1,261 potholes and one crack class. The first labels we drew looked right. Then we looked at 70 pothole boxes up close, and about a third are on drain grates, square repair patches, kerb strips or crack lines. Not trained on. On its 352 frames with only a manhole label our model reports no pothole |
| UAV-PDD2023, Zenodo [8429208](https://doi.org/10.5281/zenodo.8429208) | CC BY 4.0 | 2,440 drone photos at 2592 x 1944, only 195 potholes and they are small. Would have to be cut into tiles first |
| Weather Adverse Road Defect Semantic Segmentation, Zenodo [20365503](https://doi.org/10.5281/zenodo.20365503) | CC BY 4.0 | 335 frames with masks, the defects are tiny and far away |
| IRDD: Iraqi Road Damage Dataset, Zenodo [21167531](https://doi.org/10.5281/zenodo.21167531) | CC BY 4.0 | 8,479 dashcam frames with 2,169 potholes in the RDD2022 classes. Of the 35 pothole boxes we looked at up close, about half are on wet stains, cracks or dark blotches. Not trained on |

## Not downloaded

Judged from their descriptions only.

| Dataset | License | Why not |
| --- | --- | --- |
| RoadDW26, figshare [32952881](https://doi.org/10.6084/m9.figshare.32952881.v1) | CC BY 4.0 | 5,000 drone photos in six classes, 7.3 GB. Worth a look when there is time |
| BR-AsPavDam, Zenodo [16291115](https://doi.org/10.5281/zenodo.16291115) | CC BY 4.0 | Bumper camera in Brazil, five classes with potholes, 12 GB. Worth a look when there is time |
| UAV-based imagery for road damage detection, Zenodo [11473582](https://doi.org/10.5281/zenodo.11473582) | CC BY 4.0 | Small patches cut from maps flown at about 70 m |
| RoadDefects-ISeg, Zenodo [17194814](https://doi.org/10.5281/zenodo.17194814) | CC BY 4.0 | 1,000 photos, 250 per class, outlines only |
| N-RDD2024, Mendeley [27c8pwsd6v](https://doi.org/10.17632/27c8pwsd6v.5) | CC BY 4.0 | The RDD2022 photos again with more classes, so it adds no new photos |
| UAV Road Defect Segmentation Dataset, Zenodo [17952339](https://doi.org/10.5281/zenodo.17952339) | CC BY 4.0 | Made from RDD2022 as well |
| Cracks and Potholes in Road Images, Mendeley [t576ydh9v8](https://doi.org/10.17632/t576ydh9v8.4) | CC BY 4.0 | Masks, no boxes |
| RSD-BD, Mendeley [745n5wnt7v](https://doi.org/10.17632/745n5wnt7v.1) | CC BY 4.0 | One folder per class, no boxes |
| Normal-Pothole-dataset, Zenodo [13334878](https://doi.org/10.5281/zenodo.13334878) | CC BY 4.0 | Whole photos sorted into pothole or normal, no boxes |
| BD-PaveSurface, Zenodo [18735883](https://doi.org/10.5281/zenodo.18735883) | CC BY 4.0 | Sorted into classes, no boxes, 41 GB |
| Moroccan Road Damages Dataset, Mendeley [cvpyh24mhk](https://doi.org/10.17632/cvpyh24mhk.1) | CC BY 4.0 | 77 photos |
| Pothole Mix, Mendeley [kfth5g2xk3](https://doi.org/10.17632/kfth5g2xk3.2) | CC BY NC 3.0 | Non-commercial license, and it is a mix of older sets |
| RoadDamageVision, Mendeley [ypm4h4z25c](https://doi.org/10.17632/ypm4h4z25c.3) | CC BY 4.0 | Not looked at |
| Pavement Distress Dataset, Mendeley [cbm6dkvggn](https://doi.org/10.17632/cbm6dkvggn.1) | CC BY 4.0 | Not looked at |
| Urban Civic Issues Image Dataset (QR4Change), Mendeley [zndzygc3p3](https://doi.org/10.17632/zndzygc3p3.2) | CC BY 4.0 | Photos collected from other sources, 6 GB. Not looked at |
| Road distress data for a mobile detector, figshare [28404875](https://doi.org/10.6084/m9.figshare.28404875.v2) | CC BY 4.0 | Not looked at |

Three records on Zenodo are closed and need a request to the authors:
[15708179](https://doi.org/10.5281/zenodo.15708179),
[19373567](https://doi.org/10.5281/zenodo.19373567) and
[24393013](https://doi.org/10.5281/zenodo.24393013).

On Hugging Face:

| Dataset | License | Why not |
| --- | --- | --- |
| `EDK-Earth/global-potholes-dataset` | CC BY 4.0 | Street-level pictures with coordinates, it is not clear who took them |
| `STAM/genova-road-damage` | labels CC BY 4.0 | The pictures are frames from other people's videos |
| `2ineddine/PotholeCrack2` | none given | No license |
| `VarunVV/byates_potholes`, `taroii/pothole-detection` | none given | No license, copies of Roboflow projects |
| `cvtechniques/Road_Damage_Detection_USA` | none given | A copy of the RDD2022 photos from the United States |
| `mabughali/miia-pothole-train` | Apache 2.0 | Whole photos sorted into classes, no boxes |
| `useKled/capture-nyc-street-potholes` | its own terms | Access has to be requested |
| `AreFovi/PotholeCrackDataset`, `nmata010/aerial-potholes-112025` | CC BY 4.0, MIT | No photos in the repo yet |

Kaggle, Roboflow Universe and IEEE DataPort need an account to download, so
nothing from them is used. Many pothole sets there are copies of each other
with no license or source given.
