# Demo script

A six minute walk through the software, in the order we show it. The lines
under each step are what we say, not something to read word for word.

## Before people arrive

1. Start the server from the repo folder:

   ```powershell
   .venv\Scripts\activate
   python backend/main.py
   ```

   It finds the trained model in `models/` by itself. Without the model file
   it still runs, with the OpenCV detector for everything. Skip step 6 below
   in that case.

2. Open http://127.0.0.1:5000 in Chrome. It opens on the screen for adding
   photos. The top bar should say "Photos analyzed with medic-yolov8n-v4, demo
   flight with baseline-opencv". Fly one demo mission and check the map
   loads, since the map tiles need internet.
3. In a second terminal, run `python scripts/load_real_samples.py` once. It
   puts 12 real drone photos into an inspection for step 6.
4. Fly one demo mission ahead of time. If anything misbehaves during the live
   run, that finished inspection is still in the list to fall back on.
5. To start from an empty list, stop the server, move `backend/medic.db` and
   the `backend/uploads` folder somewhere else, and start it again.
6. The dashboard follows the computer's light or dark setting. The round
   button at the right of the top bar switches it. Use the light theme on a
   projector in a bright room.

## 1. The problem (30 seconds)

Potholes and cracks usually get fixed after someone reports them, and manual
road surveys take a lot of time. MEDIC flies a drone over the road, finds the
damage in the camera images, grades it and puts it on a map for the city's
maintenance crew.

## 2. Fly the mission (1 minute)

Click **Fly demo mission**.

- The drone isn't built yet, so this is a simulated flight along Hudson
  Street next to campus. The coordinates are real, the road images are
  generated.
- Point at the five numbered tabs at the top. They are the whole pipeline in
  order: photos taken, sharp enough to check, defects spotted, hazards on
  record, and how many to fix first. The numbers climb as the flight goes,
  and the chart under them draws itself one photo at a time.
- On the map the blue line is the flight path and each white dot is a photo.
  Hazards appear as sign shapes: a red octagon like a stop sign is high, an
  orange diamond like a warning sign is moderate, a green circle is low.
- Point at the photo strip. Photo 4 says "Blurry". We blurred it on purpose
  to show that a bad picture is kept on record but never turns into a bad
  report. Click tab 2, **Sharp enough to check**. Its line goes flat at
  photo 4 and falls below the thin line for photos taken. That gap is the
  photo that was set aside.
- Later photos say "no GPS" and "stale GPS". Those are also injected on
  purpose, and we come back to them below.

## 3. One hazard (45 seconds)

When the flight ends, the worst hazard opens on the right by itself. The
repair list underneath is sorted worst first, and the bar behind each name
compares size.

- The close-up is cropped from the drone photo.
- The size is in real meters, worked out from the altitude and camera angle.
  The severity comes from that size, not from how confident the detector is.
- "Seen in 2 photos" means two overlapping photos saw the same defect. It is
  merged into one record instead of being reported twice. Click tab 4,
  **Hazards on record**. The thin line is defects spotted, the solid line is
  hazards, and the gap between them is the repeat sightings that were merged.
- Move the pointer along the chart. The readout gives the count up to that
  photo and the photo's dot grows on the map. Clicking opens that photo.
- An operator can confirm it, dismiss it or change the severity. Click
  **Confirm** in the repair list. The row now says Confirmed, and "Training
  labels" counts it in both the Export and storage panel and the Database
  panel on the left. Confirmed hazards become labeled examples for the next
  model.

## 4. How it was found (1.5 minutes)

Click **See how it was found**. Use the down arrow to move through the steps.

1. **The photo.** As it came off the drone, plus where it was taken and from
   what height.
2. **Quality check.** It measures detail and brightness first. This one is
   sharp, so it goes on.
3. **Road surface.** Grass is blacked out and lane paint is ignored, so
   painted lines aren't mistaken for cracks.
4. **Potholes.** Bright means darker than the road around it. Only compact
   patches with a sharp edge count, which rules out shadows.
5. **Cracks.** This filter lights up thin dark lines. Straight lines are
   removed because those are curbs and paint edges. Real cracks wander.
6. **Decide what to report.** Each detection has a confidence. High enough
   is reported, in between is flagged for a person to check, low is dropped.
7. **Measure and grade.** Pixels to centimeters, then the severity rule.
8. **Place it on the map.** The blue outline is the patch of road this photo
   covers. The pin is placed from where the defect sits in the picture, so it
   marks the defect, not the drone.
9. **Save the record.** Every defect gets a permanent ID and waits locally
   until the remote database confirms it has it, so nothing is lost if the
   connection drops.

Press **N** to jump to the next photo if someone asks to see another one.

## 5. Things going wrong (30 seconds)

Go back to the dashboard and click the photo marked "no GPS".

- The drone lost its GPS fix for that photo. The hazards are still saved, but
  without a location, and flagged for review. We never fill in a fake
  position.
- The "stale GPS" photo got a position reading that was 0.8 seconds old. The
  position is kept but marked as less reliable.

## 6. Real road photos (1 minute)

Click **Real road photos, RDD2022 drone test set** under **Your photos** in
the sidebar. Demo flights are listed separately below it.

- These are real drone photos from RDD2022, a public road damage dataset from
  the University of Tokyo. We trained a YOLO model on about 21,000 of its
  photos and about 1,000 close-up and drone photos of potholes from three
  smaller public sets. These 12 come from the test split, so the model never
  saw them.
- The page is laid out differently from the flight. These photos have no GPS,
  so there is no map. The photo itself is shown large, with a red outline
  around each pothole, blue around each crack, and dashed yellow around
  anything the model was unsure about.
- Click the top hazard in the repair list: a real crack, found at 64%
  confidence. Its outline lights up in the photo and the rest of the photo
  dims. It works the other way too: click an outline in the photo and that
  hazard opens on the right. With no sizes to compare, the bars in the list
  show how sure the model is.
- Point at the three steps across the top: Add photos, Analyze, Review. The
  bar over Review fills as hazards are confirmed. Dismiss one and its
  outline comes off the photo. Undo puts it back.
- Click photo 4 and then **See every step**. Step 3 shows what the model
  actually sees, the photo scaled to 640 by 640 with gray padding.
- Every hazard is "uncertain" because without a flying height there's no way
  to turn pixels into meters. That's what our own flights will add.
- If there is time, do it live. Click **Inspect road photos**, choose a few
  road photos and click **Analyze**. They are checked one at a time while
  everyone watches, the bar over the Analyze step fills as they go, and each
  one is saved to the database. Pick a close-up photo of a pothole for this,
  because the 12 drone photos only have cracks in them.
- Be straight about the numbers. On 4,561 test photos it reports 43% of the
  labeled defects, and 60% if we count the ones it flags for review. When it
  does report something it is right 80% of the time. Of the potholes in those
  photos it reports a third. On close-up pothole photos from a set it never
  trained on it reports two thirds. The hand-tuned detector from the demo
  flight found 3% on the same kind of photos.

## 7. The report (20 seconds)

In the **Export and storage** panel, click **Open** next to Printable
report. It is a list for a maintenance crew with close-ups, sizes and
locations, worst first. The sign shapes still work on a black and white
printer. The two **Download** buttons under it give the same hazards as
GeoJSON and KML, map files that open in GIS software and Google Earth.

## 8. What is real and what is next (30 seconds)

- Real: the processing, measuring, mapping and record keeping, and a model
  trained and tested on real road photos.
- Simulated: the flight, the GPS and the demo road images.
- Next: fly and label our own footage in March, fine-tune the model on it,
  run everything on the Raspberry Pi 5 with the AI HAT+, and read real GPS
  from the flight controller.

## Questions we might get

**Why does the demo flight use a different detector?** The model only knows
real asphalt. On our generated images it finds none of the potholes, while
the hand-tuned detector was built for them. Each one is used where it works,
and the top bar says which is which.

**Why is recall so low?** Most misses are cracks. They are long and thin, and
RDD2022's labels box them inconsistently, so a reasonable detection often
doesn't overlap the label enough to count. For potholes it depends on where
the photo is from. Half of the test potholes are in the photos from India,
where the labels often cover a whole stretch of broken road, and it reports
a quarter of those. On the rest it reports 39%. Size matters less: it
reports 28% of the small ones and 38% of the largest. We trained the
smallest YOLO model for 50 epochs on a laptop, and the score had levelled
off by the end, so training longer won't fix the rest. More photos do.
Adding about 1,000 close-up and drone photos of potholes took pothole recall
on held-back photos of that kind from under 20% to over 60%. Adding our own
labeled photos is the next step.

**What does it get wrong?** Things shaped like a hole. On 49 photos of
manhole covers, drains and plain road it was not trained on, it reports a
pothole on 13. We trained a version with photos like those added. It does it
on 5 of the 49, but it also misses more real potholes, 2 to 5 points of
recall on most of our close-up sets, so we kept the first one. Every report
goes to a person for review before anything is done about it.

**How accurate is the location?** In the simulation the pins land about
0.4 m from where the simulator put each defect. The requirement is 5 m.
Real GPS and camera angle error will make that worse, which is what JY-09
and JY-10 will measure.

**What happens if the network drops mid flight?** Records stay on the drone
marked as pending and are sent on the next sync. Sending the same record twice
doesn't create a duplicate.

**Can it measure pothole depth?** Not from a single overhead photo, so
potholes are graded by their largest dimension.

## If something goes wrong

- **Map is blank.** No internet. The rest of the dashboard still works.
- **The page stops updating.** Refresh it. A mission keeps running on the
  server even if the page is closed.
- **"Server not reachable" in the top bar.** The server isn't running. Start
  it with `python backend/main.py`.
- **The top bar says baseline-opencv for photos.** The model file wasn't
  found or `MEDIC_DETECTOR` wasn't set in that terminal. The server log says
  which.
- **Odd results after restarting the server several times on Windows.** Make
  sure only one copy of the server is running. Windows lets two of them share
  port 5000.
