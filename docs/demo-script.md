# Demo script

A five minute walk through the software, in the order we show it. The lines
under each step are what we say, not something to read word for word.

## Before people arrive

1. Start the server from the repo folder:

   ```bash
   python backend/main.py
   ```

2. Open http://127.0.0.1:5000 in Chrome. Check the map loads, since the map
   tiles need internet.
3. Fly one demo mission ahead of time. If anything misbehaves during the live
   run, that finished inspection is still in the list to fall back on.
4. To start from an empty list, stop the server, delete `backend/medic.db` and
   the `backend/uploads` folder, and start it again.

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
- Each frame goes through the same software the drone will run. Point at the
  yellow dashed flight path growing on the map and the hazards appearing,
  colored by severity: red high, orange moderate, green low.
- Point at the filmstrip. Frame 4 says "skipped: blurry". We blurred it on
  purpose to show that a bad picture is kept on record but never turns into a
  bad report.
- Later frames say "no GPS" and "stale GPS". Those are also injected on
  purpose, and we come back to them below.

## 3. One hazard (45 seconds)

Click the top row in **Repair priority**. The list is sorted worst first.

- The close-up on the right is cropped from the drone frame.
- The size is in real meters, worked out from the altitude and camera angle.
  The severity comes from that size, not from how confident the detector is.
- "Seen 2 times" means two overlapping frames saw the same pothole. It is
  merged into one record instead of being reported twice.
- An operator can confirm it, dismiss it or change the severity.

## 4. How it was found (2 minutes)

Click **See how it was found**. Use the down arrow to move through the steps.

1. **Camera frame.** The picture as it came off the drone, plus where it was
   taken and from what height.
2. **Quality check.** It measures detail and brightness first. This one is
   sharp, so it goes on.
3. **Road surface.** Grass is blacked out and lane paint is ignored, so
   painted lines aren't mistaken for cracks.
4. **Potholes.** Bright means darker than the road around it. The road edges
   also glow because asphalt looks dark next to the sidewalk, but they're long
   and thin, so the shape test throws them out. Only compact patches with a
   sharp edge count.
5. **Cracks.** This filter lights up thin dark lines. Straight lines are
   removed because those are curbs and paint edges. Real cracks wander.
6. **Decisions.** Each detection has a confidence. High enough is reported,
   in between is flagged for a person to check, low is dropped.
7. **Measure and grade.** Pixels to centimeters, then the severity rule.
8. **Map.** The yellow box is the patch of road this frame covers. The pin is
   placed from where the defect sits in the picture, so it marks the defect,
   not the drone.
9. **Record.** Every defect gets a permanent ID and waits locally until the
   remote database confirms it has it, so nothing is lost if the connection
   drops.

Press **N** to jump to the next frame if someone asks to see another one.

## 5. Things going wrong (30 seconds)

Go back to the dashboard and click the frame marked "no GPS".

- The drone lost its GPS fix for that frame. The hazards are still saved, but
  without a location, and flagged for review. We never fill in a fake
  position.
- The "stale GPS" frame got a position reading that was 0.8 seconds old. The
  position is kept but marked as less reliable.

## 6. The report (30 seconds)

Click **Open report**. It is a printable list for a maintenance crew with
close-ups, sizes and locations, worst first. The GeoJSON and KML buttons give
the same hazards as map files that open in Google Earth or GIS software.

## 7. What is real and what is next (30 seconds)

- The detector shown is a hand-tuned baseline. On our synthetic test images
  it finds about 86% of defects. Those numbers only show the software works,
  not that it meets the 80% accuracy requirement.
- Next: collect and label real road images in March, train the YOLO model,
  run everything on the Raspberry Pi 5 with the AI HAT+, and read real GPS
  from the flight controller.

## Questions we might get

**Why not use YOLO already?** It needs labeled real images to train on. The
code already supports a YOLO model and falls back to the baseline if a model
file is broken.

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
- **"Backend not reachable" in the top bar.** The server isn't running. Start
  it with `python backend/main.py`.
- **Odd results after restarting the server several times on Windows.** Make
  sure only one copy of the server is running. Windows lets two of them share
  port 5000.
