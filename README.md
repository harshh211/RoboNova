# RoboNova: The Semantic Inspector

A shelf-inspection robot built on a GoPiGo3. It drives through store aisles, recognizes products on shelves, and tells staff **which products are missing and where**.

**CSC 4120 · Introduction to Robotics · Georgia State University · Fall 2026**

**Author:** Harshvardhan Kamble

**Demo video:** https://drive.google.com/drive/folders/1viB8N6gDR6yPF99ZMxiH0UPSXh6Ridu7?usp=sharing

---

## What It Does

1. **Baseline Round:** The robot drives through the aisles using a snake-like route, stops every 10 cm, and captures images of both shelves using a pan-tilt camera. It recognizes the taught products and records their locations.
2. **Inspection Round:** The robot follows the same route and checks for previously recognized products. Products that are no longer detected are reported as missing.
   - **Restocking:** Displays missing products and their locations.
   - **Shelves:** Shows baseline images alongside current images.
   - **LiDAR Map:** Displays numbered markers indicating missing-product locations.
3. **Safety:** The distance sensor and LiDAR detect obstacles and stop the robot approximately 20 cm before them. If an aisle remains blocked for 5 seconds, the front camera captures the obstacle, YOLO identifies it, and the information is reported.

The system focuses on recognizing actual products rather than comparing image pixels, helping reduce false alarms caused by lighting changes and small position shifts.

## Features

- **Product Recognition:** Teach products using three photos through the dashboard. Recognition uses ORB feature points and RANSAC with at least 10 matching points.
- **YOLOv3-tiny:** Detects everyday objects using 80 COCO classes, with approximately 1.7 seconds of processing time per photo on the Raspberry Pi 3.
- **LiDAR Mapping (Simple SLAM):** Uses wheel odometry and IMU heading, with LiDAR scan matching to correct drift. Map resolution is 5 cm.
- **IMU Navigation:** Heading control and closed-loop 90-degree turns.
- **Web Dashboard:** Includes live shelf and front cameras, 360-degree LiDAR visualization, mapping, restocking reports, and manual controls.

## Hardware

| Component | Purpose |
|---|---|
| GoPiGo3 + Raspberry Pi 3 | Robot base and computer |
| USB camera with pan-tilt | Shelf photography |
| Raspberry Pi Camera V2 | Front camera and obstacle photos |
| LD19 / D500 LiDAR | Obstacle detection and mapping |
| Distance sensor (I²C) | Obstacle detection |
| IMU (port AD2) | Heading control and turns |

## Software and Technologies

- Python 3.7
- OpenCV 4.3
- NumPy and Pillow
- YOLOv3-tiny
- ORB and RANSAC
- EasyGoPiGo3 and di_sensors
- picamera and pyserial
- Standard Python library web server
- Multithreading

The project uses a single Python application with parallel threads instead of Flask or ROS.

## Team Contributions

The project was divided into three main areas: Vision, Navigation and Safety, and Integration and Interface.

### Harshvardhan Kamble – Vision

- Raspberry Pi camera setup and pan-tilt control.
- Image capturing and processing.
- Product change detection.
- ORB and RANSAC-based product recognition.
- YOLOv3-tiny integration.
- Duplicate report handling.

### Yogesh – Navigation and Safety

- Robot movement and navigation.
- IMU heading control.
- 90-degree turns.
- Snake-route navigation.
- Distance sensor integration.
- LiDAR-based obstacle detection.

### Maulin – Integration and Interface

- Web dashboard development.
- Live camera streaming.
- Report generation and interface.
- Integration of software components.
- Threading and system integration.
- Mock aisle setup and test logging.

All three team members contributed to their assigned areas to develop the complete robotics system.

## Setup

1. Copy the following files into one folder on the robot (for example, using JupyterLab at `http://10.10.10.10/python`):
   - `robonova_app.py`
   - `yolov3-tiny.cfg`
   - `coco.names`
   - `products/` folder

2. Download YOLO weights into the same folder:

```bash
wget https://pjreddie.com/media/files/yolov3-tiny.weights
```

3. Install pyserial if it is missing:

```bash
pip3 install pyserial
```

## Run

```bash
python3 robonova_app.py
```

Open the following address in a browser connected to the robot's Wi-Fi:

`http://10.10.10.10:5000`

## How to Use

1. **Teach Products:** Open Manual Controls → Teach a Product. Position the product inside the yellow box, approximately 30 cm from the camera, enter its name, and save three photos.
2. **Baseline Round:** Fill the shelves and press BASELINE ROUND.
3. **Inspection:** Remove selected products and press START INSPECTION.
4. **View Results:** Check the Restocking, Missing Items, Shelves, and LiDAR Map tabs.

Press STOP (or Space / Esc) to stop the robot at any time.

## Main Settings

Located near the top of `robonova_app.py`.

| Setting | Default | Description |
|---|---:|---|
| `AISLE_CM` | 140 | Aisle length in cm |
| `PASSES` | 2 | Number of aisles |
| `PHOTO_EVERY_CM` | 10 | Distance between photo stops |
| `STOP_MM` | 200 | Obstacle stopping distance |
| `INV_MIN_MATCH` | 10 | Minimum matching points for recognition |
| `LIDAR_FRONT_DEG` | 264 | LiDAR angle facing the robot's front |

## Results

| Test | Result | Target |
|---|---|---|
| Removed products found (final setup) | 4/4 at correct locations | ≥ 80% |
| Wrong product names (final setup) | 1 | ≤ 1 |
| Obstacle stopping (6 tests) | 6/6, gap 18.8 ± 1.9 cm | ≥ 10 cm |
| Collisions (6 tests) | 0 | 0 |
| Turn accuracy (5 tests) | 91.0 ± 6.5° | 90° |
| Product naming (10 products × 10 attempts) | ~65% named, 0 wrong | — |
| YOLO processing speed | ~1.7 seconds/photo | — |

Approximately 15 tuning runs were completed before reaching the final setup. Earlier versions used pixel comparison, which was less reliable under changing lighting conditions and blurry images.

## Known Limitations

- Products without recognizable logos or features, such as plain black mugs, are difficult to identify.
- Very low obstacles may be missed because both sensors face forward and the robot does not have a physical bumper.
- The simple SLAM implementation does not include loop closure, so mapping errors can accumulate over longer routes.
- The camera currently covers only one shelf level.

## Future Improvements

- Train a more accurate product detection model using a larger dataset.
- Upgrade to Raspberry Pi 5 or NVIDIA Jetson.
- Add OCR for price tags and shelf labels.
- Add camera tilt scanning for upper and lower shelves.
- Send restocking notifications directly to staff phones.
- Implement full SLAM with loop closure using ROS 2.

## AI Use

Claude (Anthropic) was used for coding assistance, debugging, and documentation drafting in accordance with the course AI policy. All robot testing was performed by the author.
