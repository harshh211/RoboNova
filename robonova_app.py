#!/usr/bin/env python3
# ===== RoboNova web app (v6: + LiDAR map (simple SLAM), taught products, YOLO names, LiDAR radar and obstacle stop) =====
# A real website served by the robot. Run it in a JupyterLab Terminal:
#     python3 robonova_app.py
# then open  http://10.10.10.10:5000  in your browser (on the robot's Wi-Fi).
# Stop it with Ctrl+C in the terminal.
# Close every notebook kernel first: this app must be the only program using the robot.
# Keep the robot still for 2 seconds after starting (the IMU calibrates).

import io, os, json, time, threading, glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageDraw
from easygopigo3 import EasyGoPiGo3
from picamera import PiCamera

# ---------- Settings (match your wiring) ----------
PORT = int(os.environ.get("ROBONOVA_PORT", "5000"))
IMU_PORT = "AD2"     # IMU plugged into AD2
GYRO_AXIS = 1        # gyro axis that measures turning (from our IMU test)
USB_CAM = "auto"     # USB camera: "auto" finds it by name (its /dev/video number can change after a reboot)
SWAP_CAMERAS = True  # True: the USB camera is on the pan-tilt (shelf photos) and the Pi camera looks forward
PI_CAM_ROTATION = 180  # the Pi camera is mounted upside down: turn its picture 180 degrees (0 if mounted normally)
USB_CAM_ROTATION = 0   # turn the USB camera picture (0 or 180). Both can also be flipped with buttons on the page.
STOP_MM = 200        # obstacle stop distance
TILT_FORWARD = 180   # tilt angle where the camera looks straight ahead
DRIVE_DPS = 170      # wheel speed when driving (degrees/second)
TURN_DPS = 110       # wheel speed when turning (slower = gentler, more even turns)
TURN_EARLY = 3       # stop turning this many degrees early (the robot coasts a bit)
KP = 6               # how hard to steer back to a straight line (per degree of drift)
# Snake route around the shelves (no stopping): the robot drives slowly up one aisle,
# U-turns, drives down the next aisle, and so on. Photos are taken WHILE it moves.
#   start ->  pass 1 (up)  | shelf 1 |  pass 2 (down)  | shelf 2 |  pass 3 (up)  | shelf 3 |  pass 4 (down)
# Mock aisle (Dec 14): 3 shelves, 152 cm long; left aisle 76 cm wide, right aisle 66 cm wide.
PASSES = 2            # number of aisles the robot drives (left aisle, then right aisle)
AISLE_CM = 140        # length of each pass: 55 inches (the robot turns after driving this far)
AISLE_GAP_CM = 76     # centre of left aisle -> centre of right aisle (38 + ~5 divider + 33)
OUTER_SHELVES = True  # shelves on BOTH sides of every aisle (photograph left and right on every pass)
FIRST_UTURN = "right" # the first U-turn goes right (shelf 1 is on the robot's right at the start)
PHOTO_EVERY_CM = 5    # stop every 5 cm and take the photos (10 = half the time, still fine)
STOP_AND_SHOOT = True # True: the robot STOPS at each photo point (sharp photos, same spot every run); False: shoots while moving
SLOW_DPS = 60         # wheel speed between photo stops
PAN_LEFT, PAN_RIGHT = 180, 0    # camera looks straight at the left / right shelf (less wall and window behind it)
PAN_SETTLE_S = 0.25   # wait after the camera stops moving before the photo
SERVO_DPS = 90        # how fast the pan-tilt moves (degrees per second): slow and smooth
TILT_HIGH = 165       # tilt for the upper shelf photos: 15 degrees up (the narrow USB camera needs 2 heights to cover the shelf)
SCAN_LOOP = True      # camera goes round at each photo point: side -> up -> across -> down
PHOTO_HIGH = True     # also take the "upper" photos (needed with the narrow USB camera)
# Change detection: stricter = fewer false alarms
UTURN_STOP_MM = 80        # during the U-turn crossing, stop only if something is closer than 8 cm
DIFF_THRESHOLD = 0.25     # how different a spot must be
MIN_CHANGE_BLOCKS = 12    # smallest change, in 8x8-pixel blocks (6 before); a can at 35 cm is about 100 blocks
MIN_PHOTOS = 3            # a real item is seen from 3+ neighbouring photo points (5 cm apart); fewer = noise
REPORT_NEW = False        # "new object" (blue) reports were false alarms on the real aisle: report only empty (restock)
REPORT_MOVED = False      # "moved" (yellow) reports were mostly false alarms on the real aisle: report only empty / new
MAX_CHANGE_FRAC = 0.50    # ignore "changes" bigger than half the photo: that is the robot standing a bit differently, not an item
EMPTY_RATIO = 1.5         # "empty": the spot stood out from the shelf 1.5x more before than now
WAIT_BLOCKED_S = 5    # something in the aisle: wait this long for it to move before reporting it
# LiDAR (D500 / LD19 on its USB adapter). Found with the box tests: front = 264°, angles go clockwise.
LIDAR_PORT = "/dev/ttyUSB0"
LIDAR_FRONT_DEG = 264
LIDAR_CLOCKWISE = True
LIDAR_TO_FRONT_MM = 100      # from the LiDAR's center to the robot's front edge
ROBOT_HALF_W_MM = 110        # half the robot's width (+ a little margin)
USE_LIDAR_FOR_OBSTACLES = True
# LiDAR map (simple SLAM: wheel odometry + IMU heading, corrected by scan matching against the map)
MAP_CELL_MM = 50          # one map cell = 5 cm
MAP_SIZE = 240            # cells per side: 12 m x 12 m, the start point in the middle
MAP_MATCH = True          # correct drift by matching each LiDAR scan to the map built so far
# YOLO (object names). Put yolov3-tiny.cfg, yolov3-tiny.weights and coco.names next to this file (or in a "yolo" folder).
YOLO_CONF = 0.30     # how sure YOLO must be (0-1) before it names something
YOLO_SIZE = 320      # picture size YOLO looks at: 320 = faster, 416 = a bit more accurate
# Taught products: photos saved with the "Teach a product" button (or put your own in this folder: <name>_1.jpg)
PRODUCTS_DIR = "products"
PRODUCT_MIN_MATCH = 10   # how many matching logo/label points are needed to say "this is the Monster can"
# "Go around obstacle" path sizes:
SIDE_CM = 35
PASS_CM = 50
AFTER_CM = 40

SAVE = "dashboard_runs"
REPORT_DIR = os.path.join(SAVE, "report")
os.makedirs(REPORT_DIR, exist_ok=True)

# ---------- Robot setup ----------
hw = threading.Lock()                                # one lock for the sensors (Dexter's file mutex breaks with threads)
gpg = EasyGoPiGo3(use_mutex=False)
dist = gpg.init_distance_sensor()
if dist is None: print("Distance sensor not found: check the I2C cable")
pan = gpg.init_servo("SERVO2")                       # bottom servo: left/right
tilt = gpg.init_servo("SERVO1")                      # top servo: up/down
servo_pos = {"pan": 90, "tilt": TILT_FORWARD}
try:
    from di_sensors.easy_inertial_measurement_unit import EasyIMUSensor
    imu = EasyIMUSensor(port=IMU_PORT, use_mutex=False)
except Exception as e:
    imu = None
    print("IMU not found (the app still works without it):", e)

stop_flag = threading.Event()
busy_lock = threading.Lock()
heading = [0.0]

def read_dist():
    """Distance in mm, or -1 if the sensor did not answer."""
    global dist
    with hw:
        try:
            if dist is None: dist = gpg.init_distance_sensor()
            return dist.read_mm() if dist is not None else -1
        except Exception:
            return -1

def read_gyro():
    with hw:
        return imu.safe_read_gyroscope()[GYRO_AXIS]

def move_servo(name, delta=0, to=None, smooth=True):
    """Move a servo; smooth=True glides there at SERVO_DPS instead of jumping."""
    v = to if to is not None else servo_pos[name] + delta
    v = max(0, min(180, v)); srv = pan if name == "pan" else tilt
    cur = servo_pos[name]
    if smooth and abs(v - cur) > 3:
        step = 3 if v > cur else -3
        for a in range(int(cur) + step, int(v), step):
            srv.rotate_servo(a); servo_pos[name] = a
            time.sleep(3.0 / SERVO_DPS)
    srv.rotate_servo(v); servo_pos[name] = v
    return v

# ---------- LiDAR ----------
lidar = {"ok": False, "err": "", "dist": [0] * 360, "t": [0.0] * 360}

def lidar_loop():
    import struct
    try:
        import serial
        ser = serial.Serial(LIDAR_PORT, 230400, timeout=0.1)
    except Exception as e:
        lidar["err"] = str(e)
        print("LiDAR not available (the app still works without it):", e)
        return
    lidar["ok"] = True; buf = b""
    while True:
        try:
            buf += ser.read(1024)
        except Exception as e:
            lidar["err"] = str(e); time.sleep(0.5); continue
        while len(buf) >= 47:
            i = buf.find(b"\x54\x2c")                      # start of a data packet
            if i < 0: buf = buf[-1:]; break
            if len(buf) - i < 47: buf = buf[i:]; break
            pkt = buf[i:i + 47]; buf = buf[i + 47:]
            start = struct.unpack_from("<H", pkt, 4)[0] / 100.0
            end = struct.unpack_from("<H", pkt, 42)[0] / 100.0
            span = (end - start) % 360
            if span > 30: continue                            # broken packet
            now = time.time()
            for j in range(12):
                d = struct.unpack_from("<H", pkt, 6 + 3 * j)[0]
                if d <= 60: continue                          # no reading / too close (the robot itself)
                a = (start + span * j / 11.0) % 360
                rel = (a - LIDAR_FRONT_DEG) % 360 if LIDAR_CLOCKWISE else (LIDAR_FRONT_DEG - a) % 360
                b = int(rel) % 360                            # 0 = front, 90 = right, 180 = back, 270 = left
                lidar["dist"][b] = d; lidar["t"][b] = now

def lidar_points(max_age=0.6):
    """Fresh LiDAR points as (angle, mm): 0 = robot front, 90 = right, 270 = left."""
    now = time.time()
    return [(b, lidar["dist"][b]) for b in range(360) if now - lidar["t"][b] < max_age]

def lidar_front_mm():
    """Gap between the robot's front edge and the nearest thing in its path (None if no LiDAR)."""
    if not lidar["ok"]: return None
    best = None
    for b, d in lidar_points():
        if 90 < b < 270: continue                             # behind the robot
        r = np.radians(b); x, y = d * np.sin(r), d * np.cos(r)
        if abs(x) <= ROBOT_HALF_W_MM and y > LIDAR_TO_FRONT_MM:
            gap = y - LIDAR_TO_FRONT_MM
            if best is None or gap < best: best = gap
    return best

def lidar_side_mm(center):
    pts = [d for b, d in lidar_points() if min(abs(b - center), 360 - abs(b - center)) <= 10]
    return min(pts) if pts else None

def read_front():
    """Distance to the nearest thing ahead: distance sensor (low) + LiDAR (high), whichever is closer."""
    d = read_dist()
    if not USE_LIDAR_FOR_OBSTACLES: return d
    l = lidar_front_mm()
    vals = [v for v in (d if d > 0 else None, l) if v is not None]
    return int(min(vals)) if vals else d

# ---------- Cameras ----------
frames = {"pi": None, "front": None}                 # latest small JPEG of each camera (for the live views)
rot = {"pi": PI_CAM_ROTATION, "usb": USB_CAM_ROTATION}
ROT_FILE = os.path.join(SAVE, "camera_rotation.json")
try:
    with open(ROT_FILE) as _f: rot.update(json.load(_f))
except Exception:
    pass

def flip_camera(which):
    """Turn a camera's picture by 180 degrees (button on the page); remembered for next time."""
    rot[which] = (rot[which] + 180) % 360
    if which == "pi" and cam is not None: cam.rotation = rot["pi"]
    try:
        with open(ROT_FILE, "w") as f: json.dump(rot, f)
    except Exception as e:
        print("could not save camera rotation:", e)
    return rot[which]
viewers = {"pi": 0, "front": 0}                      # how many browser tabs are watching each camera
cam_lock = threading.Lock()
try:
    cam = PiCamera(resolution=(640, 480), framerate=15)
    cam.rotation = rot["pi"]
    time.sleep(2)
except Exception as e:
    cam = None
    print("Pi camera not available:", e)

def snap():
    """Full-size shelf photo (640x480, RGB numpy array) from the camera on the pan-tilt."""
    if SWAP_CAMERAS:
        return usb_snap()
    return pi_snap()

def shelf_cam_ok():
    return (usb is not None) if SWAP_CAMERAS else (cam is not None)

def pi_snap():
    with cam_lock:
        buf = np.empty((480, 640, 3), dtype=np.uint8)
        cam.capture(buf, "rgb", use_video_port=True)
        return buf

def with_yolo_boxes(jpg):
    if yolo["live"] and yolo["boxes"] and time.time() - yolo["t"] < 3:
        im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        im = cv2.cvtColor(yolo_draw(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), yolo["boxes"]), cv2.COLOR_RGB2BGR)
        jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
    return jpg

def pi_live():
    key = "front" if SWAP_CAMERAS else "pi"          # which live view the Pi camera feeds
    stream = io.BytesIO()
    while cam is not None:
        if viewers[key] == 0:
            time.sleep(0.2); continue
        try:
            with cam_lock:
                stream.seek(0); stream.truncate()
                cam.capture(stream, format="jpeg", use_video_port=True, resize=(480, 360), quality=70)
            jpg = stream.getvalue()
            frames[key] = with_yolo_boxes(jpg) if key == "pi" else jpg
        except Exception:
            time.sleep(0.5)
        time.sleep(0.08)

usb = None
usb_frame = [None]
usb_seq = [0]                                        # counts USB frames, so a photo can wait for a fresh one
try:
    import cv2
    def usb_candidates():
        if USB_CAM != "auto": return [USB_CAM]
        found = []
        for d in glob.glob("/sys/class/video4linux/video*"):
            try:
                if "usb" in open(os.path.join(d, "name")).read().lower(): found.append(int(d.rsplit("video", 1)[1]))
            except Exception: pass
        return sorted(found) or [1, 0]
    for idx in usb_candidates():
        usb = cv2.VideoCapture(idx)
        if usb.isOpened():
            usb.set(cv2.CAP_PROP_FRAME_WIDTH, 640); usb.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); usb.set(cv2.CAP_PROP_FPS, 10)
            if usb.read()[0]:
                print("Front USB camera: /dev/video%s" % idx); break
        usb.release()
    else:
        raise RuntimeError("camera did not open")
except Exception as e:
    usb = None
    print("Front USB camera not found (the app still works without it):", e)

def usb_live():
    key = "pi" if SWAP_CAMERAS else "front"          # which live view the USB camera feeds
    while usb is not None:
        try:
            ok, frame = usb.read()
            if not ok:
                time.sleep(0.2); continue
            if rot["usb"] == 180: frame = cv2.rotate(frame, cv2.ROTATE_180)
            usb_frame[0] = frame; usb_seq[0] += 1
            if viewers[key] > 0:
                small = cv2.resize(frame, (480, 360))
                jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                frames[key] = with_yolo_boxes(jpg) if key == "pi" else jpg
        except Exception:
            time.sleep(0.5)

def usb_snap():
    """A FRESH USB frame (taken after this call: the camera may have just moved), RGB."""
    if usb is None: raise RuntimeError("USB camera not available")
    start = usb_seq[0]; t0 = time.time()
    while usb_seq[0] < start + 3 and time.time() - t0 < 1.5:   # skip frames buffered before the move
        time.sleep(0.02)
    return cv2.cvtColor(usb_frame[0], cv2.COLOR_BGR2RGB).copy()

def obstacle_photo():
    """Photo from the camera that looks forward."""
    try:
        if SWAP_CAMERAS:
            if cam is not None: return Image.fromarray(pi_snap())
        elif usb_frame[0] is not None:
            return Image.fromarray(cv2.cvtColor(usb_frame[0], cv2.COLOR_BGR2RGB))
    except Exception as e:
        print("obstacle photo error:", e)
    return Image.fromarray(snap())

# ---------- YOLO: names the objects (bottle, cup, person...) ----------
yolo = {"ok": False, "err": "loading...", "net": None, "outs": None, "names": [], "which": "",
        "live": False, "boxes": [], "t": 0.0, "sec": None, "product": None}
yolo_lock = threading.Lock()

def yolo_load():
    try:
        import cv2
        here = os.path.dirname(os.path.abspath(__file__))
        folders = [here, os.path.join(here, "yolo"), os.getcwd(), os.path.join(os.getcwd(), "yolo")]
        def find(name):
            for f in folders:
                if os.path.isfile(os.path.join(f, name)): return os.path.join(f, name)
        ver = tuple(int(x) for x in cv2.__version__.split(".")[:2])
        models = (["yolov4-tiny"] if ver >= (4, 4) else []) + ["yolov3-tiny"]   # v4-tiny needs OpenCV 4.4+
        for m in models:
            cfg, w = find(m + ".cfg"), find(m + ".weights")
            if cfg and w: break
        else:
            raise RuntimeError("YOLO files not found (need yolov3-tiny.cfg, yolov3-tiny.weights, coco.names)")
        names_file = find("coco.names")
        if not names_file: raise RuntimeError("coco.names not found")
        net = cv2.dnn.readNetFromDarknet(cfg, w)
        yolo.update(net=net, outs=net.getUnconnectedOutLayersNames(),
                    names=open(names_file).read().strip().split("\n"), which=m, ok=True, err="")
        t = time.time(); yolo_detect(np.zeros((480, 640, 3), np.uint8))   # first run is slow: do it now
        yolo["sec"] = round(time.time() - t, 2)
        print("YOLO ready (%s, %.1f s per photo)" % (m, yolo["sec"]))
    except Exception as e:
        yolo["ok"] = False; yolo["err"] = str(e)
        print("YOLO not available (the app still works without it):", e)

def yolo_detect(img, bgr=False, conf=YOLO_CONF):
    """Find objects in a photo. Returns [(name, score, (x0, y0, x1, y1)), ...], best first."""
    if not yolo["ok"]: return []
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (YOLO_SIZE, YOLO_SIZE), swapRB=bgr, crop=False)
    t = time.time()
    with yolo_lock:
        yolo["net"].setInput(blob)
        outs = yolo["net"].forward(yolo["outs"])
    yolo["sec"] = round(time.time() - t, 2)
    boxes, scores, ids = [], [], []
    for out in outs:
        for row in out:
            cls = row[5:]; c = int(np.argmax(cls)); sc = float(cls[c])
            if sc < conf: continue
            cx, cy, bw, bh = row[0] * w, row[1] * h, row[2] * w, row[3] * h
            boxes.append([int(cx - bw / 2), int(cy - bh / 2), int(bw), int(bh)]); scores.append(sc); ids.append(c)
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf, 0.4) if boxes else []
    found = []
    for i in np.array(keep).flatten():
        x, y, bw, bh = boxes[i]
        found.append((yolo["names"][ids[i]], scores[i], (max(0, x), max(0, y), min(w, x + bw), min(h, y + bh))))
    return sorted(found, key=lambda f: -f[1])

def yolo_name(img, box=None):
    """Name of the object in a photo (or inside one box of it), or None."""
    if not yolo["ok"]: return None
    try:
        if box is None:
            found = yolo_detect(img)
            return found[0][0] if found else None
        x0, y0, x1, y1 = box; h, w = img.shape[:2]
        mx, my = max(40, (x1 - x0) // 2), max(40, (y1 - y0) // 2)          # look a bit wider than the box
        cx0, cy0, cx1, cy1 = max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)
        found = yolo_detect(img[cy0:cy1, cx0:cx1])
        if found: return found[0][0]
        best, best_v = None, 0                                             # try the whole photo
        for name, sc, (a0, b0, a1, b1) in yolo_detect(img):
            ov = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
            v = ov / float(max(1, (x1 - x0) * (y1 - y0))) * sc
            if v > best_v: best, best_v = name, v
        return best if best_v > 0.05 else None
    except Exception as e:
        print("YOLO error:", e); return None

def yolo_draw(rgb, found):
    """Draw YOLO boxes + names on a copy of an RGB photo."""
    im = rgb.copy()
    for name, sc, (x0, y0, x1, y1) in found:
        cv2.rectangle(im, (x0, y0), (x1, y1), (34, 197, 94), 2)
        label = "%s %d%%" % (name, sc * 100)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(im, (x0, max(0, y0 - th - 6)), (x0 + tw + 6, max(th + 6, y0)), (34, 197, 94), -1)
        cv2.putText(im, label, (x0 + 3, max(th + 2, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return im

def yolo_live_loop():
    """While 'YOLO live' is on (and no round is running), name what the shelf camera sees (+ taught products)."""
    while True:
        if not (yolo["live"] and yolo["ok"]) or state["task"] is not None or frames["pi"] is None:
            yolo["boxes"] = []; yolo["product"] = None; time.sleep(0.3); continue
        try:
            img = cv2.imdecode(np.frombuffer(frames["pi"], np.uint8), cv2.IMREAD_COLOR)
            yolo["boxes"] = yolo_detect(img, bgr=True); yolo["t"] = time.time()
            yolo["product"] = product_match(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))[0]
        except Exception as e:
            print("YOLO live error:", e); time.sleep(1)
        time.sleep(0.1)

# ---------- Taught products: recognise specific items (Monster can, Nescafe jar...) ----------
# Each product is taught with 2-3 photos. The robot finds small "feature points" (corners of letters, logo
# edges) with ORB and checks how many of them match a taught photo in the same layout (homography + RANSAC).
products = {"refs": [], "lock": threading.Lock()}

def _gray(img, max_side=480, min_side=320):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = g.shape[:2]; k = 1.0
    if max(h, w) > max_side: k = max_side / float(max(h, w))
    elif min(h, w) < min_side: k = min(3.0, min_side / float(max(1, min(h, w))))
    return cv2.resize(g, (int(w * k), int(h * k))) if k != 1.0 else g

def _orb():
    return cv2.ORB_create(nfeatures=1200)

def products_load():
    os.makedirs(PRODUCTS_DIR, exist_ok=True)
    refs = []
    for f in sorted(glob.glob(os.path.join(PRODUCTS_DIR, "*.jpg")) + glob.glob(os.path.join(PRODUCTS_DIR, "*.png"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        name = stem.rsplit("_", 1)[0] if stem.rsplit("_", 1)[-1].isdigit() else stem
        try:
            kp, des = _orb().detectAndCompute(_gray(np.array(Image.open(f).convert("RGB"))), None)
            if des is not None and len(kp) >= 15: refs.append((name.replace("-", " "), kp, des))
        except Exception as e:
            print("product photo error:", f, e)
    with products["lock"]: products["refs"] = refs

def product_counts():
    c = {}
    for name, _, _ in products["refs"]: c[name] = c.get(name, 0) + 1
    return c

def product_match(img, box=None):
    """Which taught product is in this photo (or around this box)? Returns (name, points) or (None, 0)."""
    refs = products["refs"]
    if not refs: return None, 0
    try:
        if box is not None:
            x0, y0, x1, y1 = box; h, w = img.shape[:2]
            mx, my = max(50, (x1 - x0) // 2), max(50, (y1 - y0) // 2)
            img = img[max(0, y0 - my):min(h, y1 + my), max(0, x0 - mx):min(w, x1 + mx)]
        kp, des = _orb().detectAndCompute(_gray(img), None)
        if des is None or len(kp) < 10: return None, 0
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        best, best_n = None, 0
        for name, rkp, rdes in refs:
            good = [m for m, n in (p for p in bf.knnMatch(rdes, des, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) < 8: continue
            src = np.float32([rkp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
            n_in = int(mask.sum()) if mask is not None else 0
            if n_in > best_n: best, best_n = name, n_in
        return (best, best_n) if best_n >= PRODUCT_MIN_MATCH else (None, best_n)
    except Exception as e:
        print("product match error:", e); return None, 0

def identify(img, box=None):
    """Best name for the item: a taught product first, else YOLO's everyday name, else None."""
    name, _ = product_match(img, box)
    return name or yolo_name(img, box)

def teach_product(name):
    name = "".join(ch for ch in name.strip().lower() if ch.isalnum() or ch in " -")[:40].strip().replace(" ", "-")
    if not name: return False, "Type the product name first"
    if not shelf_cam_ok(): return False, "Shelf camera not available"
    im = snap()
    crop = im[60:420, 140:500]                       # the middle of the picture (the dashed box on the live view)
    kp, des = _orb().detectAndCompute(_gray(crop), None)
    if des is None or len(kp) < 40:
        return False, "Not enough detail in the box: move the product closer, label facing the camera"
    os.makedirs(PRODUCTS_DIR, exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(PRODUCTS_DIR, "%s_%d.jpg" % (name, n))): n += 1
    Image.fromarray(crop).save(os.path.join(PRODUCTS_DIR, "%s_%d.jpg" % (name, n)), quality=92)
    products_load()
    return True, "Saved photo %d of '%s' (%d detail points). 2-3 photos from slightly different angles work best." % (n, name.replace("-", " "), len(kp))

def forget_products():
    for f in glob.glob(os.path.join(PRODUCTS_DIR, "*")): os.remove(f)
    products_load()

def obstacle_card(caption):
    """Photo of the obstacle (front camera), with YOLO's names on it."""
    im = np.array(obstacle_photo())
    found = yolo_detect(im) if yolo["ok"] else []
    if found:
        im = yolo_draw(im, found); caption += " · looks like: " + ", ".join(sorted(set(f[0] for f in found)))
    add_card("obstacles", Image.fromarray(im), caption, 480)

# ---------- LiDAR map: a simple SLAM ----------
# Pose (x, y in mm, th in degrees clockwise, 0 = the direction the robot faced at the start) comes from the wheel
# encoders (distance) and the IMU (turning). Each LiDAR scan is first matched against the map built so far
# (a small search of position +-10 cm and angle +-4 deg, scored on a blurred copy of the map); the best match
# corrects the pose, then the scan is added to the map. No loop closure: it is made for short aisle routes.
slam = {"on": False, "x": 0.0, "y": 0.0, "th": 0.0, "hits": np.zeros((MAP_SIZE, MAP_SIZE), np.float32),
        "path": [], "marks": [], "scans": 0, "fixes": 0, "photo_pose": {}}
slam_lock = threading.Lock()

def map_reset(on=False):
    with slam_lock:
        slam.update(x=0.0, y=0.0, th=0.0, path=[(0.0, 0.0)], marks=[], scans=0, fixes=0, photo_pose={}, on=on)
        slam["hits"][:] = 0

def _cells(wx, wy):
    c = (wx / MAP_CELL_MM + MAP_SIZE / 2).astype(np.int32)
    r = (MAP_SIZE / 2 - wy / MAP_CELL_MM).astype(np.int32)
    return r, c

def _scan_robot_frame():
    pts = [(b, d) for b, d in lidar_points(max_age=0.15) if 150 < d < 6000]
    if len(pts) < 30: return None, None
    a = np.radians(np.array([b for b, _ in pts], np.float32)); d = np.array([d for _, d in pts], np.float32)
    return d * np.sin(a), d * np.cos(a)                 # x = to the robot's right, y = ahead

def _match(xr, yr, x, y, th):
    """Best pose near (x, y, th) for this scan, scored on the blurred map."""
    L = cv2.GaussianBlur(np.minimum(slam["hits"], 4.0), (0, 0), 1.2)
    steps = np.arange(-100, 101, 25, dtype=np.float32)                  # +-10 cm in 2.5 cm steps
    ox, oy = [g.reshape(-1, 1) for g in np.meshgrid(steps, steps)]
    best = (-1.0, x, y, th); base = None
    for dth in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        t = np.radians(th + dth); c, s_ = np.cos(t), np.sin(t)
        wx = x + ox + (xr * c + yr * s_)[None, :]; wy = y + oy + (-xr * s_ + yr * c)[None, :]
        r, cc = _cells(wx, wy)
        ok = (r >= 0) & (r < MAP_SIZE) & (cc >= 0) & (cc < MAP_SIZE)
        score = np.where(ok, L[np.clip(r, 0, MAP_SIZE - 1), np.clip(cc, 0, MAP_SIZE - 1)], 0).sum(axis=1)
        if dth == 0: base = float(score[len(score) // 2])
        i = int(np.argmax(score))
        if score[i] > best[0]: best = (float(score[i]), x + float(ox[i, 0]), y + float(oy[i, 0]), th + dth)
    return best, base

def map_loop():
    last_e = last_h = None; t_last = time.time()
    wd = getattr(gpg, "WHEEL_DIAMETER", 66.5); wb = getattr(gpg, "WHEEL_BASE_WIDTH", 117)
    while True:
        time.sleep(0.2)
        if not slam["on"]:
            last_e = None; continue
        try: e = _enc()
        except Exception: continue
        h = heading[0]; now = time.time()
        if last_e is None:
            last_e, last_h, t_last = e, h, now; continue
        dl, dr = e[0] - last_e[0], e[1] - last_e[1]
        ds = (dl + dr) / 2.0 / 360.0 * gpg.WHEEL_CIRCUMFERENCE              # mm forward
        if imu is not None: dth = (h - last_h) * (right_sign[0] or 1)       # degrees, + = turned right
        else: dth = (dl - dr) / 2.0 * wd / wb
        rate = abs(dth) / max(0.05, now - t_last)
        last_e, last_h, t_last = e, h, now
        with slam_lock:
            tm = np.radians(slam["th"] + dth / 2)
            slam["x"] += ds * np.sin(tm); slam["y"] += ds * np.cos(tm); slam["th"] += dth
            px, py = slam["path"][-1] if slam["path"] else (0, 0)
            if np.hypot(slam["x"] - px, slam["y"] - py) > 30: slam["path"].append((slam["x"], slam["y"]))
        if not lidar["ok"] or rate > 25: continue                           # turning fast: scan would be smeared
        xr, yr = _scan_robot_frame()
        if xr is None: continue
        with slam_lock:
            x, y, th = slam["x"], slam["y"], slam["th"]
            if MAP_MATCH and slam["scans"] >= 3:
                (sc, bx, by, bth), base = _match(xr, yr, x, y, th)
                if base is not None and sc > base * 1.05 + 1:
                    x, y, th = bx, by, bth; slam["fixes"] += 1
                    slam["x"], slam["y"], slam["th"] = x, y, th
            t = np.radians(th); c, s_ = np.cos(t), np.sin(t)
            r, cc = _cells(x + xr * c + yr * s_, y - xr * s_ + yr * c)
            ok = (r >= 0) & (r < MAP_SIZE) & (cc >= 0) & (cc < MAP_SIZE)
            np.add.at(slam["hits"], (r[ok], cc[ok]), 1.0)
            np.minimum(slam["hits"], 50, out=slam["hits"])
            slam["scans"] += 1

def map_pose():
    with slam_lock: return (slam["x"], slam["y"], slam["th"]) if slam["on"] else None

def map_mark(pose, side, kind, num, dist_mm=None):
    """Put a numbered marker on the shelf beside the robot's pose at a photo point (side = left / right)."""
    if pose is None: return
    if dist_mm is None: dist_mm = AISLE_GAP_CM * 5          # shelves sit halfway between two aisle lines
    x, y, th = pose; t = np.radians(th); rx, ry = np.cos(t), -np.sin(t)    # the robot's right, in map axes
    k = 1 if side.startswith("right") else -1
    with slam_lock: slam["marks"].append((x + k * dist_mm * rx, y + k * dist_mm * ry, kind, num))

MARK_COLORS = {"EMPTY - RESTOCK": (68, 68, 239), "NEW OBJECT": (255, 140, 79), "MOVED": (21, 204, 250)}   # BGR

def map_png():
    with slam_lock:
        H = slam["hits"].copy(); path = list(slam["path"]); marks = list(slam["marks"])
        pose = (slam["x"], slam["y"], slam["th"])
    occ = H >= 2
    rr, cc = np.nonzero(occ)
    pr, pc = _cells(np.array([p[0] for p in path] + [pose[0]], np.float32), np.array([p[1] for p in path] + [pose[1]], np.float32))
    allr = np.concatenate([rr, pr]); allc = np.concatenate([cc, pc])
    half = int(1500 / MAP_CELL_MM)                                      # always show at least 3 m x 3 m
    r0 = max(0, min(int(allr.min()), MAP_SIZE // 2 - half) - 6); r1 = min(MAP_SIZE, max(int(allr.max()), MAP_SIZE // 2 + half) + 6)
    c0 = max(0, min(int(allc.min()), MAP_SIZE // 2 - half) - 6); c1 = min(MAP_SIZE, max(int(allc.max()), MAP_SIZE // 2 + half) + 6)
    k = max(1, int(620 / max(r1 - r0, c1 - c0)))
    img = np.full(((r1 - r0) * k, (c1 - c0) * k, 3), (20, 14, 9), np.uint8)
    for m in range(-20, 21):                                            # 1 m grid
        g = int((MAP_SIZE / 2 + m * 1000 / MAP_CELL_MM - c0) * k)
        if 0 <= g < img.shape[1]: img[:, g] = (48, 38, 30)
        g = int((MAP_SIZE / 2 - m * 1000 / MAP_CELL_MM - r0) * k)
        if 0 <= g < img.shape[0]: img[g, :] = (48, 38, 30)
    sub = occ[r0:r1, c0:c1]
    big = np.kron(sub.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    img[big] = (235, 236, 232)
    P = [(int((c - c0 + 0.5) * k), int((r - r0 + 0.5) * k)) for r, c in zip(pr, pc)]
    for a, b in zip(P[:-1], P[1:]): cv2.line(img, a, b, (255, 140, 79), 2, cv2.LINE_AA)
    if P: cv2.circle(img, P[0], 6, (120, 200, 90), -1, cv2.LINE_AA)        # start (green)
    for mx, my, kind, num in marks:
        mr, mc = _cells(np.array([mx], np.float32), np.array([my], np.float32))
        q = (int((mc[0] - c0 + 0.5) * k), int((mr[0] - r0 + 0.5) * k))
        cv2.circle(img, q, 11, MARK_COLORS.get(kind, (68, 68, 239)), -1, cv2.LINE_AA)
        cv2.putText(img, str(num), (q[0] - 6, q[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (10, 10, 10), 1, cv2.LINE_AA)
    if P:                                                               # robot: triangle pointing where it faces
        cx, cy = P[-1]; t = np.radians(pose[2])
        f = (np.sin(t), -np.cos(t)); rgt = (np.cos(t), np.sin(t))
        tri = np.array([[cx + 14 * f[0], cy + 14 * f[1]], [cx - 8 * f[0] + 8 * rgt[0], cy - 8 * f[1] + 8 * rgt[1]],
                        [cx - 8 * f[0] - 8 * rgt[0], cy - 8 * f[1] - 8 * rgt[1]]], np.int32)
        cv2.fillPoly(img, [tri], (255, 140, 79), cv2.LINE_AA)
    return cv2.imencode(".png", img)[1].tobytes()

def map_start():
    if not lidar["ok"]: return "LiDAR not connected: " + (lidar["err"] or "no data")
    if imu is not None and right_sign[0] is None:
        set_status("Calibrating turns for the map...")
        turn(20); turn(-20)
    map_reset(on=True)
    return "Mapping on. Drive the robot (manual buttons or a round); the map builds as it moves."

# ---------- State shown on the website ----------
state_lock = threading.Lock()
state = {"status": "Ready. Keep the robot still for 2 s while the IMU calibrates.", "kind": "idle", "task": None}
reports = {"todo": [], "missing": [], "shelves": [], "obstacles": [], "inspections": 0, "last": None, "version": 0}
_img_n = [0]

def set_status(text, kind="running"):
    with state_lock:
        state["status"] = text; state["kind"] = kind

def add_card(kind, im, caption, w):
    with state_lock:
        _img_n[0] += 1
        name = "r%05d_%d.jpg" % (_img_n[0], int(time.time()))
    if im.width > w: im = im.resize((w, int(im.height * w / im.width)))
    im.convert("RGB").save(os.path.join(REPORT_DIR, name), quality=85)
    with state_lock:
        reports[kind].insert(0, {"url": "/runs/report/" + name, "caption": caption})
        reports["version"] += 1

def add_todo(what, action, item=None):
    with state_lock:
        reports["todo"].append({"what": what, "action": action, "item": item, "time": time.strftime("%H:%M:%S")})
        reports["version"] += 1

def clear_reports():
    with state_lock:
        for k in ("todo", "missing", "shelves", "obstacles"): reports[k] = []
        reports["inspections"] = 0; reports["last"] = None; reports["version"] += 1

# ---------- Change detection ----------
B = 8

def _blocks(gray):
    h, w = gray.shape
    return gray[:h//B*B, :w//B*B].reshape(h//B, B, w//B, B).mean(axis=(1, 3))

def _regions(mask):
    seen = np.zeros_like(mask, bool); boxes = []
    for r, c in zip(*np.nonzero(mask)):
        if seen[r, c]: continue
        stack = [(r, c)]; seen[r, c] = True; pts = []
        while stack:
            y, x = stack.pop(); pts.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
        if len(pts) >= MIN_CHANGE_BLOCKS:
            ys, xs = zip(*pts); boxes.append([min(xs), min(ys), max(xs)+1, max(ys)+1])
    return boxes

def merge(boxes, gap=2):
    boxes = [b[:] for b in boxes]; changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i+1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0]-gap <= b[2] and b[0]-gap <= a[2] and a[1]-gap <= b[3] and b[1]-gap <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(j); changed = True; break
            if changed: break
    return boxes

def _busy(img):
    f = img.astype(float)
    mx, mn = f.max(axis=2), f.min(axis=2)
    sat = ((mx - mn) / (mx + 1)).mean()
    return sat > 0.25 or f.mean(axis=2).std() > 30

def _detail(img):
    """How much print / edges there is in a patch (a product has lots, a bare shelf has little)."""
    g = img.astype(float).mean(axis=2)
    return (np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()) / 2.0

def _stands_out(img, box, pad=16):
    """How much a patch stands out from the shelf right around it (a product does, a bare shelf does not)."""
    x0, y0, x1, y1 = box; h, w = img.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    big = img[Y0:Y1, X0:X1].astype(float)
    ring = np.ones(big.shape[:2], bool); ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    if ring.sum() < 50 or x1 <= x0 or y1 <= y0: return 0.0
    inner = img[y0:y1, x0:x1].astype(float).reshape(-1, 3); outer = big[ring]
    return float(np.abs(inner.mean(0) - outer.mean(0)).sum() + abs(inner.std() - outer.std()) + abs(_detail(img[y0:y1, x0:x1]) - _detail(big)))

STATS = {}

def _best_shift(g1, g2, m=6):
    H, Wd = g1.shape; best = (1e9, 0, 0)
    for sy in range(-m, m + 1):
        for sx in range(-m, m + 1):
            a = g1[max(0, sy):H + min(0, sy), max(0, sx):Wd + min(0, sx)]
            b = g2[max(0, -sy):H + min(0, -sy), max(0, -sx):Wd + min(0, -sx)]
            e = np.abs(a - b).mean()
            if e < best[0]: best = (e, sy, sx)
    return best[1], best[2]

def _blur(g):
    p = np.pad(g, 1, mode="edge")
    return sum(p[dy:dy + g.shape[0], dx:dx + g.shape[1]] for dy in range(3) for dx in range(3)) / 9.0

def compare(before, after):
    g1 = _blocks(before.mean(axis=2)); g2 = _blocks(after.mean(axis=2))
    g1 = g1 / (np.median(g1) + 1); g2 = g2 / (np.median(g2) + 1)
    sy, sx = _best_shift(g1, g2)
    H, Wd = g1.shape
    g1s = np.full(g2.shape, np.nan)
    g1s[max(0, -sy):H + min(0, -sy), max(0, -sx):Wd + min(0, -sx)] = \
        g1[max(0, sy):H + min(0, sy), max(0, sx):Wd + min(0, sx)]
    g1s = np.where(np.isnan(g1s), g2, g1s)
    b1, b2 = _blur(g1s), _blur(g2)
    diff = np.full(g2.shape, np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            diff = np.minimum(diff, np.abs(np.roll(np.roll(b1, dy, 0), dx, 1) - b2))
    mask = diff > DIFF_THRESHOLD
    found = []
    h, w = before.shape[:2]
    for x0, y0, x1, y1 in merge(_regions(mask)):
        X0, Y0, X1, Y1 = x0*B, y0*B, x1*B, y1*B
        bx0, by0 = max(0, X0 + sx*B), max(0, Y0 + sy*B)
        bx1, by1 = min(w, X1 + sx*B), min(h, Y1 + sy*B)
        if bx1 - bx0 < B or by1 - by0 < B: continue
        STATS["regions"] = STATS.get("regions", 0) + 1
        if (X1 - X0) * (Y1 - Y0) > MAX_CHANGE_FRAC * h * w:
            STATS["too_big"] = STATS.get("too_big", 0) + 1; continue
        pb, pa = before[by0:by1, bx0:bx1], after[Y0:Y1, X0:X1]
        dw, dn = _stands_out(before, (bx0, by0, bx1, by1)), _stands_out(after, (X0, Y0, X1, Y1))
        if dw > EMPTY_RATIO * dn + 5:                    # stood out from the shelf before, blends in now: item gone
            label, col = "EMPTY - RESTOCK", (220, 30, 30)
        elif dn > EMPTY_RATIO * dw + 5:
            STATS["new"] = STATS.get("new", 0) + 1
            if not REPORT_NEW: continue
            label, col = "NEW OBJECT", (30, 80, 210)
        elif _busy(pb) and _busy(pa):
            STATS["moved"] = STATS.get("moved", 0) + 1
            if not REPORT_MOVED: continue
            label, col = "MOVED", (230, 190, 0)
        else:
            STATS["unclear"] = STATS.get("unclear", 0) + 1; continue
        found.append((label, col, (X0, Y0, X1, Y1), (bx0, by0, bx1, by1)))
    return found

def draw(img, found):
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    for label, col, (x0, y0, x1, y1), _ in found:
        d.rectangle([x0, y0, x1, y1], outline=col, width=4)
        d.rectangle([x0, max(0, y0-16), x0 + 8*len(label), y0], fill=col)
        d.text((x0+3, max(0, y0-15)), label, fill=(255, 255, 255))
    return im

ACTION = {"EMPTY - RESTOCK": "restock", "NEW OBJECT": "remove item", "MOVED": "put back in place"}

# ---------- IMU heading ----------
def imu_loop():
    if imu is None: return
    time.sleep(0.5)
    samples = []
    for _ in range(50):
        try: samples.append(read_gyro())
        except Exception: pass
        time.sleep(0.02)
    bias = sum(samples) / len(samples) if samples else 0.0
    t = time.time()
    while True:
        try:
            g = read_gyro() - bias
            now = time.time(); heading[0] += g * (now - t); t = now
        except Exception:
            t = time.time()
        time.sleep(0.02)

# ---------- Turning and driving ----------
right_sign = [None]

def _enc():
    return (gpg.get_motor_encoder(gpg.MOTOR_LEFT), gpg.get_motor_encoder(gpg.MOTOR_RIGHT))

def turn(deg):
    """Turn in place. Positive = right. Stops on the IMU; falls back to the wheel encoders."""
    d = 1 if deg > 0 else -1
    target = abs(deg)
    wd = getattr(gpg, "WHEEL_DIAMETER", 66.5); wb = getattr(gpg, "WHEEL_BASE_WIDTH", 117)
    h0 = heading[0]; e0 = _enc(); t0 = time.time(); imu_ok = imu is not None
    gpg.set_motor_dps(gpg.MOTOR_LEFT, d * TURN_DPS); gpg.set_motor_dps(gpg.MOTOR_RIGHT, -d * TURN_DPS)
    try:
        while not stop_flag.is_set() and time.time() - t0 < 6:
            e = _enc()
            enc_deg = (abs(e[0] - e0[0]) + abs(e[1] - e0[1])) / 2.0 * wd / wb
            ch = abs(heading[0] - h0)
            if imu_ok and enc_deg > 30 and ch < 10: imu_ok = False
            if imu_ok and ch >= target - TURN_EARLY: break
            if not imu_ok and enc_deg >= target - TURN_EARLY: break
            if enc_deg >= target + 30: break
            time.sleep(0.01)
    finally:
        gpg.stop()
    time.sleep(0.3)
    change = heading[0] - h0
    if imu is not None and abs(change) > 8:
        right_sign[0] = (1 if change > 0 else -1) * d
    return abs(change)

def steer(base, h_start):
    c = 0
    if imu is not None and right_sign[0] is not None:
        drift_right = (heading[0] - h_start) * right_sign[0]
        c = max(-60, min(60, KP * drift_right))
    gpg.set_motor_dps(gpg.MOTOR_LEFT, base - c); gpg.set_motor_dps(gpg.MOTOR_RIGHT, base + c)

def drive_until_obstacle(stop_mm=STOP_MM, max_s=15):
    t0 = time.time(); h_start = heading[0]
    steer(DRIVE_DPS, h_start); misses = 0
    try:
        while not stop_flag.is_set() and time.time() - t0 < max_s:
            steer(DRIVE_DPS, h_start)
            d = read_front()
            if d < 0:
                misses += 1
                if misses >= 5: return "Stopped: distance sensor not answering"
                continue
            misses = 0
            if 0 < d <= stop_mm:
                return "Stopped at %d mm from obstacle" % d
            time.sleep(0.05)
        return "Stopped by STOP button" if stop_flag.is_set() else "Time limit reached"
    finally:
        gpg.stop()

def drive_safe(cm, stop_mm=STOP_MM, max_s=20):
    start = _enc()
    t0 = time.time(); h_start = heading[0]; steer(DRIVE_DPS, h_start); misses = 0
    try:
        while True:
            if stop_flag.is_set(): return "stopped"
            steer(DRIVE_DPS, h_start)
            d = read_front()
            if d < 0:
                misses += 1
                if misses >= 5: return "distance sensor not answering"
            else:
                misses = 0
            if 0 < d <= stop_mm: return "blocked"
            e = _enc()
            deg = (abs(e[0] - start[0]) + abs(e[1] - start[1])) / 2.0
            if deg / 360.0 * gpg.WHEEL_CIRCUMFERENCE / 10.0 >= cm: return "ok"
            if time.time() - t0 > max_s: return "timeout"
            time.sleep(0.02)
    finally:
        gpg.stop()

def around_obstacle():
    h0 = heading[0]
    plan = [("turn", 90), ("drive", SIDE_CM), ("turn", -90), ("drive", PASS_CM),
            ("turn", -90), ("drive", SIDE_CM), ("turn", 90), ("drive", AFTER_CM)]
    for i, (kind, val) in enumerate(plan, 1):
        if stop_flag.is_set(): return "Stopped by STOP button"
        set_status("Going around the obstacle: step %d of %d" % (i, len(plan)))
        if kind == "turn":
            turn(val)
        else:
            r = drive_safe(val)
            if r != "ok": return "Stopped at step %d: %s" % (i, "path blocked" if r == "blocked" else r)
    extra = (" (IMU heading change %.1f°)" % (heading[0] - h0)) if imu is not None else ""
    return "Went around the obstacle and back on the line" + extra

def go_around():
    msg = drive_until_obstacle()
    if stop_flag.is_set(): return "Stopped by STOP button"
    if not msg.startswith("Stopped at"): return msg + " (no obstacle found)"
    obstacle_card("%s · obstacle at %s" % (time.strftime("%H:%M:%S"), msg.split("at ")[1]))
    return around_obstacle()

def file_results(before, after, where):
    """Compare one photo with its baseline photo and put the results in the report tabs."""
    found = compare(before, after)
    stamp = time.strftime("%H:%M:%S")
    if found:
        add_card("shelves", draw(after, found), "%s · %d change(s) · %s" % (where, len(found), stamp), 640)
    for label_, _, _, (bx0, by0, bx1, by1) in found:
        item = identify(before if label_ == "EMPTY - RESTOCK" else after, (bx0, by0, bx1, by1))
        if label_ == "EMPTY - RESTOCK":                # show what USED to be there
            add_card("missing", Image.fromarray(before[by0:by1, bx0:bx1]), "%s · missing%s" % (where, (": " + item) if item else ""), 320)
        add_todo("%s · %s" % (label_.split(" -")[0].title(), where), ACTION[label_], item)
    return found

# ---------- Snake route: baseline round and inspection round ----------
import queue

def _cm(start):
    e = _enc()
    return (abs(e[0] - start[0]) + abs(e[1] - start[1])) / 2.0 / 360.0 * gpg.WHEEL_CIRCUMFERENCE / 10.0

def sides_for_pass(k):
    """Which side(s) of the robot have a shelf on pass k (1 = first pass)."""
    if OUTER_SHELVES: return ["left", "right"]
    east, west = k < PASSES, k > 1                    # shelf on the 'turning' side / on the side we came from
    near, far = ("right", "left") if FIRST_UTURN == "right" else ("left", "right")
    if k % 2 == 1: sides = ([near] if east else []) + ([far] if west else [])
    else:          sides = ([far] if east else []) + ([near] if west else [])
    return sides

def photo_path(kind, k, n, side):
    return os.path.join(SAVE, "%s_p%d_%02d_%s.jpg" % ("base" if kind == "baseline" else "insp", k, n, side))

def has_baseline():
    return os.path.exists(os.path.join(SAVE, "baseline_info.json"))

def scan_poses(sides, n):
    """Camera poses at photo point n. With SCAN_LOOP the camera goes round: left -> left-high -> right-high -> right,
    and the next point goes back the other way, so it keeps circling while the robot drives."""
    poses = []
    for label, p_ang, t_ang in (("left", PAN_LEFT, TILT_FORWARD), ("left-high", PAN_LEFT, TILT_HIGH),
                                ("right-high", PAN_RIGHT, TILT_HIGH), ("right", PAN_RIGHT, TILT_FORWARD)):
        if label.split("-")[0] in sides and (SCAN_LOOP or not label.endswith("high")):
            poses.append((label, p_ang, t_ang))   # high poses: the camera passes through them (photo only if PHOTO_HIGH)
    return poses if n % 2 == 0 else poses[::-1]

def photo_worker(kind, q):
    """Takes the photos while the robot keeps driving."""
    while True:
        job = q.get()
        if job is None: q.task_done(); return
        k, n, sides = job
        try:
            for label, p_ang, t_ang in scan_poses(sides, n):
                move_servo("tilt", to=t_ang); move_servo("pan", to=p_ang)
                if label.endswith("high") and not PHOTO_HIGH: continue
                time.sleep(PAN_SETTLE_S)
                Image.fromarray(snap()).save(photo_path(kind, k, n, label))
        except Exception as e:
            print("photo error:", e)
        q.task_done()

def drive_pass(k, kind, q):
    """Drive one aisle slowly and straight; queue a photo point every PHOTO_EVERY_CM."""
    sides = sides_for_pass(k)
    start = _enc(); h_start = heading[0]; n = 0; misses = 0
    steer(SLOW_DPS, h_start)
    try:
        while True:
            if stop_flag.is_set(): return "stopped"
            done = _cm(start)
            if sides and n * PHOTO_EVERY_CM <= AISLE_CM and done >= n * PHOTO_EVERY_CM:
                if STOP_AND_SHOOT:
                    gpg.stop(); time.sleep(0.4)           # stand still: sharp photos, taken at the exact spot
                p = map_pose()
                if p is not None: slam["photo_pose"][(k, n)] = p
                q.put((k, n, sides)); n += 1
                if STOP_AND_SHOOT:
                    set_status("%s round: aisle %d, %d cm: taking photos" % (kind.title(), k, (n - 1) * PHOTO_EVERY_CM))
                    q.join()                              # wait until this spot's photos are done
                    if stop_flag.is_set(): return "stopped"
                    steer(SLOW_DPS, h_start)
            if done >= AISLE_CM: return "ok"
            d = read_front()
            if d < 0:
                misses += 1
                if misses >= 5: return "distance sensor not answering"
            else:
                misses = 0
            if 0 < d <= STOP_MM:                       # something in the aisle
                gpg.stop()
                set_status("Aisle %d: something in the way, waiting up to %d s for it to move..." % (k, WAIT_BLOCKED_S))
                t0 = time.time()
                while time.time() - t0 < WAIT_BLOCKED_S and not stop_flag.is_set():
                    d = read_front()
                    if d < 0 or d > STOP_MM + 50: break
                    time.sleep(0.2)
                else:
                    if not stop_flag.is_set():
                        return "blocked at %d cm" % int(done)
                set_status("%s round: aisle %d of %d (path clear again)" % (kind.title(), k, PASSES))
            steer(SLOW_DPS, h_start)
            time.sleep(0.02)
    finally:
        gpg.stop()

def u_turn(k):
    """After pass k: turn 90, drive across to the next aisle, turn 90 again (same way)."""
    right = (k % 2 == 1) == (FIRST_UTURN == "right")
    deg = 90 if right else -90
    turn(deg)
    r = drive_safe(AISLE_GAP_CM, stop_mm=UTURN_STOP_MM)   # the next aisle's shelf is only ~20 cm away at the end
    if r != "ok": return r
    turn(deg)
    return "ok"

def snake_round(kind):
    move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    if not shelf_cam_ok(): return "Shelf camera not available"
    try: cam.exposure_mode = "sports"               # faster shutter: sharper photos while moving
    except Exception: pass
    if imu is not None and right_sign[0] is None:
        set_status("Calibrating turns...")
        turn(20); turn(-20)
    old = glob.glob(os.path.join(SAVE, ("base" if kind == "baseline" else "insp") + "_p*.jpg"))
    for f in old: os.remove(f)
    if kind == "baseline" and os.path.exists(os.path.join(SAVE, "baseline_info.json")):
        os.remove(os.path.join(SAVE, "baseline_info.json"))
    if lidar["ok"]: map_reset(on=True)               # a fresh map of this round (the robot starts on the mark)
    q = queue.Queue(); worker = threading.Thread(target=photo_worker, args=(kind, q), daemon=True); worker.start()
    result = "ok"; note = ""
    try:
        for k in range(1, PASSES + 1):
            set_status("%s round: aisle %d of %d, photographing the %s side" % (kind.title(), k, PASSES, " and ".join(sides_for_pass(k)) or "no"))
            r = drive_pass(k, kind, q)
            q.join()                                   # let the last photos finish
            if r != "ok":
                result = r; break
            if k < PASSES:
                set_status("%s round: U-turn to aisle %d" % (kind.title(), k + 1))
                r = u_turn(k)
                if r != "ok":
                    result = "U-turn after aisle %d: %s" % (k, r); break
    finally:
        q.put(None); worker.join(timeout=10)
        slam["on"] = False                               # keep the map on screen, stop updating it
        move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    if result.startswith("blocked") or result.startswith("U-turn"):
        obstacle_card("%s · aisle %d %s" % (time.strftime("%H:%M:%S"), k, result))
        if kind == "baseline":
            return "Baseline stopped: aisle %d %s. Clear the aisle and run the baseline again." % (k, result)
        add_todo("Obstacle · aisle %d, %s" % (k, result.replace("blocked at ", "")), "clear the aisle")
        note = " · aisle %d blocked, round ended there" % k
    elif result != "ok":
        return "Round stopped: %s" % result
    if kind == "baseline":
        n = len(glob.glob(os.path.join(SAVE, "base_p*.jpg")))
        with open(os.path.join(SAVE, "baseline_info.json"), "w") as f:
            json.dump({"passes": PASSES, "aisle_cm": AISLE_CM, "every_cm": PHOTO_EVERY_CM, "photos": n}, f)
        return "Baseline saved: %d photos along %d aisles. Put the robot back on the start mark, change the shelves, press START." % (n, PASSES)
    return analyze_photos(note)

def analyze_photos(note=""):
    """Compare every inspection photo with its baseline photo and file the reports."""
    # inspection: compare every new photo with its baseline photo
    STATS.clear()
    try:
        with open(os.path.join(SAVE, "baseline_info.json")) as f: every = json.load(f).get("every_cm", PHOTO_EVERY_CM)
    except Exception:
        every = PHOTO_EVERY_CM
    results = []                                       # (aisle, point, side, before, after, found)
    shots = sorted(glob.glob(os.path.join(SAVE, "insp_p*.jpg")))
    for i, path in enumerate(shots, 1):
        set_status("Comparing photos with the baseline: %d of %d" % (i, len(shots)))
        base = path.replace(os.sep + "insp_", os.sep + "base_")
        if not os.path.exists(base): continue
        _, k, n, side = os.path.basename(path)[:-4].split("_")
        before, after = np.array(Image.open(base)), np.array(Image.open(path))
        found = compare(before, after)
        if found: results.append((int(k[1:]), int(n), side, before, after, found))
    # photos overlap, so one changed item shows up in neighbouring photos: group them
    groups = {}                                        # (aisle, side, label) -> list of runs of photo points
    for k, n, side, before, after, found in results:
        for f in found:
            # upper and lower photos of the same side can both see one item: group them as one side
            runs = groups.setdefault((k, side.split("-")[0], f[0]), [])
            entry = (n, before, after, f, side)
            if runs and runs[-1][-1][0] == n:          # same photo point, already counted
                if runs[-1][-1][4].endswith("high") and not side.endswith("high"): runs[-1][-1] = entry
            elif runs and n - runs[-1][-1][0] <= 1: runs[-1].append(entry)
            else: runs.append([entry])
    total = {"EMPTY - RESTOCK": 0, "NEW OBJECT": 0, "MOVED": 0}
    for (k, side, label_), runs in sorted(groups.items()):
        for run in runs:
            if len(run) < MIN_PHOTOS:                   # seen in only one photo: noise, not an item
                STATS["one_photo"] = STATS.get("one_photo", 0) + 1; continue
            n0, n1 = run[0][0] * every, run[-1][0] * every
            upper = all(e[4].endswith("high") for e in run)
            where = "aisle %d, %s, %s%s" % (k, ("%d cm" % n0) if n0 == n1 else ("%d-%d cm" % (n0, n1)), side, " (upper)" if upper else "")
            n, before, after, f, _ = run[len(run) // 2]   # the middle photo shows it best
            set_status("Naming the changes: %s" % where)
            # missing item: YOLO looks at the BASELINE photo (the item is gone now); new/moved: at the new photo
            item = identify(before if label_ == "EMPTY - RESTOCK" else after, f[3])
            named = (" (%s)" % item) if item else ""
            add_card("shelves", draw(after, [f]), "%s · %s%s" % (where, label_.split(" -")[0].lower(), named), 640)
            if label_ == "EMPTY - RESTOCK":
                bx0, by0, bx1, by1 = f[3]
                add_card("missing", Image.fromarray(before[by0:by1, bx0:bx1]), "%s · missing%s" % (where, (": " + item) if item else ""), 320)
            add_todo("%s · %s" % (label_.split(" -")[0].title(), where), ACTION[label_], item)
            map_mark(slam["photo_pose"].get((k, n)), side, label_, len(reports["todo"]))
            total[label_] += 1
    msg = "Inspection done: %d missing, %d new, %d moved" % (total["EMPTY - RESTOCK"], total["NEW OBJECT"], total["MOVED"])
    print("Inspection details:", len(shots), "photos,", dict(STATS))
    if "re-checked" in note:
        note += " · details: %d photos, %d raw changes, %d too big, %d 'new' ignored, %d 'moved' ignored, %d unclear, %d one-photo only" % (
            len(shots), STATS.get("regions", 0), STATS.get("too_big", 0), STATS.get("new", 0), STATS.get("moved", 0),
            STATS.get("unclear", 0), STATS.get("one_photo", 0))
    with state_lock:
        reports["inspections"] += 1; reports["last"] = msg + note + " · " + time.strftime("%H:%M:%S"); reports["version"] += 1
    return msg + note

def recheck():
    """Run the comparison again on the photos of the last inspection (no driving)."""
    if not has_baseline(): return "No baseline yet."
    if not glob.glob(os.path.join(SAVE, "insp_p*.jpg")): return "No inspection photos yet: press START INSPECTION first."
    clear_reports()
    return analyze_photos(" (re-checked, no driving)")

def baseline_round():
    return snake_round("baseline")

def inspect_round():
    if not has_baseline():
        return "No baseline yet: press BASELINE ROUND first (with the shelves full and correct)."
    return snake_round("inspect")

def fwd10():
    r = drive_safe(10)
    return "Moved forward 10 cm" if r == "ok" else "Forward stopped: %s" % r

def back10():
    gpg.drive_cm(-10); return "Moved back 10 cm"

def yolo_test():
    if not yolo["ok"]: return "YOLO not available: " + yolo["err"]
    im = snap(); t = time.time(); found = yolo_detect(im); sec = time.time() - t
    prod, pts = product_match(im)
    ptxt = (" · product: %s (%d points)" % (prod, pts)) if prod else ""
    add_card("shelves", Image.fromarray(yolo_draw(im, found)), "YOLO test · %s · %.1f s%s" % (
        ", ".join("%s %d%%" % (n, s * 100) for n, s, _ in found) or "nothing found", sec, ptxt), 640)
    return "YOLO found: %s (%.1f s)%s. Photo is in the Shelves tab." % (", ".join(f[0] for f in found) or "nothing", sec, ptxt)

def turn_test():
    return "Asked for 90°, IMU measured %.1f°" % turn(90)

TASKS = {
    "baseline": (baseline_round, "Baseline round"),
    "inspect": (inspect_round, "Inspection"),
    "drive_obstacle": (drive_until_obstacle, "Driving to obstacle"),
    "go_around": (go_around, "Going around obstacle"),
    "fwd": (fwd10, "Moving forward"),
    "back": (back10, "Moving back"),
    "left": (lambda: "Turned left %.0f°" % turn(-15), "Turning left"),
    "right": (lambda: "Turned right %.0f°" % turn(15), "Turning right"),
    "turn90": (turn_test, "Turn 90° test"),
    "yolo": (yolo_test, "YOLO is looking"),
    "map_start": (map_start, "Starting the map"),
    "recheck": (recheck, "Re-checking the last inspection photos"),
}

def start_task(name):
    if name not in TASKS: return False, "unknown action"
    if not busy_lock.acquire(blocking=False): return False, "busy"
    fn, label = TASKS[name]
    def work():
        try:
            stop_flag.clear()
            with state_lock: state["task"] = name
            set_status(label + "...", "running")
            msg = fn()
            kind = "warn" if stop_flag.is_set() else ("error" if ("not answering" in msg or "No baseline" in msg) else "ok")
            set_status(msg, kind)
        except Exception as e:
            gpg.stop(); set_status("Error: %s" % e, "error")
        finally:
            with state_lock: state["task"] = None
            busy_lock.release()
    threading.Thread(target=work, daemon=True).start()
    return True, "started"

def stop_all():
    stop_flag.set(); gpg.stop()
    set_status("STOPPED", "warn")

# ---------- Live readings ----------
live = {"distance": None, "battery": None}
def sensor_loop():
    while True:
        d = read_dist()
        live["distance"] = d if d >= 0 else None
        try: live["battery"] = round(gpg.volt(), 2)
        except Exception: pass
        time.sleep(0.3)

def snapshot():
    with state_lock:
        return {
            "status": state["status"], "kind": state["kind"], "task": state["task"],
            "busy": state["task"] is not None,
            "distance": live["distance"], "battery": live["battery"],
            "heading": round(heading[0], 1) if imu is not None else None,
            "imu": imu is not None, "front_cam": (cam is not None) if SWAP_CAMERAS else (usb is not None), "pi_cam": shelf_cam_ok(),
            "pan": servo_pos["pan"], "tilt": servo_pos["tilt"], "stop_mm": STOP_MM,
            "has_baseline": has_baseline(),
            "yolo": {"ok": yolo["ok"], "err": yolo["err"], "live": yolo["live"], "which": yolo["which"], "sec": yolo["sec"],
                     "seen": [f[0] for f in yolo["boxes"]] if yolo["live"] else [], "product": yolo["product"]},
            "products": product_counts(),
            "map": {"on": slam["on"], "scans": slam["scans"], "fixes": slam["fixes"], "marks": len(slam["marks"]),
                    "pose": [round(slam["x"] / 10.0), round(slam["y"] / 10.0), round(slam["th"], 1)], "lidar": lidar["ok"]},
            "route": {"passes": PASSES, "aisle_cm": AISLE_CM, "gap_cm": AISLE_GAP_CM, "every_cm": PHOTO_EVERY_CM},
            "reports": reports,
        }

# ---------- Website ----------
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboNova · Shelf Inspector</title>
<style>
:root{--bg:#0d1016;--panel:#151a23;--panel2:#1b212c;--line:#262e3b;--text:#e8ecf3;--muted:#8b95a7;
--accent:#4f8cff;--accent2:#3b6fd8;--ok:#22c55e;--warn:#f59e0b;--bad:#ef4444;--radius:14px}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:1240px;margin:0 auto;padding:18px 20px 40px}
header{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:16px}
.logo{display:flex;align-items:center;gap:10px}
.logo .mark{width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#4f8cff,#7c5cff);display:grid;place-items:center}
.logo h1{font-size:20px;margin:0;letter-spacing:.2px}.logo small{display:block;color:var(--muted);font-size:12px;margin-top:-2px}
.chips{display:flex;gap:10px;margin-left:auto;flex-wrap:wrap}
.chip{background:var(--panel);border:1px solid var(--line);border-radius:999px;padding:7px 14px;display:flex;gap:8px;align-items:baseline;min-width:120px}
.chip span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.6px}
.chip b{font-size:16px;font-variant-numeric:tabular-nums}
.chip.warn b{color:var(--warn)}.chip.bad b{color:var(--bad)}.chip.off b{color:var(--muted)}
.statusbar{display:flex;align-items:center;gap:12px;background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);padding:12px 16px;margin-bottom:14px}
.dot{width:12px;height:12px;border-radius:50%;background:var(--muted);flex:none}
.statusbar.running .dot{background:var(--accent);box-shadow:0 0 0 0 rgba(79,140,255,.6);animation:pulse 1.4s infinite}
.statusbar.ok .dot{background:var(--ok)}.statusbar.warn .dot{background:var(--warn)}.statusbar.error .dot{background:var(--bad)}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(79,140,255,.6)}70%{box-shadow:0 0 0 10px rgba(79,140,255,0)}100%{box-shadow:0 0 0 0 rgba(79,140,255,0)}}
#status{font-weight:600}
.controls{display:grid;grid-template-columns:1fr 1fr 1fr auto;gap:12px;margin-bottom:16px}
button{font:inherit;color:inherit;cursor:pointer;border:none;border-radius:12px}
button:disabled{opacity:.45;cursor:not-allowed}
.big{padding:18px 16px;font-size:17px;font-weight:700;letter-spacing:.3px;display:flex;align-items:center;justify-content:center;gap:10px;transition:transform .05s,filter .15s}
.big:active:not(:disabled){transform:scale(.98)}.big:hover:not(:disabled){filter:brightness(1.1)}
.big small{display:block;font-weight:500;font-size:12px;opacity:.8;letter-spacing:0}
.b-base{background:var(--panel2);border:1px solid #33507f;color:#cfe0ff}
.b-start{background:linear-gradient(135deg,#22c55e,#15a34a);color:#04210f}
.b-stop{background:linear-gradient(135deg,#ef4444,#c81e1e);color:#fff;font-size:20px}
.b-ghost{background:transparent;border:1px solid var(--line);color:var(--muted);padding:0 18px}
.grid2{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;margin-bottom:16px;align-items:start}
.radar{position:relative;aspect-ratio:4/3;background:#07090d;overflow:hidden}
.radar canvas{position:absolute;top:0;left:50%;transform:translateX(-50%);height:100%;width:auto;display:block}
.rinfo{display:flex;justify-content:space-around;padding:8px 10px;font-size:12px;color:var(--muted);border-top:1px solid var(--line)}
.rinfo b{color:var(--text);font-variant-numeric:tabular-nums}
.hdr-r{display:flex;gap:8px;align-items:center}
.teachbox{position:absolute;left:21.9%;top:12.5%;width:56.2%;height:75%;border:2px dashed #facc15;border-radius:6px;pointer-events:none;box-shadow:0 0 0 999px rgba(0,0,0,.25)}
.teachbox[hidden]{display:none}
.mapwrap{display:flex;gap:20px;align-items:flex-start;flex-wrap:wrap}
.mapwrap img{max-width:620px;width:100%;border-radius:10px;border:1px solid var(--line);background:#090e14;image-rendering:pixelated}
.mapside{flex:1;min-width:240px}.maprow{display:flex;gap:8px;flex-wrap:wrap}
.teach{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:10px}
.teach input{flex:1;min-width:150px;background:#0b0f16;border:1px solid var(--line);color:var(--text);border-radius:8px;padding:9px 10px;font:inherit}
.plist{color:var(--muted);font-size:13px;margin-top:8px}
.ybtn{font:inherit;font-size:11px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;padding:3px 9px;border-radius:999px;border:1px solid var(--line);background:transparent;color:var(--muted);cursor:pointer}
.ybtn.on{background:#16a34a;border-color:#16a34a;color:#04130a}.ybtn:disabled{opacity:.4;cursor:default}
.item{display:inline-block;background:#12301d;color:#86efac;border-radius:6px;padding:2px 8px;font-weight:600}
.card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);overflow:hidden}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.8px;color:var(--muted);margin:0;padding:12px 16px;display:flex;justify-content:space-between;align-items:center}
.cam{position:relative;aspect-ratio:4/3;background:#07090d}
.cam img{width:100%;height:100%;object-fit:cover;display:block}
.cam .none{position:absolute;inset:0;display:grid;place-items:center;color:var(--muted);font-size:14px}
.cam .none[hidden]{display:none}
.live{font-size:11px;background:#3a0d12;color:#ff8f8f;border-radius:6px;padding:2px 7px;letter-spacing:.8px}
.tabs{display:flex;gap:4px;padding:0 10px;border-bottom:1px solid var(--line);overflow-x:auto}
.tab{background:none;padding:12px 14px;color:var(--muted);border-radius:0;border-bottom:2px solid transparent;font-weight:600;white-space:nowrap}
.tab.on{color:var(--text);border-bottom-color:var(--accent)}
.count{display:inline-block;min-width:20px;padding:0 6px;margin-left:6px;border-radius:999px;background:var(--panel2);font-size:12px;color:var(--muted)}
.tab.on .count{background:var(--accent);color:#fff}
.pane{padding:16px;min-height:160px}
.banner{border-radius:12px;padding:16px 18px;margin-bottom:14px;display:flex;align-items:center;gap:14px}
.banner .big-word{font-size:26px;font-weight:800}
.banner.yes{background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.4)}.banner.yes .big-word{color:#ff7b7b}
.banner.no{background:rgba(34,197,94,.1);border:1px solid rgba(34,197,94,.35)}.banner.no .big-word{color:#5fe08f}
.banner.none{background:var(--panel2);border:1px solid var(--line)}.banner.none .big-word{color:var(--muted);font-size:18px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px 8px;border-bottom:1px solid var(--line)}
th{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.6px;font-weight:600}
.tag{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:700}
.t-empty{background:rgba(239,68,68,.15);color:#ff8f8f}.t-new{background:rgba(79,140,255,.15);color:#8fb4ff}
.t-moved{background:rgba(245,158,11,.15);color:#ffc966}.t-obst{background:rgba(148,163,184,.15);color:#cbd5e1}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}
.gallery.wide{grid-template-columns:repeat(auto-fill,minmax(320px,1fr))}
.shot{background:var(--panel2);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.shot img{width:100%;display:block;background:#07090d}.shot div{padding:8px 10px;font-size:13px;color:var(--muted)}
.empty{color:var(--muted);text-align:center;padding:36px 10px}
details{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);margin-top:16px}
summary{cursor:pointer;padding:14px 16px;font-weight:700;color:var(--muted);list-style:none}
summary::before{content:"▸ ";}details[open] summary::before{content:"▾ ";}
.manual{padding:0 16px 16px;display:grid;grid-template-columns:1fr 1fr;gap:18px}
.manual h3{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;margin:6px 0 10px}
.btns{display:flex;flex-wrap:wrap;gap:8px}
.sm{background:var(--panel2);border:1px solid var(--line);padding:10px 14px;font-weight:600}
.sm:hover:not(:disabled){border-color:#3a4558}
.foot{color:var(--muted);font-size:12px;margin-top:14px;text-align:center}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-size:11px}
@media (max-width:1100px){.grid2{grid-template-columns:1fr 1fr}}
@media (max-width:860px){.controls{grid-template-columns:1fr 1fr}.grid2,.manual{grid-template-columns:1fr}.chips{margin-left:0}}
</style></head><body><div class="wrap">
<header>
  <div class="logo"><div class="mark"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2"><rect x="4" y="7" width="16" height="11" rx="3"/><circle cx="9" cy="12.5" r="1.6" fill="#fff"/><circle cx="15" cy="12.5" r="1.6" fill="#fff"/><path d="M12 7V4M9 21h6"/></svg></div>
  <div><h1>RoboNova</h1><small>Shelf Inspector · live console</small></div></div>
  <div class="chips">
    <div class="chip" id="c-dist"><span>Distance</span><b id="v-dist">–</b></div>
    <div class="chip" id="c-head"><span>Heading</span><b id="v-head">–</b></div>
    <div class="chip" id="c-batt"><span>Battery</span><b id="v-batt">–</b></div>
  </div>
</header>
<div class="statusbar idle" id="bar"><div class="dot"></div><div id="status">Connecting to the robot…</div></div>
<div class="controls">
  <button class="big b-base" id="btn-base" onclick="act('baseline')"><div>BASELINE ROUND<small>Shelves full and correct</small></div></button>
  <button class="big b-start" id="btn-start" onclick="act('inspect')"><div>START INSPECTION<small>Find what changed</small></div></button>
  <button class="big b-stop" onclick="stopAll()">STOP</button>
  <button class="b-ghost" onclick="post('/api/clear')">Clear reports</button>
</div>
<div class="grid2">
  <div class="card"><h2>Shelf camera · pan-tilt <span class="hdr-r"><button class="ybtn" id="ybtn" onclick="yoloLive()">YOLO off</button><span class="live">LIVE</span></span></h2><div class="cam"><img src="/stream/pi" alt="Shelf camera"><div class="teachbox" id="teachbox" hidden></div><div class="none" id="no-pi" hidden>Pi camera not available</div></div>
    <div class="rinfo" id="yinfo" style="display:block;text-align:center">YOLO: loading…</div></div>
  <div class="card"><h2>Front camera <span class="live">LIVE</span></h2><div class="cam"><img src="/stream/front" alt="Front camera" id="img-front"><div class="none" id="no-front" hidden>Front USB camera not connected</div></div></div>
  <div class="card"><h2>LiDAR · 360° view <span class="live">LIVE</span></h2><div class="radar"><canvas id="radar" width="480" height="480"></canvas><div class="none" id="no-lidar" hidden></div></div>
    <div class="rinfo"><span>Left <b id="l-left">–</b></span><span>Ahead <b id="l-front">–</b></span><span>Right <b id="l-right">–</b></span></div></div>
</div>
<div class="card">
  <div class="tabs" id="tabs">
    <button class="tab on" data-t="restock">Restocking<span class="count" id="n-restock">0</span></button>
    <button class="tab" data-t="missing">Missing items<span class="count" id="n-missing">0</span></button>
    <button class="tab" data-t="shelves">Shelves<span class="count" id="n-shelves">0</span></button>
    <button class="tab" data-t="obstacles">Obstacles<span class="count" id="n-obstacles">0</span></button>
    <button class="tab" data-t="map">LiDAR map<span class="count" id="n-map">0</span></button>
  </div>
  <div class="pane" id="pane"></div>
</div>
<details><summary>Manual controls</summary><div class="manual">
  <div><h3>Drive</h3><div class="btns">
    <button class="sm m" onclick="act('fwd')">Forward 10 cm</button><button class="sm m" onclick="act('back')">Back 10 cm</button>
    <button class="sm m" onclick="act('left')">Turn left 15°</button><button class="sm m" onclick="act('right')">Turn right 15°</button>
    <button class="sm m" onclick="act('turn90')">Turn 90° test</button><button class="sm m" onclick="act('drive_obstacle')">Drive to obstacle</button>
    <button class="sm m" onclick="act('go_around')">Go around obstacle</button><button class="sm" onclick="post('/api/reset_heading')">Reset heading</button>
    <button class="sm m" onclick="act('yolo')">YOLO: what does the shelf camera see?</button>
    <button class="sm m" onclick="act('recheck')">Re-check last inspection (no driving)</button>
  </div></div>
  <div><h3>Camera <span id="v-servo" style="text-transform:none;letter-spacing:0"></span></h3><div class="btns">
    <button class="sm" onclick="servo('pan',15)">◀ Pan left</button><button class="sm" onclick="servo('pan',0,90)">Pan center</button><button class="sm" onclick="servo('pan',-15)">Pan right ▶</button>
    <button class="sm" onclick="servo('tilt',-15)">▲ Tilt up</button><button class="sm" onclick="servo('tilt',0,180)">Tilt forward</button><button class="sm" onclick="servo('tilt',15)">▼ Tilt down</button>
    <button class="sm" onclick="post('/api/flip',{which:'usb'})">⟲ Flip shelf camera 180°</button><button class="sm" onclick="post('/api/flip',{which:'pi'})">⟲ Flip front camera 180°</button>
  </div>
  <h3 style="margin-top:16px">Teach a product</h3>
  <div style="color:var(--muted);font-size:13px">Hold the product inside the yellow box on the shelf camera (label facing it, about 20-30 cm away), type its name, press Save. Do 2-3 photos per product.</div>
  <div class="teach"><input id="pname" placeholder="e.g. Monster can" onfocus="$('teachbox').hidden=false" onblur="setTimeout(()=>$('teachbox').hidden=true,4000)" onkeydown="if(event.key==='Enter')teach()">
    <button class="sm" onclick="teach()">Save product</button><button class="sm" onclick="if(confirm('Forget all taught products?'))post('/api/forget_products')">Forget all</button></div>
  <div class="plist" id="plist">No products taught yet.</div></div>
</div></details>
<div class="foot">Press <kbd>Space</kbd> or <kbd>Esc</kbd> to STOP · route: <span id="route"></span></div>
</div>
<script>
let tab='restock', S=null, shownVersion=-1;
const $=id=>document.getElementById(id);
function post(url,body){return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})}).then(r=>r.json()).catch(()=>({}))}
function act(name){post('/api/do/'+name).then(r=>{if(r&&r.ok===false&&r.msg==='busy')flash('Busy: wait or press STOP')});}
function stopAll(){post('/api/stop')}
function teach(){const n=$('pname').value;$('teachbox').hidden=false;post('/api/teach',{name:n}).then(r=>{if(r&&r.msg)flash(r.msg)})}
function yoloLive(){if(S&&S.yolo.ok)post('/api/yolo_live',{on:!S.yolo.live}).then(tick)}
function servo(name,delta,to){post('/api/servo',{name:name,delta:delta,to:(to===undefined?null:to)})}
function flash(t){$('status').textContent=t}
document.addEventListener('keydown',e=>{if(e.code==='Space'||e.key==='Escape'){e.preventDefault();stopAll()}});
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.t;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===b));render(true)});
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function tagFor(what){const w=what.toLowerCase();if(w.startsWith('empty'))return'<span class="tag t-empty">EMPTY</span>';if(w.startsWith('new'))return'<span class="tag t-new">NEW</span>';if(w.startsWith('moved'))return'<span class="tag t-moved">MOVED</span>';return'<span class="tag t-obst">AISLE</span>'}
function gallery(items,wide,emptyText){if(!items.length)return'<div class="empty">'+emptyText+'</div>';
 return'<div class="gallery'+(wide?' wide':'')+'">'+items.map(i=>'<div class="shot"><img loading="lazy" src="'+esc(i.url)+'"><div>'+esc(i.caption)+'</div></div>').join('')+'</div>'}
function render(force){if(!S)return;const R=S.reports;if(!force&&R.version===shownVersion)return;shownVersion=R.version;
 $('n-restock').textContent=R.todo.length;$('n-map').textContent=S.map.marks;$('n-missing').textContent=R.missing.length;$('n-shelves').textContent=R.shelves.length;$('n-obstacles').textContent=R.obstacles.length;
 let h='';
 if(tab==='restock'){
  if(R.inspections===0&&!R.todo.length)h='<div class="banner none"><div class="big-word">No inspection yet</div><div>'+(S.has_baseline?'Baseline is saved. Change the shelf and press START INSPECTION.':'Press BASELINE ROUND with the shelves full and correct.')+'</div></div>';
  else if(R.todo.length)h='<div class="banner yes"><div class="big-word">Restocking needed: YES</div><div>'+R.todo.length+' item(s) need attention</div></div>';
  else h='<div class="banner no"><div class="big-word">Restocking needed: NO</div><div>Shelves match the baseline</div></div>';
  if(R.last)h+='<p style="color:var(--muted);margin:0 0 12px">Last inspection: '+esc(R.last)+'</p>';
  if(R.todo.length)h+='<table><tr><th>What</th><th>Item</th><th>Where</th><th>Action</th><th>Time</th></tr>'+R.todo.map(t=>{const p=t.what.split(' · ');return'<tr><td>'+tagFor(p[0])+'</td><td>'+(t.item?'<span class="item">'+esc(t.item)+'</span>':'<span style="color:var(--muted)">–</span>')+'</td><td>'+esc(p[1]||p[0])+'</td><td>'+esc(t.action)+'</td><td style="color:var(--muted)">'+esc(t.time)+'</td></tr>'}).join('')+'</table>';
 } else if(tab==='missing') h=gallery(R.missing,false,'No missing items found. Each card shows what used to be on the shelf.');
 else if(tab==='shelves') h=gallery(R.shelves,true,'Shelf photos with changes appear here, with red / blue / yellow boxes.');
 else if(tab==='obstacles') h=gallery(R.obstacles,true,'Photos of anything blocking the aisle appear here.');
 else {if($('mapimg'))return;
  h='<div class="mapwrap"><img id="mapimg" alt="LiDAR map" src="/map.png?t='+Date.now()+'"><div class="mapside">'+
   '<p id="mapinfo" style="margin:0 0 12px;color:var(--muted)"></p>'+
   '<div class="maprow"><button class="sm m" onclick="act(\'map_start\')">Start mapping</button><button class="sm" onclick="post(\'/api/map_stop\')">Stop</button><button class="sm" onclick="post(\'/api/map_clear\')">Clear map</button></div>'+
   '<p style="color:var(--muted);font-size:13px;margin-top:14px">The map builds by itself during BASELINE and INSPECTION rounds. White = what the LiDAR sees (shelves, walls). Blue line = the robot’s path, green dot = start, blue arrow = robot now. Numbered dots = changes from the last inspection: <b style="color:#ef4444">red = empty</b>, <b style="color:#4f8cff">blue = new</b>, <b style="color:#facc15">yellow = moved</b> (numbers match the Restocking table). Grid lines are 1 m apart.</p></div></div>'}
 $('pane').innerHTML=h}
setInterval(()=>{const m=$('mapimg');if(tab==='map'&&m&&S&&(S.map.on||!m.dataset.done)){const n=new Image();n.onload=()=>{m.src=n.src;if(!S.map.on)m.dataset.done=1};n.src='/map.png?t='+Date.now()}
 if(tab==='map'&&S&&$('mapinfo')){const M=S.map;$('mapinfo').innerHTML=!M.lidar?'LiDAR not connected':('Mapping: <b>'+(M.on?'ON':'off')+'</b> · '+M.scans+' scans · '+M.fixes+' drift corrections · robot at x '+M.pose[0]+' cm, y '+M.pose[1]+' cm, '+M.pose[2]+'°');if(M.on&&m)delete m.dataset.done}},1000);
function setChip(id,val,cls){$('v-'+id).textContent=val;$('c-'+id).className='chip'+(cls?' '+cls:'')}
let lost=false;
function restartStreams(){document.querySelectorAll('.cam img').forEach(i=>{const u=i.getAttribute('src').split('?')[0];i.src=u+'?t='+Date.now()})}
document.querySelectorAll('.cam img').forEach(i=>i.onerror=()=>setTimeout(()=>{const u=i.getAttribute('src').split('?')[0];i.src=u+'?t='+Date.now()},1500));
async function tick(){try{const r=await fetch('/api/state');S=await r.json();if(lost){lost=false;restartStreams()}
 const bar=$('bar');bar.className='statusbar '+S.kind;$('status').textContent=S.status;
 if(S.distance==null)setChip('dist','no signal','off');else setChip('dist',(S.distance>=2000?'clear':S.distance+' mm'),S.distance<=S.stop_mm?'bad':(S.distance<400?'warn':''));
 if(S.heading==null)setChip('head','no IMU','off');else setChip('head',S.heading.toFixed(1)+'°','');
 if(S.battery==null)setChip('batt','–','off');else setChip('batt',S.battery.toFixed(1)+' V',S.battery<7.0?'bad':(S.battery<7.5?'warn':''));
 $('btn-base').disabled=S.busy;$('btn-start').disabled=S.busy;document.querySelectorAll('.m').forEach(b=>b.disabled=S.busy);
 $('no-front').hidden=S.front_cam;$('img-front').style.visibility=S.front_cam?'visible':'hidden';$('no-pi').hidden=S.pi_cam;
 $('v-servo').textContent='· pan '+S.pan+'°, tilt '+S.tilt+'°';
 const P=Object.entries(S.products||{});$('plist').textContent=P.length?'Known products: '+P.map(([n,c])=>n+' ('+c+' photo'+(c>1?'s':'')+')').join(', '):'No products taught yet.';
 const Y=S.yolo,yb=$('ybtn');yb.disabled=!Y.ok;yb.className='ybtn'+(Y.live?' on':'');yb.textContent=Y.live?'YOLO on':'YOLO off';
 $('yinfo').innerHTML=!Y.ok?('YOLO: '+esc(Y.err)):(Y.live?(S.busy?'YOLO live paused while the robot works':('YOLO sees: <b>'+(Y.seen.length?esc([...new Set(Y.seen)].join(', ')):'nothing yet')+'</b>'+(Y.product?' · product: <b style="color:#facc15">'+esc(Y.product)+'</b>':'')+(Y.sec?' · '+Y.sec+' s per photo':''))):('YOLO ready ('+esc(Y.which)+(Y.sec?', '+Y.sec+' s per photo':'')+'). Press YOLO off to turn live labels on.'));
 $('route').textContent='snake route, '+S.route.passes+' aisles of '+S.route.aisle_cm+' cm, '+S.route.gap_cm+' cm apart, photos every '+S.route.every_cm+' cm while moving';
 render(false)}catch(e){lost=true;const bar=$('bar');bar.className='statusbar error';$('status').textContent='Lost connection to the robot. Is the app still running?'}}
function mm(v){return v==null?'–':(v>=1000?(v/1000).toFixed(2)+' m':Math.round(v/10)+' cm')}
function drawRadar(L){const c=$('radar'),g=c.getContext('2d'),W=c.width,cx=W/2,cy=W/2,R=W/2-14,MAX=2500,s=R/MAX;
 g.clearRect(0,0,W,W);g.lineWidth=1;g.strokeStyle='#202836';g.fillStyle='#5c6577';g.font='12px sans-serif';
 for(const r of [500,1000,1500,2000,2500]){g.beginPath();g.arc(cx,cy,r*s,0,7);g.stroke()}
 g.fillText('1 m',cx+4,cy-1000*s-3);g.fillText('2 m',cx+4,cy-2000*s-3);
 g.beginPath();g.moveTo(cx,cy-R);g.lineTo(cx,cy+R);g.moveTo(cx-R,cy);g.lineTo(cx+R,cy);g.stroke();
 g.fillStyle='rgba(239,68,68,.13)';g.fillRect(cx-L.half_w*s,cy-(L.to_front+L.stop_mm)*s,2*L.half_w*s,L.stop_mm*s);
 for(const [a,d] of L.pts){if(d>MAX)continue;const r=a*Math.PI/180,x=d*Math.sin(r),y=d*Math.cos(r);
  const hit=Math.abs(x)<=L.half_w&&y>L.to_front&&y<L.to_front+L.stop_mm;
  g.fillStyle=hit?'#ff5b5b':'#e8ecf3';g.fillRect(cx+x*s-1.5,cy-y*s-1.5,3,3)}
 g.fillStyle='#4f8cff';g.strokeStyle='#4f8cff';g.lineWidth=2;
 g.beginPath();g.roundRect?g.roundRect(cx-L.half_w*s,cy-L.to_front*s,2*L.half_w*s,(L.to_front+110)*s,4):g.rect(cx-L.half_w*s,cy-L.to_front*s,2*L.half_w*s,(L.to_front+110)*s);g.globalAlpha=.35;g.fill();g.globalAlpha=1;g.stroke();
 g.beginPath();g.moveTo(cx,cy-L.to_front*s-14);g.lineTo(cx-7,cy-L.to_front*s-2);g.lineTo(cx+7,cy-L.to_front*s-2);g.closePath();g.fill()}
async function lidarTick(){try{const L=await (await fetch('/api/lidar')).json();
 $('no-lidar').hidden=L.ok;if(!L.ok){$('no-lidar').textContent='LiDAR not connected'+(L.err.indexOf('ermission')>=0?' (permission: run sudo chmod 666 /dev/ttyUSB0)':'');return}
 drawRadar(L);$('l-left').textContent=mm(L.left);$('l-right').textContent=mm(L.right);$('l-front').textContent=mm(L.front)}catch(e){}}
setInterval(lidarTick,250);lidarTick();
setInterval(tick,500);tick();
</script></body></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass                  # keep the terminal quiet

    def _send(self, code, body, ctype="application/json", cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if not cache: self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if p == "/api/state":
            return self._json(snapshot())
        if p == "/map.png":
            body = map_png()
            self.send_response(200); self.send_header("Content-Type", "image/png"); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if p == "/api/lidar":
            return self._json({"ok": lidar["ok"], "err": lidar["err"], "pts": lidar_points(),
                               "front": lidar_front_mm(), "left": lidar_side_mm(270), "right": lidar_side_mm(90),
                               "half_w": ROBOT_HALF_W_MM, "to_front": LIDAR_TO_FRONT_MM, "stop_mm": STOP_MM})
        if p in ("/stream/pi", "/stream/front"):
            return self._stream(p.rsplit("/", 1)[1])
        if p.startswith("/runs/report/"):
            name = os.path.basename(p)
            path = os.path.join(REPORT_DIR, name)
            if name.endswith(".jpg") and os.path.isfile(path):
                with open(path, "rb") as f: return self._send(200, f.read(), "image/jpeg", cache=True)
        if p == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        try: body = json.loads(self.rfile.read(n) or b"{}")
        except Exception: body = {}
        if p == "/api/stop":
            stop_all(); return self._json({"ok": True})
        if p.startswith("/api/do/"):
            ok, msg = start_task(p.rsplit("/", 1)[1]); return self._json({"ok": ok, "msg": msg})
        if p == "/api/servo":
            name = body.get("name")
            if name in ("pan", "tilt"):
                v = move_servo(name, body.get("delta") or 0, body.get("to"))
                return self._json({"ok": True, name: v})
            return self._json({"ok": False}, 400)
        if p == "/api/reset_heading":
            heading[0] = 0.0; set_status("Heading reset to 0°", "ok"); return self._json({"ok": True})
        if p == "/api/yolo_live":
            yolo["live"] = bool(body.get("on")) and yolo["ok"]; return self._json({"ok": True, "live": yolo["live"]})
        if p == "/api/teach":
            ok, msg = teach_product(str(body.get("name") or "")); set_status(msg, "ok" if ok else "error")
            return self._json({"ok": ok, "msg": msg})
        if p == "/api/forget_products":
            forget_products(); set_status("All taught products forgotten", "idle"); return self._json({"ok": True})
        if p == "/api/map_stop":
            slam["on"] = False; set_status("Mapping stopped (map kept)", "idle"); return self._json({"ok": True})
        if p == "/api/map_clear":
            map_reset(on=slam["on"]); set_status("Map cleared", "idle"); return self._json({"ok": True})
        if p == "/api/flip":
            which = "usb" if body.get("which") == "usb" else "pi"
            r = flip_camera(which); set_status("%s camera picture turned (now %d°)" % ("USB" if which == "usb" else "Pi", r), "ok")
            return self._json({"ok": True})
        if p == "/api/clear":
            clear_reports(); set_status("Reports cleared", "idle"); return self._json({"ok": True})
        self._json({"ok": False}, 404)

    def _stream(self, key):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store"); self.end_headers()
        viewers[key] += 1; last = None
        try:
            while True:
                f = frames.get(key)
                if f is not None and f is not last:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(f)).encode() + b"\r\n\r\n")
                    self.wfile.write(f); self.wfile.write(b"\r\n"); last = f
                time.sleep(0.05)
        except Exception:
            pass
        finally:
            viewers[key] -= 1

class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)): return   # browser closed the page
        super().handle_error(request, client_address)

def main():
    move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    products_load()
    map_reset(on=False)
    for target in (imu_loop, sensor_loop, pi_live, usb_live, lidar_loop, yolo_load, yolo_live_loop, map_loop):
        threading.Thread(target=target, daemon=True).start()
    srv = Server(("0.0.0.0", PORT), Handler)
    print("RoboNova is running. Open  http://10.10.10.10:%d  in your browser.  (Ctrl+C to stop)" % PORT)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set(); gpg.stop()
        try:
            if cam is not None: cam.close()
        except Exception: pass
        try:
            if usb is not None: usb.release()
        except Exception: pass
        print("RoboNova stopped.")

if __name__ == "__main__":
    main()
