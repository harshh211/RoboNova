#!/usr/bin/env python3
# ===== RoboNova web app =====
# A real website served by the robot. Run it in a JupyterLab Terminal:
#     python3 robonova_app.py
# then open  http://10.10.10.10:5000  in your browser (on the robot's Wi-Fi).
# Stop it with Ctrl+C in the terminal.
# Close every notebook kernel first: this app must be the only program using the robot.
# Keep the robot still for 2 seconds after starting (the IMU calibrates).

import io, os, json, time, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from PIL import Image, ImageDraw
from easygopigo3 import EasyGoPiGo3
from picamera import PiCamera

# ---------- Settings (match your wiring) ----------
PORT = int(os.environ.get("ROBONOVA_PORT", "5000"))
IMU_PORT = "AD2"     # IMU plugged into AD2
GYRO_AXIS = 1        # gyro axis that measures turning (from our IMU test)
USB_CAM = 1          # front USB camera = /dev/video1
STOP_MM = 200        # obstacle stop distance
TILT_FORWARD = 180   # tilt angle where the camera looks straight ahead
DRIVE_DPS = 250      # wheel speed when driving (degrees/second)
TURN_DPS = 150       # wheel speed when turning
TURN_EARLY = 4       # stop turning this many degrees early (the robot coasts a bit)
KP = 6               # how hard to steer back to a straight line (per degree of drift)
# Inspection route: ROUTE_STOPS stops, STOP_CM apart (first stop = the start mark).
ROUTE_STOPS = 3
STOP_CM = 30
VIEWS = [("left", 150, TILT_FORWARD), ("right", 30, TILT_FORWARD)]   # pan sideways, tilt stays forward
SETTLE_S = 0.8       # wait after moving the camera before taking the photo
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

def move_servo(name, delta=0, to=None):
    v = to if to is not None else servo_pos[name] + delta
    v = max(0, min(180, v)); servo_pos[name] = v
    (pan if name == "pan" else tilt).rotate_servo(v)
    return v

# ---------- Cameras ----------
frames = {"pi": None, "front": None}                 # latest small JPEG of each camera (for the live views)
viewers = {"pi": 0, "front": 0}                      # how many browser tabs are watching each camera
cam_lock = threading.Lock()
try:
    cam = PiCamera(resolution=(640, 480), framerate=15)
    time.sleep(2)
except Exception as e:
    cam = None
    print("Pi camera not available:", e)

def snap():
    """Full-size photo (640x480) from the Pi camera, as a numpy array."""
    with cam_lock:
        buf = np.empty((480, 640, 3), dtype=np.uint8)
        cam.capture(buf, "rgb", use_video_port=True)
        return buf

def pi_live():
    stream = io.BytesIO()
    while cam is not None:
        if viewers["pi"] == 0:
            time.sleep(0.2); continue
        try:
            with cam_lock:
                stream.seek(0); stream.truncate()
                cam.capture(stream, format="jpeg", use_video_port=True, resize=(480, 360), quality=70)
            frames["pi"] = stream.getvalue()
        except Exception:
            time.sleep(0.5)
        time.sleep(0.08)

usb = None
usb_frame = [None]
try:
    import cv2
    usb = cv2.VideoCapture(USB_CAM)
    usb.set(cv2.CAP_PROP_FRAME_WIDTH, 640); usb.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); usb.set(cv2.CAP_PROP_FPS, 10)
    if not usb.isOpened(): raise RuntimeError("camera did not open")
except Exception as e:
    usb = None
    print("Front USB camera not found (the app still works without it):", e)

def usb_live():
    while usb is not None:
        try:
            ok, frame = usb.read()
            if not ok:
                time.sleep(0.2); continue
            usb_frame[0] = frame
            if viewers["front"] > 0:
                small = cv2.resize(frame, (480, 360))
                frames["front"] = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        except Exception:
            time.sleep(0.5)

def obstacle_photo():
    f = usb_frame[0]
    if f is not None:
        return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return Image.fromarray(snap())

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

def add_todo(what, action):
    with state_lock:
        reports["todo"].append({"what": what, "action": action, "time": time.strftime("%H:%M:%S")})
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
        if len(pts) >= 6:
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
    mask = diff > 0.25
    found = []
    h, w = before.shape[:2]
    for x0, y0, x1, y1 in merge(_regions(mask)):
        X0, Y0, X1, Y1 = x0*B, y0*B, x1*B, y1*B
        bx0, by0 = max(0, X0 + sx*B), max(0, Y0 + sy*B)
        bx1, by1 = min(w, X1 + sx*B), min(h, Y1 + sy*B)
        if bx1 - bx0 < B or by1 - by0 < B: continue
        was, now = _busy(before[by0:by1, bx0:bx1]), _busy(after[Y0:Y1, X0:X1])
        if was and now:     label, col = "MOVED", (230, 190, 0)
        elif was:           label, col = "EMPTY - RESTOCK", (220, 30, 30)
        elif now:           label, col = "NEW OBJECT", (30, 80, 210)
        else:               continue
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
            d = read_dist()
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
            d = read_dist()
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
    add_card("obstacles", obstacle_photo(), "%s · obstacle at %s" % (time.strftime("%H:%M:%S"), msg.split("at ")[1]), 480)
    return around_obstacle()

# ---------- Baseline round and inspection round ----------
def base_path(stop, view):
    return os.path.join(SAVE, "base_s%d_%s.jpg" % (stop, view.replace(" ", "_")))

def file_results(before, after, where):
    found = compare(before, after)
    stamp = time.strftime("%H:%M:%S")
    im = draw(after, found)
    if found:
        add_card("shelves", im, "%s · %d change(s) · %s" % (where, len(found), stamp), 640)
    for label_, _, _, (bx0, by0, bx1, by1) in found:
        if label_ == "EMPTY - RESTOCK":
            add_card("missing", Image.fromarray(before[by0:by1, bx0:bx1]), "%s · missing" % where, 320)
        add_todo("%s · %s" % (label_.split(" -")[0].title(), where), ACTION[label_])
    return found

def do_round(kind):
    move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    if imu is not None and right_sign[0] is None:
        set_status("Calibrating turns...")
        turn(20); turn(-20)
    total = {"EMPTY - RESTOCK": 0, "NEW OBJECT": 0, "MOVED": 0}; note = ""
    for stop in range(1, ROUTE_STOPS + 1):
        if stop > 1:
            move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
            set_status("%s round: driving to stop %d of %d" % (kind.title(), stop, ROUTE_STOPS))
            r = drive_safe(STOP_CM)
            if r == "blocked":
                if kind == "baseline":
                    return "Baseline stopped: something is blocking the route. Clear the aisle and try again."
                add_card("obstacles", obstacle_photo(), "%s · aisle blocked before stop %d" % (time.strftime("%H:%M:%S"), stop), 480)
                add_todo("Obstacle before stop %d" % stop, "clear the aisle")
                set_status("Obstacle! Photo taken, going around it")
                around_obstacle()
                note = " · aisle blocked before stop %d (went around it, remaining stops skipped)" % stop
                break
            if r != "ok": return "Round stopped: %s" % r
        for view, p, t in VIEWS:
            if stop_flag.is_set(): return "Stopped by STOP button"
            set_status("%s round: stop %d of %d, looking %s" % (kind.title(), stop, ROUTE_STOPS, view))
            move_servo("pan", to=p); move_servo("tilt", to=t); time.sleep(SETTLE_S)
            img = snap(); path = base_path(stop, view)
            if kind == "baseline":
                Image.fromarray(img).save(path)
            elif os.path.exists(path):
                for f in file_results(np.array(Image.open(path)), img, "stop %d, %s" % (stop, view)):
                    total[f[0]] += 1
    move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    if kind == "baseline":
        return "Baseline saved: %d stops x %d views. Put the robot back on the start mark, change the shelf, press START." % (ROUTE_STOPS, len(VIEWS))
    msg = "Inspection done: %d missing, %d new, %d moved" % (total["EMPTY - RESTOCK"], total["NEW OBJECT"], total["MOVED"])
    with state_lock:
        reports["inspections"] += 1; reports["last"] = msg + note + " · " + time.strftime("%H:%M:%S"); reports["version"] += 1
    return msg + note

def baseline_round():
    return do_round("baseline")

def inspect_round():
    if not os.path.exists(base_path(1, VIEWS[0][0])):
        return "No baseline yet: press BASELINE ROUND first (with the shelves full and correct)."
    return do_round("inspect")

def fwd10():
    r = drive_safe(10)
    return "Moved forward 10 cm" if r == "ok" else "Forward stopped: %s" % r

def back10():
    gpg.drive_cm(-10); return "Moved back 10 cm"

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
            "imu": imu is not None, "front_cam": usb is not None, "pi_cam": cam is not None,
            "pan": servo_pos["pan"], "tilt": servo_pos["tilt"], "stop_mm": STOP_MM,
            "has_baseline": os.path.exists(base_path(1, VIEWS[0][0])),
            "route": {"stops": ROUTE_STOPS, "cm": STOP_CM, "views": [v[0] for v in VIEWS]},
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
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:16px}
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
  <div class="card"><h2>Shelf camera · pan-tilt <span class="live">LIVE</span></h2><div class="cam"><img src="/stream/pi" alt="Shelf camera"><div class="none" id="no-pi" hidden>Pi camera not available</div></div></div>
  <div class="card"><h2>Front camera <span class="live">LIVE</span></h2><div class="cam"><img src="/stream/front" alt="Front camera" id="img-front"><div class="none" id="no-front" hidden>Front USB camera not connected</div></div></div>
</div>
<div class="card">
  <div class="tabs" id="tabs">
    <button class="tab on" data-t="restock">Restocking<span class="count" id="n-restock">0</span></button>
    <button class="tab" data-t="missing">Missing items<span class="count" id="n-missing">0</span></button>
    <button class="tab" data-t="shelves">Shelves<span class="count" id="n-shelves">0</span></button>
    <button class="tab" data-t="obstacles">Obstacles<span class="count" id="n-obstacles">0</span></button>
  </div>
  <div class="pane" id="pane"></div>
</div>
<details><summary>Manual controls</summary><div class="manual">
  <div><h3>Drive</h3><div class="btns">
    <button class="sm m" onclick="act('fwd')">Forward 10 cm</button><button class="sm m" onclick="act('back')">Back 10 cm</button>
    <button class="sm m" onclick="act('left')">Turn left 15°</button><button class="sm m" onclick="act('right')">Turn right 15°</button>
    <button class="sm m" onclick="act('turn90')">Turn 90° test</button><button class="sm m" onclick="act('drive_obstacle')">Drive to obstacle</button>
    <button class="sm m" onclick="act('go_around')">Go around obstacle</button><button class="sm" onclick="post('/api/reset_heading')">Reset heading</button>
  </div></div>
  <div><h3>Camera <span id="v-servo" style="text-transform:none;letter-spacing:0"></span></h3><div class="btns">
    <button class="sm" onclick="servo('pan',15)">◀ Pan left</button><button class="sm" onclick="servo('pan',0,90)">Pan center</button><button class="sm" onclick="servo('pan',-15)">Pan right ▶</button>
    <button class="sm" onclick="servo('tilt',-15)">▲ Tilt up</button><button class="sm" onclick="servo('tilt',0,180)">Tilt forward</button><button class="sm" onclick="servo('tilt',15)">▼ Tilt down</button>
  </div></div>
</div></details>
<div class="foot">Press <kbd>Space</kbd> or <kbd>Esc</kbd> to STOP · route: <span id="route"></span></div>
</div>
<script>
let tab='restock', S=null, shownVersion=-1;
const $=id=>document.getElementById(id);
function post(url,body){return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})}).then(r=>r.json()).catch(()=>({}))}
function act(name){post('/api/do/'+name).then(r=>{if(r&&r.ok===false&&r.msg==='busy')flash('Busy: wait or press STOP')});}
function stopAll(){post('/api/stop')}
function servo(name,delta,to){post('/api/servo',{name:name,delta:delta,to:(to===undefined?null:to)})}
function flash(t){$('status').textContent=t}
document.addEventListener('keydown',e=>{if(e.code==='Space'||e.key==='Escape'){e.preventDefault();stopAll()}});
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{tab=b.dataset.t;document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===b));render(true)});
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function tagFor(what){const w=what.toLowerCase();if(w.startsWith('empty'))return'<span class="tag t-empty">EMPTY</span>';if(w.startsWith('new'))return'<span class="tag t-new">NEW</span>';if(w.startsWith('moved'))return'<span class="tag t-moved">MOVED</span>';return'<span class="tag t-obst">AISLE</span>'}
function gallery(items,wide,emptyText){if(!items.length)return'<div class="empty">'+emptyText+'</div>';
 return'<div class="gallery'+(wide?' wide':'')+'">'+items.map(i=>'<div class="shot"><img loading="lazy" src="'+esc(i.url)+'"><div>'+esc(i.caption)+'</div></div>').join('')+'</div>'}
function render(force){if(!S)return;const R=S.reports;if(!force&&R.version===shownVersion)return;shownVersion=R.version;
 $('n-restock').textContent=R.todo.length;$('n-missing').textContent=R.missing.length;$('n-shelves').textContent=R.shelves.length;$('n-obstacles').textContent=R.obstacles.length;
 let h='';
 if(tab==='restock'){
  if(R.inspections===0&&!R.todo.length)h='<div class="banner none"><div class="big-word">No inspection yet</div><div>'+(S.has_baseline?'Baseline is saved. Change the shelf and press START INSPECTION.':'Press BASELINE ROUND with the shelves full and correct.')+'</div></div>';
  else if(R.todo.length)h='<div class="banner yes"><div class="big-word">Restocking needed: YES</div><div>'+R.todo.length+' item(s) need attention</div></div>';
  else h='<div class="banner no"><div class="big-word">Restocking needed: NO</div><div>Shelves match the baseline</div></div>';
  if(R.last)h+='<p style="color:var(--muted);margin:0 0 12px">Last inspection: '+esc(R.last)+'</p>';
  if(R.todo.length)h+='<table><tr><th>What</th><th>Where</th><th>Action</th><th>Time</th></tr>'+R.todo.map(t=>{const p=t.what.split(' · ');return'<tr><td>'+tagFor(p[0])+'</td><td>'+esc(p[1]||p[0])+'</td><td>'+esc(t.action)+'</td><td style="color:var(--muted)">'+esc(t.time)+'</td></tr>'}).join('')+'</table>';
 } else if(tab==='missing') h=gallery(R.missing,false,'No missing items found. Each card shows what used to be on the shelf.');
 else if(tab==='shelves') h=gallery(R.shelves,true,'Shelf photos with changes appear here, with red / blue / yellow boxes.');
 else h=gallery(R.obstacles,true,'Photos of anything blocking the aisle appear here.');
 $('pane').innerHTML=h}
function setChip(id,val,cls){$('v-'+id).textContent=val;$('c-'+id).className='chip'+(cls?' '+cls:'')}
async function tick(){try{const r=await fetch('/api/state');S=await r.json();
 const bar=$('bar');bar.className='statusbar '+S.kind;$('status').textContent=S.status;
 if(S.distance==null)setChip('dist','no signal','off');else setChip('dist',(S.distance>=2000?'clear':S.distance+' mm'),S.distance<=S.stop_mm?'bad':(S.distance<400?'warn':''));
 if(S.heading==null)setChip('head','no IMU','off');else setChip('head',S.heading.toFixed(1)+'°','');
 if(S.battery==null)setChip('batt','–','off');else setChip('batt',S.battery.toFixed(1)+' V',S.battery<7.0?'bad':(S.battery<7.5?'warn':''));
 $('btn-base').disabled=S.busy;$('btn-start').disabled=S.busy;document.querySelectorAll('.m').forEach(b=>b.disabled=S.busy);
 $('no-front').hidden=S.front_cam;$('img-front').style.visibility=S.front_cam?'visible':'hidden';$('no-pi').hidden=S.pi_cam;
 $('v-servo').textContent='· pan '+S.pan+'°, tilt '+S.tilt+'°';
 $('route').textContent=S.route.stops+' stops, '+S.route.cm+' cm apart, looking '+S.route.views.join(' and ');
 render(false)}catch(e){const bar=$('bar');bar.className='statusbar error';$('status').textContent='Lost connection to the robot. Is the app still running?'}}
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

def main():
    move_servo("pan", to=90); move_servo("tilt", to=TILT_FORWARD)
    for target in (imu_loop, sensor_loop, pi_live, usb_live):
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
