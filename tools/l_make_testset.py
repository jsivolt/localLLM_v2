#!/usr/bin/env python3
"""Phase L: deterministic synthetic test-set with machine-checkable ground truth.
All images are drawn in a 1280x720 logical space and rendered natively at 640x360 / 1280x720 / 1920x1080 / 3840x2160
(no up-scaling of a low-res bitmap, so text stays legible at every size).
Output: data/phase_l/images/<name>_<W>.png and data/phase_l/ground_truth.json
"""
import json, os, random
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "phase_l", "images")
RES = {640: 360, 1280: 720, 1920: 1080, 3840: 2160}
FD = "/usr/share/fonts/truetype/dejavu/"
FL = "/usr/share/fonts/truetype/liberation/"


class C:
    def __init__(self, W, bg=(255, 255, 255)):
        self.W, self.H = W, RES[W]; self.k = W / 1280.0
        self.im = Image.new("RGB", (self.W, self.H), bg); self.d = ImageDraw.Draw(self.im)
    def p(self, *v): return [x * self.k for x in v]
    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=1):
        self.d.rectangle(self.p(x0, y0, x1, y1), fill=fill, outline=outline, width=max(1, round(w * self.k)))
    def rrect(self, x0, y0, x1, y1, r=8, fill=None, outline=None, w=1):
        self.d.rounded_rectangle(self.p(x0, y0, x1, y1), radius=r * self.k, fill=fill, outline=outline, width=max(1, round(w * self.k)))
    def ell(self, x0, y0, x1, y1, fill=None, outline=None, w=1):
        self.d.ellipse(self.p(x0, y0, x1, y1), fill=fill, outline=outline, width=max(1, round(w * self.k)))
    def poly(self, pts, fill=None, outline=None):
        self.d.polygon([c * self.k for xy in pts for c in xy], fill=fill, outline=outline)
    def line(self, x0, y0, x1, y1, fill=(0, 0, 0), w=1):
        self.d.line(self.p(x0, y0, x1, y1), fill=fill, width=max(1, round(w * self.k)))
    def text(self, x, y, s, size=24, fill=(0, 0, 0), font=FD + "DejaVuSans.ttf", anchor="la"):
        self.d.text((x * self.k, y * self.k), s, fill=fill, font=ImageFont.truetype(font, max(6, round(size * self.k))), anchor=anchor)
    def save(self, name):
        os.makedirs(OUT, exist_ok=True); self.im.save(os.path.join(OUT, f"{name}_{self.W}.png"))


def shapes_scene(c, counts, seed=7):
    """counts: {(shape,colour): n}. Non-overlapping grid-jittered placement."""
    COL = {"red": (220, 30, 30), "blue": (30, 70, 220), "green": (30, 160, 60), "yellow": (240, 200, 20)}
    items = [(s, col) for (s, col), n in counts.items() for _ in range(n)]
    rnd = random.Random(seed); rnd.shuffle(items)
    cols, rows = 6, 3; cw, ch = 1180 / cols, 620 / rows
    cells = [(i, j) for i in range(cols) for j in range(rows)]; rnd.shuffle(cells)
    for (s, col), (i, j) in zip(items, cells):
        cx = 50 + cw * i + cw / 2 + rnd.randint(-15, 15); cy = 50 + ch * j + ch / 2 + rnd.randint(-15, 15); r = 52
        f = COL[col]
        if s == "circle": c.ell(cx - r, cy - r, cx + r, cy + r, fill=f)
        elif s == "square": c.rect(cx - r, cy - r, cx + r, cy + r, fill=f)
        else: c.poly([(cx, cy - r), (cx - r, cy + r * .8), (cx + r, cy + r * .8)], fill=f)


def landscape(c):
    c.rect(0, 0, 1280, 720, fill=(135, 206, 250)); c.ell(1020, 50, 1150, 180, fill=(255, 215, 0))
    c.poly([(0, 720), (0, 430), (400, 330), (800, 430), (1280, 380), (1280, 720)], fill=(60, 160, 70))
    c.rect(430, 400, 700, 600, fill=(200, 40, 40)); c.poly([(410, 400), (565, 290), (720, 400)], fill=(90, 50, 30))
    c.rect(540, 480, 600, 600, fill=(30, 60, 200)); c.rect(460, 440, 510, 490, fill=(250, 250, 200)); c.rect(630, 440, 680, 490, fill=(250, 250, 200))
    for x in (120, 250, 900):
        c.rect(x - 12, 470, x + 12, 570, fill=(100, 60, 30)); c.ell(x - 60, 380, x + 60, 500, fill=(20, 110, 30))
    c.ell(150, 60, 300, 120, fill=(255, 255, 255)); c.ell(600, 90, 780, 150, fill=(255, 255, 255))


def street(c):
    c.rect(0, 0, 1280, 720, fill=(170, 210, 240)); c.rect(0, 430, 1280, 720, fill=(70, 70, 75)); c.rect(0, 380, 1280, 430, fill=(190, 190, 190))
    for x in range(40, 1280, 200): c.rect(x, 565, x + 110, 580, fill=(255, 255, 255))
    c.rect(60, 120, 360, 380, fill=(150, 110, 90)); c.rect(980, 80, 1250, 380, fill=(110, 120, 150))
    # red car
    c.rrect(420, 480, 760, 560, r=18, fill=(210, 30, 30)); c.rrect(500, 430, 690, 490, r=18, fill=(210, 30, 30))
    c.rect(515, 440, 595, 485, fill=(200, 230, 250)); c.rect(605, 440, 675, 485, fill=(200, 230, 250))
    c.ell(450, 535, 520, 605, fill=(20, 20, 20)); c.ell(660, 535, 730, 605, fill=(20, 20, 20))
    # traffic light (red lit) on pole
    c.rect(868, 200, 882, 420, fill=(60, 60, 60)); c.rrect(845, 120, 905, 260, r=8, fill=(30, 30, 30))
    c.ell(857, 130, 893, 166, fill=(255, 30, 30)); c.ell(857, 177, 893, 213, fill=(70, 60, 20)); c.ell(857, 224, 893, 250, fill=(20, 70, 30))
    # pedestrian with umbrella (blue) on sidewalk
    c.ell(1065, 300, 1095, 330, fill=(240, 200, 170)); c.rect(1062, 330, 1098, 400, fill=(40, 40, 40)); c.line(1070, 400, 1066, 430, w=6); c.line(1090, 400, 1094, 430, w=6)
    c.poly([(1000, 295), (1080, 230), (1160, 295)], fill=(30, 70, 220)); c.line(1080, 295, 1080, 330, w=3)
    # bicycle-less: dog
    c.rect(200, 400, 260, 420, fill=(140, 90, 40)); c.rect(255, 385, 280, 410, fill=(140, 90, 40))


def ocr_invoice(c):
    c.rect(0, 0, 1280, 720, fill=(250, 250, 245)); c.text(60, 40, "INVOICE #2024-0731", 56, font=FD + "DejaVuSans-Bold.ttf")
    c.text(60, 120, "Customer: Northwind Robotics GmbH", 34); c.text(60, 170, "Date: 2026-03-14        Due: 2026-04-13", 34)
    rows = [("Item", "Qty", "Price"), ("Stepper motor NEMA17", "4", "$18.50"), ("Linear rail 400mm", "2", "$42.00"), ("Controller board v3.2", "1", "$129.90")]
    y = 260
    for i, (a, b, p_) in enumerate(rows):
        f = FD + ("DejaVuSans-Bold.ttf" if i == 0 else "DejaVuSans.ttf")
        c.text(60, y, a, 32, font=f); c.text(760, y, b, 32, font=f); c.text(1000, y, p_, 32, font=f); y += 62
    c.line(60, 250, 1220, 250, w=3); c.line(60, 258 + 62, 1220, 258 + 62, w=2)
    c.text(60, 560, "TOTAL: $ 285.90", 52, font=FD + "DejaVuSans-Bold.ttf", fill=(160, 0, 0))
    c.text(60, 650, "Serial: SN-8F3K-2291", 26, font=FD + "DejaVuSansMono.ttf")


def ui_screenshot(c):
    c.rect(0, 0, 1280, 720, fill=(32, 34, 40)); c.rect(0, 0, 1280, 48, fill=(20, 22, 26)); c.text(20, 10, "Printer Manager - Settings", 26, fill=(220, 220, 220))
    c.rect(0, 48, 240, 720, fill=(40, 43, 50))
    for i, s in enumerate(["General", "Network", "Camera", "Notifications"]):
        c.text(30, 80 + i * 56, s, 26, fill=(255, 255, 255) if s == "Network" else (150, 150, 160))
    c.rect(0, 190, 6, 246, fill=(60, 140, 255))
    c.text(280, 80, "Network", 40, fill=(255, 255, 255), font=FD + "DejaVuSans-Bold.ttf")
    c.text(280, 160, "Wi-Fi", 28, fill=(200, 200, 200)); c.rrect(560, 158, 640, 194, r=18, fill=(60, 200, 90)); c.ell(606, 162, 636, 190, fill=(255, 255, 255))
    c.text(280, 220, "Auto-reconnect", 28, fill=(200, 200, 200)); c.rrect(560, 218, 640, 254, r=18, fill=(100, 100, 110)); c.ell(564, 222, 594, 250, fill=(255, 255, 255))
    c.text(280, 280, "IP address", 28, fill=(200, 200, 200)); c.rrect(560, 276, 900, 316, r=6, fill=(20, 22, 26), outline=(90, 90, 100)); c.text(572, 282, "192.168.1.185", 26, fill=(255, 255, 255), font=FD + "DejaVuSansMono.ttf")
    c.rrect(280, 360, 420, 410, r=8, fill=(60, 140, 255)); c.text(350, 385, "Save", 28, fill=(255, 255, 255), anchor="mm")
    c.rrect(440, 360, 600, 410, r=8, fill=(70, 70, 78)); c.text(520, 385, "Cancel", 28, fill=(150, 150, 150), anchor="mm")
    c.rrect(700, 440, 1200, 640, r=12, fill=(70, 30, 30), outline=(230, 70, 70), w=3)
    c.text(730, 460, "Error", 30, fill=(255, 120, 120), font=FD + "DejaVuSans-Bold.ttf"); c.text(730, 510, "Connection refused (code 502)", 26, fill=(255, 255, 255))
    c.text(730, 560, "Retry in 30 seconds", 24, fill=(220, 180, 180))


def tech_drawing(c):
    c.rect(0, 0, 1280, 720, fill=(255, 255, 255)); c.rect(20, 20, 1260, 700, outline=(0, 0, 0), w=3)
    c.rect(300, 180, 780, 480, outline=(0, 0, 0), w=4)             # 120 x 80 plate => 4 px/mm
    c.ell(480, 270, 600, 390, outline=(0, 0, 0), w=4)               # hole centre, diam 30 mm
    c.line(540, 160, 540, 500, fill=(200, 0, 0), w=1); c.line(280, 330, 800, 330, fill=(200, 0, 0), w=1)
    c.line(300, 540, 780, 540, w=2); c.line(300, 525, 300, 555, w=2); c.line(780, 525, 780, 555, w=2); c.text(540, 560, "120", 30, anchor="ma")
    c.line(850, 180, 850, 480, w=2); c.line(835, 180, 865, 180, w=2); c.line(835, 480, 865, 480, w=2); c.text(880, 330, "80", 30, anchor="lm")
    c.line(540, 330, 640, 230, w=2); c.text(645, 195, "Ø30 THRU", 28)
    c.rect(880, 560, 1250, 690, outline=(0, 0, 0), w=2)
    c.text(895, 570, "PART NO: BRK-0457", 26, font=FD + "DejaVuSansMono-Bold.ttf"); c.text(895, 610, "REV: C   MAT: AL 6061", 24, font=FD + "DejaVuSansMono.ttf"); c.text(895, 650, "UNITS: mm  SCALE 1:1", 24, font=FD + "DejaVuSansMono.ttf")


def camera_frame(c, person_x=300, light_on=True, door_open=False, extra_box=False):
    c.rect(0, 0, 1280, 720, fill=(225, 215, 195) if light_on else (55, 55, 65)); c.rect(0, 560, 1280, 720, fill=(150, 110, 80) if light_on else (60, 45, 35))
    # door on right
    c.rect(1020, 160, 1200, 570, fill=(110, 75, 45) if not door_open else (20, 20, 25), outline=(60, 40, 20), w=4)
    if not door_open: c.ell(1040, 370, 1060, 390, fill=(230, 200, 60))
    # window with ceiling lamp state
    c.rect(500, 120, 700, 300, fill=(150, 200, 240) if light_on else (30, 40, 70), outline=(255, 255, 255), w=4)
    c.ell(630, 30, 650, 50, fill=(255, 240, 120) if light_on else (70, 70, 70))
    # table centre
    c.rect(520, 420, 780, 440, fill=(90, 60, 30)); c.rect(535, 440, 550, 570, fill=(90, 60, 30)); c.rect(750, 440, 765, 570, fill=(90, 60, 30))
    c.rect(600, 380, 680, 420, fill=(30, 30, 200))  # blue box on table
    if extra_box: c.rect(700, 390, 750, 420, fill=(220, 40, 40))
    # person (stick figure, orange shirt)
    px = person_x
    c.ell(px - 28, 250, px + 28, 306, fill=(240, 200, 170)); c.rect(px - 38, 310, px + 38, 440, fill=(240, 130, 30)); c.rect(px - 36, 440, px - 4, 560, fill=(40, 50, 120)); c.rect(px + 4, 440, px + 36, 560, fill=(40, 50, 120))
    c.rect(px - 70, 315, px - 38, 420, fill=(240, 130, 30)); c.rect(px + 38, 315, px + 70, 420, fill=(240, 130, 30))
    c.rect(0, 0, 1280, 36, fill=(0, 0, 0)); c.text(12, 6, "CAM-01  2026-03-14 14:22:07", 22, fill=(255, 255, 255), font=FD + "DejaVuSansMono.ttf")


def printer(c, state="good"):
    """Bambu-style enclosed printer, view of build plate. state: good | spaghetti | detached | warp"""
    c.rect(0, 0, 1280, 720, fill=(205, 205, 210)); c.rect(0, 0, 1280, 60, fill=(40, 40, 45)); c.text(20, 14, "P1S-CAM  Layer 112/240  Printing", 24, fill=(120, 230, 120), font=FD + "DejaVuSansMono.ttf")
    c.rect(150, 560, 1130, 600, fill=(40, 40, 45))                    # plate base
    c.rect(200, 520, 1080, 560, fill=(25, 25, 28))                    # textured plate
    c.rect(180, 70, 200, 520, fill=(120, 120, 130)); c.rect(1080, 70, 1100, 520, fill=(120, 120, 130))   # gantry rails
    c.rect(180, 150, 1100, 170, fill=(100, 100, 110))                 # x-gantry
    hx = {"good": 600, "spaghetti": 640, "detached": 740, "warp": 600}[state]
    c.rect(hx - 40, 170, hx + 40, 230, fill=(70, 70, 80)); c.poly([(hx - 10, 230), (hx + 10, 230), (hx, 262)], fill=(255, 140, 0))   # toolhead
    if state == "good":
        c.rect(520, 400, 680, 520, fill=(235, 100, 30))
        for y in range(404, 520, 8): c.line(520, y, 680, y, fill=(200, 80, 20), w=1)
    elif state == "warp":
        c.poly([(500, 520), (700, 520), (720, 505), (700, 470), (680, 400), (520, 400), (500, 470), (480, 505)], fill=(235, 100, 30))
        c.poly([(470, 520), (500, 500), (500, 520)], fill=(235, 100, 30)); c.poly([(730, 520), (700, 500), (700, 520)], fill=(235, 100, 30))
        c.line(480, 505, 520, 520, fill=(25, 25, 28), w=3); c.line(720, 505, 680, 520, fill=(25, 25, 28), w=3)   # corners visibly lifted
    elif state == "spaghetti":
        rnd = random.Random(3)
        for _ in range(60):
            x, y = rnd.randint(420, 760), rnd.randint(260, 515)
            c.line(x, y, x + rnd.randint(-120, 120), y + rnd.randint(-90, 60), fill=(235, 100, 30), w=4)
        c.rect(540, 480, 640, 520, fill=(235, 100, 30))
    elif state == "detached":
        c.poly([(780, 530), (900, 515), (950, 560), (800, 575)], fill=(235, 100, 30))   # lying on its side at bed edge
        c.text(640, 640, "(nothing on build plate centre)", 22, fill=(90, 90, 100))
    c.ell(1130, 20, 1160, 50, fill=(60, 200, 60))


def video_frame_scene(c, t, total):
    """Moving-object video frame: red ball moves left->right over time, background colour changes at t >= total/2,
    a blue square appears at t >= 0.75*total. Time shown in the corner (ground truth)."""
    late = t >= total / 2
    c.rect(0, 0, 1280, 720, fill=(240, 240, 240) if not late else (60, 60, 90)); c.rect(0, 600, 1280, 720, fill=(120, 120, 120))
    x = 100 + 1080 * (t / total); c.ell(x - 50, 500, x + 50, 600, fill=(220, 30, 30))
    if t >= 0.75 * total: c.rect(1000, 150, 1150, 300, fill=(30, 70, 220))
    c.text(20, 15, f"t={t:05.1f}s", 40, fill=(0, 0, 0) if not late else (255, 255, 255), font=FD + "DejaVuSansMono-Bold.ttf")


def main():
    gt = {}
    for W in RES:
        c = C(W); counts = {("circle", "red"): 3, ("square", "blue"): 2, ("triangle", "green"): 4, ("circle", "yellow"): 1}; shapes_scene(c, counts); c.save("count_shapes")
        c = C(W); landscape(c); c.save("landscape")
        c = C(W); street(c); c.save("street")
        c = C(W); ocr_invoice(c); c.save("ocr_invoice")
        c = C(W); ui_screenshot(c); c.save("ui_screenshot")
        c = C(W); tech_drawing(c); c.save("tech_drawing")
        c = C(W); camera_frame(c); c.save("camera_a")
        c = C(W); camera_frame(c, person_x=900, light_on=False, door_open=True, extra_box=True); c.save("camera_b")
        c = C(W); camera_frame(c, person_x=300, light_on=True); c.save("camera_left")
        c = C(W); camera_frame(c, person_x=640, light_on=True); c.save("camera_center")
        c = C(W); camera_frame(c, person_x=980, light_on=True); c.save("camera_right")
        for st in ("good", "spaghetti", "detached", "warp"):
            c = C(W); printer(c, st); c.save("printer_" + st)
        # diff pair: B differs from A in exactly three ways
        for tag, mod in (("a", False), ("b", True)):
            c = C(W); landscape(c)
            if mod:
                c.rect(540, 480, 600, 600, fill=(220, 220, 30))                 # door colour: blue -> yellow
                c.ell(1020, 50, 1150, 180, fill=(135, 206, 250))                # sun removed
                c.rect(300, 620, 360, 680, fill=(150, 30, 160))                 # new purple square bottom-left
            c.save("diff_" + tag)
    gt = {
        "count_shapes": {"red circle": 3, "blue square": 2, "green triangle": 4, "yellow circle": 1, "total": 10},
        "landscape": {"must_mention": ["house", "tree", "sun", "hill|grass|mountain"], "house_color": "red", "door_color": "blue", "n_trees": 3},
        "street": {"car_color": "red", "traffic_light": "red", "umbrella_color": "blue", "has_pedestrian": True},
        "ocr_invoice": {"strings": ["INVOICE #2024-0731", "Northwind Robotics GmbH", "2026-03-14", "2026-04-13", "NEMA17", "$129.90", "$ 285.90", "SN-8F3K-2291"]},
        "ui_screenshot": {"strings": ["Network", "192.168.1.185", "Connection refused (code 502)", "Retry in 30 seconds"], "wifi_toggle": "on", "auto_reconnect": "off", "enabled_button": "Save", "disabled_button": "Cancel"},
        "tech_drawing": {"strings": ["120", "80", "BRK-0457", "REV: C", "AL 6061"], "hole_diameter": 30},
        "camera": {"a": {"person": "left", "light": "on", "door": "closed"}, "b": {"person": "right", "light": "off", "door": "open"},
                   "left": "left", "center": "center", "right": "right"},
        "printer": {"good": "normal", "spaghetti": "spaghetti", "detached": "detached", "warp": "warping"},
        "diff": {"changes": ["door colour blue->yellow", "sun removed", "new purple square bottom-left"]},
        "real_newspaper": {"strings": ["MEN WALK ON MOON", "The New York Times", "1969"], "file": "llama.cpp/tools/mtmd/test-1.jpeg"},
    }
    json.dump(gt, open(os.path.join(os.path.dirname(OUT), "ground_truth.json"), "w"), indent=1, ensure_ascii=False)
    print("wrote", len(os.listdir(OUT)), "images to", OUT)


if __name__ == "__main__":
    main()
