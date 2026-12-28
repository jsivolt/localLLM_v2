#!/usr/bin/env python3
"""Phase L vision task suite with machine-checkable answers (synthetic images from tools/l_make_testset.py + 1 real newspaper photo)."""
import json, os, re
from l_lib import ROOT

IMG = f"{ROOT}/data/phase_l/images"
NEWS = f"{ROOT}/llama.cpp/tools/mtmd/test-1.jpeg"


def P(name, W):
    return f"{IMG}/{name}_{W}.png"


def norm(s):
    return re.sub(r"\s+", "", (s or "").lower())


def has(text, *alts):
    t = (text or "").lower()
    return any(a.lower() in t for a in alts)


def J(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text or "", re.S)
        try:
            return json.loads(m.group(0)) if m else None
        except Exception:
            return None


def frac(checks):
    return sum(1 for c in checks if c) / len(checks)


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


INT = {"type": "integer"}; STR = {"type": "string"}; BOOL = {"type": "boolean"}


def build(W):
    """List of task dicts for resolution W: name, images, prompt, schema, max_tokens, check(text)->score."""
    T = []

    def add(name, images, prompt, check, schema=None, max_tokens=300):
        T.append(dict(name=name, images=images, prompt=prompt, check=check, schema=schema, max_tokens=max_tokens))

    add("describe", [P("landscape", W)], "Describe this image in detail.",
        lambda t: frac([has(t, "house", "cottage", "home"), has(t, "tree"), has(t, "sun"), has(t, "hill", "grass", "mountain", "field", "meadow"),
                        has(t, "red"), has(t, "blue")]), max_tokens=250)
    add("multi_image", [P("landscape", W), P("street", W), P("count_shapes", W)],
        "Three images are given in order (image 1, image 2, image 3). In which image number is there a car, a traffic light, and a house? "
        "Answer as JSON.",
        lambda t: (lambda j: frac([j and j.get("car_image") == 2, j and j.get("traffic_light_image") == 2, j and j.get("house_image") == 1]))(J(t)),
        schema=obj(car_image=INT, traffic_light_image=INT, house_image=INT), max_tokens=80)
    add("object_recognition", [P("street", W)], "Identify the colours of the car, the lit traffic light, and the umbrella, and whether a pedestrian is present.",
        lambda t: (lambda j: frac([j and has(j.get("car_color", ""), "red"), j and has(j.get("traffic_light_color", ""), "red"),
                                   j and has(j.get("umbrella_color", ""), "blue"), j and j.get("pedestrian_present") is True]))(J(t)),
        schema=obj(car_color=STR, traffic_light_color=STR, umbrella_color=STR, pedestrian_present=BOOL), max_tokens=100)
    add("counting", [P("count_shapes", W)], "Count each kind of shape in the image.",
        lambda t: (lambda j: frac([j and j.get("red_circles") == 3, j and j.get("blue_squares") == 2, j and j.get("green_triangles") == 4,
                                   j and j.get("yellow_circles") == 1]))(J(t)),
        schema=obj(red_circles=INT, blue_squares=INT, green_triangles=INT, yellow_circles=INT), max_tokens=80)
    add("scene_understanding", [P("landscape", W)], "How many trees are there, what colour is the house, and what colour is its door?",
        lambda t: (lambda j: frac([j and j.get("num_trees") == 3, j and has(j.get("house_color", ""), "red"), j and has(j.get("door_color", ""), "blue")]))(J(t)),
        schema=obj(num_trees=INT, house_color=STR, door_color=STR), max_tokens=80)
    add("image_diff", [P("diff_a", W), P("diff_b", W)],
        "Image 1 and image 2 show the same scene with exactly three differences. List all three differences.",
        lambda t: frac([has(t, "door") and has(t, "yellow"), has(t, "sun"), has(t, "purple", "violet", "magenta")]), max_tokens=400)
    add("ocr_invoice", [P("ocr_invoice", W)], "Transcribe all text in the image exactly.",
        lambda t: frac([norm(s) in norm(t) for s in ["INVOICE #2024-0731", "Northwind Robotics GmbH", "2026-03-14", "2026-04-13", "NEMA17", "$129.90",
                                                     "$285.90", "SN-8F3K-2291"]]), max_tokens=500)
    add("ui_screenshot", [P("ui_screenshot", W)],
        "This is a software settings screenshot. Report: is Wi-Fi switched on, is Auto-reconnect switched on, the IP address in the field, "
        "the numeric error code in the error box, and the label of the enabled (blue) button.",
        lambda t: (lambda j: frac([j and j.get("wifi_on") is True, j and j.get("auto_reconnect_on") is False, j and norm(j.get("ip_address")) == "192.168.1.185",
                                   j and j.get("error_code") == 502, j and has(j.get("enabled_button", ""), "save")]))(J(t)),
        schema=obj(wifi_on=BOOL, auto_reconnect_on=BOOL, ip_address=STR, error_code=INT, enabled_button=STR), max_tokens=120)
    add("tech_drawing", [P("tech_drawing", W)], "Read this technical drawing: the plate width and height in mm, the hole diameter in mm, part number, revision letter, material.",
        lambda t: (lambda j: frac([j and j.get("width_mm") == 120, j and j.get("height_mm") == 80, j and j.get("hole_diameter_mm") == 30,
                                   j and "brk-0457" in norm(j.get("part_number")), j and norm(j.get("revision")) == "c", j and "6061" in norm(j.get("material"))]))(J(t)),
        schema=obj(width_mm=INT, height_mm=INT, hole_diameter_mm=INT, part_number=STR, revision=STR, material=STR), max_tokens=150)
    cam_schema = obj(person_position={"type": "string", "enum": ["left", "center", "right"]}, light_on=BOOL, door_open=BOOL)
    cam_q = "This is a fixed indoor security-camera frame. Where is the person horizontally (left/center/right third), is the room light on (bright room), and is the door open (dark opening)?"
    add("camera_a", [P("camera_a", W)], cam_q,
        lambda t: (lambda j: frac([j and j.get("person_position") == "left", j and j.get("light_on") is True, j and j.get("door_open") is False]))(J(t)),
        schema=cam_schema, max_tokens=80)
    add("camera_b", [P("camera_b", W)], cam_q,
        lambda t: (lambda j: frac([j and j.get("person_position") == "right", j and j.get("light_on") is False, j and j.get("door_open") is True]))(J(t)),
        schema=cam_schema, max_tokens=80)
    for pos in ("left", "center", "right"):
        add(f"camera_pos_{pos}", [P(f"camera_{pos}", W)], "Where is the person standing horizontally in the frame: left, center or right?",
            (lambda p: lambda t: (lambda j: frac([j and j.get("person_position") == p]))(J(t)))(pos),
            schema=obj(person_position={"type": "string", "enum": ["left", "center", "right"]}), max_tokens=40)
    for st, gt in (("good", "normal"), ("spaghetti", "spaghetti"), ("detached", "detached"), ("warp", "warping")):
        add(f"printer_{st}", [P(f"printer_{st}", W)],
            "Classify the state of this 3D print on the build plate: normal (clean part attached to the plate), spaghetti (tangled loose filament), "
            "detached (part fell off the plate; none where it should be), warping (corners lifting off the plate).",
            (lambda g: lambda t: (lambda j: frac([j and j.get("status") == g]))(J(t)))(gt),
            schema=obj(status={"type": "string", "enum": ["normal", "spaghetti", "detached", "warping"]}), max_tokens=40)
    return T


def real_news_task():
    return dict(name="real_newspaper_ocr", images=[NEWS], prompt="What is the main headline, the newspaper name and the year of publication? Answer as JSON.",
                check=lambda t: (lambda j: frac([j and "menwalkonmoon" in norm(j.get("headline")), j and "newyorktimes" in norm(j.get("newspaper")),
                                                 j and "1969" in str(j.get("year"))]))(J(t)),
                schema=obj(headline=STR, newspaper=STR, year=STR), max_tokens=100)
