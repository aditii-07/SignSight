
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import base64
import math
from PIL import Image
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SignSight | Traffic Sign Recognition",
    page_icon="🚦",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

# Night-time city intersection, drawn in code so no image file is needed
def build_background():
    def pt(x, y, z=0):
        return f"{800 + (x - y) * 0.866:.0f},{450 + (x + y) * 0.5 - z:.0f}"

    def poly(points, fill, extra=""):
        return f'<polygon points="{" ".join(points)}" fill="{fill}" {extra}/>'

    def flat(x1, y1, x2, y2, fill, z=0, extra=""):
        return poly([pt(x1, y1, z), pt(x2, y1, z), pt(x2, y2, z), pt(x1, y2, z)], fill, extra)

    def box(x, y, w, d, h, top, left, right, z=0):
        a, b = x + w, y + d
        return (poly([pt(x, b, z), pt(a, b, z), pt(a, b, z + h), pt(x, b, z + h)], left)
                + poly([pt(a, y, z), pt(a, b, z), pt(a, b, z + h), pt(a, y, z + h)], right)
                + flat(x, y, a, b, top, z + h))

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" '
           'preserveAspectRatio="xMidYMid slice"><rect width="1600" height="900" fill="#0d1726"/>']

    # Pavement blocks, roads, lane lines and zebra crossings
    for sx in (-1, 1):
        for sy in (-1, 1):
            svg.append(flat(150 * sx, 150 * sy, 1400 * sx, 1400 * sy, "#17263a",
                            extra='stroke="#2b405c" stroke-width="2"'))
    for s in (-1, 1):
        dash = 'stroke="#5b7391" stroke-width="2.5" stroke-dasharray="22 20"'
        svg.append(f'<path d="M{pt(170 * s, 0)} L{pt(1400 * s, 0)}" {dash}/>')
        svg.append(f'<path d="M{pt(0, 170 * s)} L{pt(0, 1400 * s)}" {dash}/>')
        for i in range(-130, 130, 32):
            a, b = sorted((168 * s, 222 * s))
            svg.append(flat(a, i, b, i + 16, "#8ea6c2", extra='opacity="0.45"'))
            svg.append(flat(i, a, i + 16, b, "#8ea6c2", extra='opacity="0.45"'))

    # Buildings on the four corners, with rows of lit windows
    towers = [(-520, -520, 260, 250, 190), (-820, -430, 220, 210, 120),
              (-430, -820, 210, 220, 140), (290, -560, 250, 240, 110),
              (-570, 290, 230, 250, 90), (360, 380, 300, 260, 55),
              (640, -380, 200, 180, 80), (-380, 640, 190, 190, 70)]
    for x, y, w, d, h in sorted(towers, key=lambda t: t[0] + t[1]):
        svg.append(box(x, y, w, d, h, "#223752", "#14233a", "#1a2d47"))
        for z in range(18, h - 8, 26):
            svg.append(f'<path d="M{pt(x + 14, y + d, z)} L{pt(x + w - 14, y + d, z)} '
                       f'M{pt(x + w, y + 14, z)} L{pt(x + w, y + d - 14, z)}" '
                       'stroke="#7fb6ee" stroke-width="5" stroke-dasharray="12 16" opacity="0.28"/>')

    # Vehicles are built from a side profile, then stretched across their width
    def shade(colour, factor):
        parts = [int(colour[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{min(255, int(p * factor)):02x}" for p in parts)

    def vehicle(x, y, along_x, kind, colour):
        length, width = {"bus": (270, 72), "pickup": (156, 66)}.get(kind, (136, 64))

        def at(u, v, z):
            return pt(x + u, y + v, z) if along_x else pt(x + v, y + u, z)

        def side(points, fill, v):
            return poly([at(u, v, z) for u, z in points], fill)

        def solid(profile, v1, v2, fill):
            out = ""
            for (u1, z1), (u2, z2) in zip(profile, profile[1:] + profile[:1]):
                nu, nz = z2 - z1, u1 - u2   # direction this surface faces
                if nu + nz > 0:
                    tone = 1.18 if nz > abs(nu) else 0.82
                    out += poly([at(u1, v1, z1), at(u2, v1, z2), at(u2, v2, z2), at(u1, v2, z1)],
                                shade(fill, tone))
            return out + side(profile, fill, v2)

        def wheel(u):
            ring = lambda r, v: [at(u + r * math.cos(t / 8 * math.pi), v,
                                    14 + r * math.sin(t / 8 * math.pi)) for t in range(16)]
            return (poly(ring(15, width + 1), "#070b12") + poly(ring(8, width + 3), "#8fa0b5")
                    + poly(ring(3, width + 4), "#2a3647"))

        glass, L, W = "#1b3452", length, width
        out = poly([at(4, 8, 0), at(L + 10, 8, 0), at(L + 10, W + 14, 0), at(4, W + 14, 0)],
                   "#03070d", 'opacity="0.5"')

        if kind == "bus":
            out += solid([(0, 14), (L, 14), (L, 62), (L - 10, 78), (6, 78), (0, 70)], 0, W, colour)
            out += side([(12, 44), (L - 14, 44), (L - 14, 68), (12, 68)], glass, W)
            for u in range(48, L - 30, 36):
                out += side([(u, 44), (u + 4, 44), (u + 4, 68), (u, 68)], colour, W)
            out += poly([at(L, 8, 36), at(L, W - 8, 36), at(L, W - 8, 62), at(L, 8, 62)], glass)
            out += poly([at(40, 16, 82), at(120, 16, 82), at(120, W - 16, 82), at(40, W - 16, 82)],
                        shade(colour, 1.35))
        else:
            # lower body with a sloping bonnet and rounded corners
            out += solid([(4, 14), (L - 4, 14), (L, 22), (L - 3, 32), (L - 30, 39),
                          (8, 39), (0, 32), (0, 20)], 0, W, colour)
            # cabin outline: rear bottom, front bottom, front roof, rear roof
            b0, b1, t1, t0 = {"suv": (8, 100, 82, 14), "pickup": (56, 118, 100, 62)}.get(
                kind, (24, 102, 80, 44))
            out += solid([(b0, 39), (b1, 39), (t1, 62), (t0, 62)], 4, W - 4, colour)
            out += side([(b0 + 8, 42), (b1 - 9, 42), (t1 - 3, 58), (t0 + 3, 58)], glass, W - 4)
            mid = (t0 + t1) // 2
            out += side([(mid, 42), (mid + 5, 42), (mid + 5, 58), (mid, 58)], colour, W - 4)
            out += poly([at(b1 - 3, 9, 42), at(b1 - 3, W - 9, 42),
                         at(t1 - 1, W - 9, 59), at(t1 - 1, 9, 59)], "#6f9ccc")
            if kind == "pickup":
                out += poly([at(8, 8, 40), at(48, 8, 40), at(48, W - 8, 40), at(8, W - 8, 40)],
                            shade(colour, 0.55))
            if kind == "police":
                out += side([(40, 17), (92, 17), (92, 37), (40, 37)], "#172033", W)
                out += solid([(56, 62), (66, 62), (66, 69), (56, 69)], 10, W // 2, "#ef4444")
                out += solid([(56, 62), (66, 62), (66, 69), (56, 69)], W // 2, W - 10, "#3b82f6")

        # wheels, headlights and tail light
        for u in ((44, L - 44) if kind == "bus" else (30, L - 28)):
            out += wheel(u)
        for v in (10, W - 20):
            out += poly([at(L, v, 23), at(L, v + 10, 23), at(L, v + 10, 30), at(L, v, 30)], "#fff3c4")
        out += side([(1, 25), (8, 25), (8, 32), (1, 32)], "#ff5d5d", W)
        return out

    # (x, y, runs along x?, type, colour)
    traffic = [(-700, 30, True, "bus", "#2f8be0"), (-360, 36, True, "suv", "#8bbf3f"),
               (270, -112, True, "pickup", "#8bbf3f"), (520, 34, True, "sedan", "#e2493f"),
               (-112, -480, False, "sedan", "#e2493f"), (34, -300, False, "sedan", "#aebccd"),
               (-112, 280, False, "sedan", "#e2493f"), (34, 470, False, "police", "#e8eef7"),
               (-560, -112, True, "sedan", "#2f9fe0"), (720, -112, True, "suv", "#aebccd"),
               (-105, -40, True, "sedan", "#2f9fe0"), (34, -740, False, "suv", "#2f9fe0"),
               (-112, 620, False, "suv", "#8bbf3f"), (880, 34, True, "police", "#e8eef7")]
    for car in sorted(traffic, key=lambda c: c[0] + c[1]):
        svg.append(vehicle(*car))

    # Traffic lights with a soft glow
    for x, y, colour in [(-165, -165, "#ff6b6b"), (165, -165, "#4ade80"),
                         (-165, 165, "#4ade80"), (165, 165, "#ff6b6b")]:
        gx, gy = pt(x, y, 108).split(",")
        svg.append(box(x, y, 7, 7, 95, "#8ea6c2", "#4b627f", "#64809c"))
        svg.append(box(x - 5, y - 5, 17, 17, 30, "#2b405c", "#0a1320", "#122034", z=95))
        svg.append(f'<circle cx="{gx}" cy="{gy}" r="17" fill="{colour}" opacity="0.18"/>'
                   f'<circle cx="{gx}" cy="{gy}" r="5" fill="{colour}"/>')

    svg.append("</svg>")
    return base64.b64encode("".join(svg).encode()).decode()

st.markdown(f"""
<style>
.stApp {{
    background:
        linear-gradient(180deg, rgba(8, 15, 27, 0.22), rgba(8, 15, 27, 0.55)),
        url("data:image/svg+xml;base64,{build_background()}") center / cover fixed no-repeat,
        #0d1726;
}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Sora:wght@400;500;600;700&display=swap');

.stApp, .stApp p, .stApp label, .stApp button, .stApp small {
    font-family: 'Manrope', sans-serif;
}

.block-container {
    max-width: 1120px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer, header {
    visibility: hidden;
}

/* Header */
.hero {
    background: rgba(13, 24, 41, 0.72);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(158, 203, 255, 0.18);
    padding: 36px 40px;
    border-radius: 20px;
    margin-bottom: 28px;
    box-shadow: 0 18px 45px rgba(0, 0, 0, 0.35);
}

.hero-tag {
    color: #7dd3fc;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.stApp .hero h1 {
    font-family: 'Sora', sans-serif;
    color: #f8fbff;
    font-size: 52px;
    font-weight: 600;
    margin: 0;
    padding: 0;
    letter-spacing: -1px;
}

.stApp .hero p {
    color: #b9cbe0;
    font-size: 18px;
    margin-top: 12px;
    margin-bottom: 0;
    max-width: 650px;
    line-height: 1.75;
}

/* Section headings */
.section-heading {
    font-family: 'Sora', sans-serif;
    color: #f1f6fd;
    font-size: 24px;
    font-weight: 600;
    margin-bottom: 5px;
}

.section-subheading {
    color: #a9bcd3;
    font-size: 16px;
    margin-bottom: 18px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: rgba(248, 251, 255, 0.95);
    padding: 16px;
    border: 1px solid rgba(125, 211, 252, 0.5);
    border-radius: 16px;
}

[data-testid="stFileUploader"] section {
    background: #eef4fb;
    color: #183653;
}

[data-testid="stFileUploader"] section *,
[data-testid="stFileUploaderFile"] * {
    color: #183653;
}

[data-testid="stFileUploader"] button {
    background: white;
    border-color: #c5d6ea;
}

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] button p {
    font-size: 16px;
}

/* Driving tip */
.driver-tip {
    background: #fff6df;
    border-left: 3px solid #f59e0b;
    border-radius: 8px;
    padding: 12px 16px;
    margin-top: 14px;
    color: #5c4310;
    font-size: 16px;
    line-height: 1.65;
}

.driver-tip b {
    display: block;
    color: #92600a;
    font-size: 13px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 3px;
}

/* Result cards */
.result-card {
    background: rgba(255, 255, 255, 0.95);
    border: 1px solid rgba(255, 255, 255, 0.5);
    border-radius: 16px;
    padding: 18px 22px;
    margin-bottom: 12px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.25);
}

.best-card {
    border-left: 4px solid #0ea5e9;
    padding: 22px 24px;
}

.rank-label {
    color: #5b7894;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.sign-name {
    font-family: 'Sora', sans-serif;
    color: #12283f;
    font-size: 19px;
    font-weight: 600;
    margin-top: 6px;
    margin-bottom: 8px;
}

.best-card .sign-name {
    font-size: 27px;
}

.sign-description {
    color: #52667e;
    font-size: 16px;
    line-height: 1.7;
}

.confidence-label {
    color: #4d6781;
    font-size: 15px;
    font-weight: 600;
    margin-top: 10px;
}

.confidence-track {
    height: 5px;
    background: #e2eaf3;
    border-radius: 5px;
    margin-top: 6px;
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563eb, #22d3ee);
}

/* Image container */
[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid rgba(158, 203, 255, 0.25);
}

/* Information footer */
.info-footer {
    background: rgba(13, 24, 41, 0.78);
    border: 1px solid rgba(158, 203, 255, 0.16);
    padding: 16px 20px;
    border-radius: 14px;
    color: #a9bcd3;
    font-size: 15px;
    line-height: 1.7;
    margin-top: 22px;
}

.info-footer b {
    color: #e6f0fb;
}

.upload-placeholder {
    background: rgba(13, 24, 41, 0.72);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(158, 203, 255, 0.16);
    border-radius: 18px;
    padding: 48px 25px;
    margin-top: 6px;
    text-align: center;
    color: #a9bcd3;
}

.stApp .upload-placeholder h3 {
    font-family: 'Sora', sans-serif;
    font-size: 27px;
    font-weight: 500;
    color: #f1f6fd;
    margin-bottom: 8px;
}

div.stButton > button {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD MODEL AND CLASS NAMES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "traffic_sign_cnn.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_NAMES_PATH, "r") as file:
        return json.load(file)

model = load_model()
class_names = load_class_names()

# --------------------------------------------------
# 4. SIGN EXPLANATIONS
# --------------------------------------------------

sign_explanations = {
    "Speed limit (20km/h)": "Indicates that vehicles must not exceed 20 km/h on this road.",
    "Speed limit (30km/h)": "Indicates a maximum permitted speed of 30 km/h.",
    "Speed limit (50km/h)": "Indicates a maximum permitted speed of 50 km/h.",
    "Speed limit (60km/h)": "Indicates a maximum permitted speed of 60 km/h.",
    "Speed limit (70km/h)": "Indicates a maximum permitted speed of 70 km/h.",
    "Speed limit (80km/h)": "Indicates a maximum permitted speed of 80 km/h.",
    "End of speed limit (80km/h)": "Marks the end of the previously imposed 80 km/h speed restriction.",
    "Speed limit (100km/h)": "Indicates a maximum permitted speed of 100 km/h.",
    "Speed limit (120km/h)": "Indicates a maximum permitted speed of 120 km/h.",
    "No passing": "Overtaking other vehicles is prohibited.",
    "No passing for vehicles over 3.5 metric tons": "Heavy vehicles exceeding 3.5 tonnes are not permitted to overtake.",
    "Right-of-way at the next intersection": "Indicates priority over traffic approaching from other directions at the next intersection.",
    "Priority road": "Indicates that the road has priority over intersecting roads until the sign is cancelled.",
    "Yield": "Drivers must give way to traffic on the priority road.",
    "Stop": "Drivers must come to a complete stop and check for traffic before proceeding.",
    "No vehicles": "Entry is prohibited for motor vehicles.",
    "Vehicles over 3.5 metric tons prohibited": "Vehicles exceeding the specified weight limit are prohibited.",
    "No entry": "Vehicles are not allowed to enter from this direction.",
    "General caution": "Warns drivers of a potentially hazardous situation ahead.",
    "Dangerous curve to the left": "Warns of a sharp curve to the left. Drivers should reduce speed.",
    "Dangerous curve to the right": "Warns of a sharp curve to the right. Drivers should reduce speed.",
    "Double curve": "Warns of two consecutive curves ahead.",
    "Bumpy road": "Warns of an uneven road surface. Reduce speed to maintain control.",
    "Slippery road": "Warns that the road may become slippery, especially in wet conditions.",
    "Road narrows on the right": "Warns that the road becomes narrower on the right side.",
    "Road work": "Indicates construction or maintenance work ahead.",
    "Traffic signals": "Warns drivers that traffic lights are present ahead.",
    "Pedestrians": "Warns drivers of a pedestrian crossing or pedestrian activity ahead.",
    "Children crossing": "Warns of children crossing the road, often near schools.",
    "Bicycles crossing": "Warns drivers of cyclists crossing the road ahead.",
    "Beware of ice/snow": "Warns that ice or snow may make the road hazardous.",
    "Wild animals crossing": "Warns of possible wild animal crossings.",
    "End of all speed and passing limits": "Marks the end of the previously imposed speed and overtaking restrictions.",
    "Turn right ahead": "Indicates that drivers must turn right ahead.",
    "Turn left ahead": "Indicates that drivers must turn left ahead.",
    "Ahead only": "Vehicles must continue straight ahead.",
    "Go straight or right": "Drivers may continue straight or turn right.",
    "Go straight or left": "Drivers may continue straight or turn left.",
    "Keep right": "Drivers must keep to the right side of the traffic island or obstruction.",
    "Keep left": "Drivers must keep to the left side of the traffic island or obstruction.",
    "Roundabout mandatory": "Indicates a roundabout ahead. Drivers must follow its direction of circulation.",
    "End of no passing": "Marks the end of the no-overtaking restriction.",
    "End of no passing by vehicles over 3.5 metric tons": "Marks the end of the overtaking restriction for heavy vehicles."
}

def get_explanation(sign_name):
    return sign_explanations.get(
        sign_name,
        "This traffic sign communicates a specific road rule, restriction, warning, or direction. Follow the indicated instruction while driving."
    )

# Advice to the driver for each sign
sign_tips = {
    'Speed limit (20km/h)': 'Check your speedometer and ease down to 20 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (30km/h)': 'Check your speedometer and ease down to 30 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (50km/h)': 'Check your speedometer and ease down to 50 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (60km/h)': 'Check your speedometer and ease down to 60 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (70km/h)': 'Check your speedometer and ease down to 70 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (80km/h)': 'Check your speedometer and ease down to 80 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (100km/h)': 'Check your speedometer and ease down to 100 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'Speed limit (120km/h)': 'Check your speedometer and ease down to 120 km/h or less before you pass the sign. Go slower if weather or traffic call for it.',
    'End of speed limit (80km/h)': "Don't accelerate hard. Check which limit applies now and build up speed only if the road is clear.",
    'No passing': 'Stay in your lane, keep a safe gap from the vehicle ahead and wait until the restriction ends.',
    'No passing for vehicles over 3.5 metric tons': 'In a heavy vehicle, stay behind. In a car, watch for slow trucks and give them room.',
    'Right-of-way at the next intersection': 'You have priority, but slow a little and watch for drivers who fail to give way.',
    'Priority road': 'Keep a steady speed and stay alert at side roads for vehicles pulling out.',
    'Yield': 'Slow down early, look both ways and be ready to stop until there is a safe gap.',
    'Stop': 'Brake smoothly, stop fully at the line even if the road looks empty, then look left, right and left again.',
    'No vehicles': 'Do not drive in. Look early for another route.',
    'Vehicles over 3.5 metric tons prohibited': "Check your vehicle's weight. If it is over the limit, reroute before reaching the sign.",
    'No entry': 'Do not turn in, as you could meet oncoming traffic. Find another route.',
    'General caution': 'Ease off the accelerator, scan the road ahead and be ready to brake.',
    'Dangerous curve to the left': 'Slow down before the bend, not in it, and stay well within your lane.',
    'Dangerous curve to the right': 'Slow down before the bend, not in it, and stay well within your lane.',
    'Double curve': 'Reduce speed before the first bend and hold it until you are through the second.',
    'Bumpy road': 'Slow down, hold the steering wheel firmly and avoid sudden braking on the bumps.',
    'Slippery road': 'Reduce speed, leave a longer gap and brake and steer gently.',
    'Road narrows on the right': "Slow down, check your mirrors and merge early. Give way if there isn't room for both.",
    'Road work': 'Slow down, follow temporary signs and watch for workers and machinery.',
    'Traffic signals': "Be ready to stop. Don't speed up to beat a changing light.",
    'Pedestrians': 'Slow down, scan both pavements and be ready to stop for anyone crossing.',
    'Children crossing': 'Drive slowly and expect a child to step out suddenly, especially from between parked cars.',
    'Bicycles crossing': 'Look for cyclists before turning and give them plenty of space.',
    'Beware of ice/snow': 'Slow right down, double your usual gap and avoid sharp braking or steering.',
    'Wild animals crossing': 'Slow down, especially at dawn, dusk and night. Brake firmly rather than swerving.',
    'End of all speed and passing limits': "Don't rush. General road rules still apply, so overtake only when it is clearly safe.",
    'Turn right ahead': 'Signal right early, slow down and check your mirrors and blind spot.',
    'Turn left ahead': 'Signal left early, slow down and check your mirrors and blind spot.',
    'Ahead only': "Get into the correct lane early and don't turn here.",
    'Go straight or right': 'Choose your lane early and signal if you are turning right.',
    'Go straight or left': 'Choose your lane early and signal if you are turning left.',
    'Keep right': 'Move right smoothly after checking your mirrors, and pass the obstacle on that side.',
    'Keep left': 'Move left smoothly after checking your mirrors, and pass the obstacle on that side.',
    'Roundabout mandatory': 'Slow down, give way as local rules require and signal before you exit.',
    'End of no passing': 'Overtaking may resume, but only with a clear view and enough room.',
    'End of no passing by vehicles over 3.5 metric tons': 'Heavy vehicles may overtake again, so check mirrors and allow for trucks moving out.',
}

def get_tip(sign_name):
    return sign_tips.get(sign_name, "Slow down, read the sign carefully and follow its instruction.")

# --------------------------------------------------
# 5. IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((48, 48), Image.Resampling.BILINEAR)

    image_array = np.asarray(image, dtype=np.float32)
    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# --------------------------------------------------
# 6. APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">AI-powered road sign intelligence</div>
    <h1>SignSight</h1>
    <p>
        Understand the road signs around you. Upload a traffic sign image
        and let our CNN-based recognition system identify its meaning,
        helping you learn more about road safety.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 7. IMAGE UPLOAD
# --------------------------------------------------

st.markdown('<div class="section-heading">Identify a Traffic Sign</div>',
            unsafe_allow_html=True)

st.markdown(
    '<div class="section-subheading">Upload a clear image of a traffic sign to get started.</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        # --------------------------------------------------
        # 8. PREDICTION
        # --------------------------------------------------

        with st.spinner("Analysing your traffic sign..."):

            processed_image = preprocess_image(image)

            predictions = model.predict(
                processed_image,
                verbose=0
            )[0]

            predicted_class = int(np.argmax(predictions))
            confidence = float(predictions[predicted_class])

            top_indices = np.argsort(predictions)[-3:][::-1]

        st.divider()

        # --------------------------------------------------
        # 9. RESULTS
        # --------------------------------------------------

        image_column, result_column = st.columns([2, 3], gap="large")

        with image_column:
            st.markdown('<div class="section-heading">Your Image</div>',
                        unsafe_allow_html=True)
            st.image(image, width=420)

        with result_column:
            st.markdown('<div class="section-heading">Recognition Results</div>',
                        unsafe_allow_html=True)

            for rank, index in enumerate(top_indices, start=1):
                # works whether class_names.json is a list or a {"0": "name"} dictionary
                if isinstance(class_names, dict):
                    sign_name = class_names[str(int(index))]
                else:
                    sign_name = class_names[int(index)]

                score = float(predictions[index]) * 100
                card_class = "result-card best-card" if rank == 1 else "result-card"
                rank_text = "Top match" if rank == 1 else f"Rank {rank}"

                # only the top ranked sign gets a description and a driving tip
                description = ""
                if rank == 1:
                    description = (
                        f'<div class="sign-description">{get_explanation(sign_name)}</div>'
                        f'<div class="driver-tip"><b>Driving tip</b>{get_tip(sign_name)}</div>'
                    )

                st.markdown(
                    f'<div class="{card_class}">'
                    f'<div class="rank-label">{rank_text}</div>'
                    f'<div class="sign-name">{sign_name}</div>'
                    f'{description}'
                    f'<div class="confidence-label">Confidence: {score:.2f}%</div>'
                    f'<div class="confidence-track">'
                    f'<div class="confidence-fill" style="width:{score:.2f}%"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )

        # --------------------------------------------------
        # 10. INFORMATION NOTE
        # --------------------------------------------------

        st.markdown("""
        <div class="info-footer">
            <b>About this result</b><br>
            SignSight uses a Convolutional Neural Network (CNN) to classify
            uploaded traffic sign images into one of 43 categories.
            Confidence scores represent the model's predicted probabilities,
            not a guarantee that the classification is correct.
            This application classifies an uploaded image; it does not detect
            or locate signs within full road scenes.
        </div>
        """, unsafe_allow_html=True)

    except Exception as error:
        st.error(f"Unable to process this image: {error}")

else:

    st.markdown("""
    <div class="upload-placeholder">
        <h3>Ready to identify a traffic sign?</h3>
        <p>Upload a JPG, JPEG, or PNG image using the uploader above.</p>
        <p style="font-size: 15px; color: #94a3b8;">
            For best results, use an image where one traffic sign is clearly visible.
        </p>
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.markdown("""
<div style="text-align:center; padding:25px 0 5px 0; color:#90a5bf; font-size:15px; letter-spacing:1px;">
    SignSight · CNN-Based Traffic Sign Recognition System
</div>
""", unsafe_allow_html=True)
