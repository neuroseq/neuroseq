"""Build the slide deck for the substrate-agnostic refactor.

Usage: python build_pptx.py <diagram png dir> <output.pptx>
(needs python-pptx; the PNGs come from diagrams/*.dot, see README.txt)
"""

import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches
from pptx.util import Pt

PNG = Path(sys.argv[1])
OUT = Path(sys.argv[2])

HEAD = "Cambria"
BODY = "Calibri"
DARK = "13232E"
INK = "1F2933"
MUTED = "5B6770"
CARD = "F3F5F7"
AMBER = "E8A33D"
WHITE = "FFFFFF"
SUB = {  # substrate: (strong, tint)
    "brian2": ("3D7DCA", "D6E6F7"),
    "python": ("2A9D8F", "D5F0EC"),
    "bss2": ("8A63D2", "E7DDF5"),
    "slice": ("4F9D4A", "DDF2D8"),
    "recorded": ("7A848B", "ECECEC"),
    "core": ("C98A1E", "FFF4D6"),
    "alert": ("C0504D", "FDE2E2"),
}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def rgb(h):
    return RGBColor.from_string(h)


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(color)


def text(
    slide,
    x,
    y,
    w,
    h,
    runs,
    *,
    size=16,
    color=INK,
    font=BODY,
    bold=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    italic=False,
    name=None,
):
    """runs: str, or list of paragraphs; each paragraph str or list of (text, bold)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        parts = para if isinstance(para, list) else [(para, bold)]
        for t, b in parts:
            r = p.add_run()
            r.text = t
            r.font.size = Pt(size)
            r.font.bold = b
            r.font.italic = italic
            r.font.name = font
            r.font.color.rgb = rgb(color)
    return tb


def box(
    slide,
    x,
    y,
    w,
    h,
    fill,
    *,
    line=None,
    shape=MSO_SHAPE.ROUNDED_RECTANGLE,
    radius=0.08,
):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def dot(slide, x, y, d, fill, label="", *, size=16, color=WHITE):
    s = box(slide, x, y, d, d, fill, shape=MSO_SHAPE.OVAL)
    if label:
        tf = s.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.name = BODY
        r.font.color.rgb = rgb(color)
    return s


def picture(slide, png, x, y, w, h):
    """Fit png inside the box, centred, keeping its aspect ratio."""
    iw, ih = Image.open(PNG / png).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(
        str(PNG / png),
        Inches(x + (w - pw) / 2),
        Inches(y + (h - ph) / 2),
        Inches(pw),
        Inches(ph),
    )


def title(slide, t, sub=None):
    text(
        slide,
        0.6,
        0.35,
        12.1,
        0.8,
        t,
        size=34,
        font=HEAD,
        bold=True,
        color=INK,
        name="Title",
    )
    if sub:
        text(slide, 0.6, 1.1, 12.1, 0.45, sub, size=16, color=MUTED, italic=True)


def footer(slide, n, dark=False):
    text(
        slide,
        11.9,
        7.0,
        0.9,
        0.3,
        str(n),
        size=10,
        color=("9AA5AE" if dark else MUTED),
        align=PP_ALIGN.RIGHT,
    )


def card(
    slide, x, y, w, h, head, body, key="core", *, num=None, head_size=17, body_size=14
):
    strong, tint = SUB[key]
    box(slide, x, y, w, h, tint)
    tx = x + 0.25
    if num is not None:
        dot(slide, x + 0.22, y + 0.22, 0.5, strong, str(num), size=15)
        tx = x + 0.9
    text(
        slide,
        tx,
        y + 0.18,
        w - (tx - x) - 0.2,
        0.5,
        head,
        size=head_size,
        bold=True,
        color=INK,
    )
    if body:
        text(
            slide,
            x + 0.25,
            y + 0.78,
            w - 0.45,
            h - 0.9,
            body,
            size=body_size,
            color=INK,
        )


slides = []


def new(notes, dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, DARK if dark else WHITE)
    s.notes_slide.notes_text_frame.text = notes
    slides.append(s)
    footer(s, len(slides), dark)
    return s


# 1 ── Title ────────────────────────────────────────────────────────────────
s = new(
    "NeuroSeq's manuscript claims one protocol, one routine and one analysis work on any neural "
    "network. This deck explains how the code will be restructured so that claim is its backbone.",
    dark=True,
)
for i, k in enumerate(("brian2", "python", "bss2", "slice", "recorded")):
    dot(s, 0.9 + i * 0.55, 1.5, 0.38, SUB[k][0])
text(
    s,
    0.85,
    2.2,
    11.5,
    1.8,
    "One interface for every neural network",
    size=48,
    font=HEAD,
    bold=True,
    color=WHITE,
)
text(
    s,
    0.9,
    4.15,
    11,
    0.6,
    "NeuroSeq substrate-agnostic refactor",
    size=24,
    color="CADCE6",
)
text(
    s,
    0.9,
    5.9,
    11,
    0.4,
    "Models · neuromorphic chips · living tissue — controlled the same way",
    size=16,
    color="9AA5AE",
    italic=True,
)
text(s, 0.9, 6.35, 11, 0.4, "Plan summary · 1 December 2026", size=14, color="9AA5AE")

# 2 ── In one slide ─────────────────────────────────────────────────────────
s = new(
    "Five ideas carry the whole refactor. A project holds any number of networks from any "
    "substrate. Every network exposes the same five things. Input is written once as drive from "
    "0 to 1 and each network translates it. Every readout is stored with its origin. Brian2 becomes "
    "one substrate among others; only one package imports it."
)
title(s, "The refactor in five ideas")
ideas = [
    ("Many networks", "any number, any substrate, per project", "slice"),
    ("Same five things", "every network, same interface", "core"),
    ("Drive 0 – 1", "write input once; each network translates", "bss2"),
    ("Data keeps its origin", "network · protocol · window", "python"),
    ("Brian2 = one substrate", "no longer built into the core", "brian2"),
]
for i, (h, b, k) in enumerate(ideas):
    x = 0.6 + i * 2.47
    box(s, x, 1.9, 2.27, 4.3, SUB[k][1])
    dot(s, x + 0.78, 2.25, 0.7, SUB[k][0], str(i + 1), size=20)
    text(
        s,
        x + 0.15,
        3.25,
        1.97,
        1.0,
        h,
        size=19,
        bold=True,
        align=PP_ALIGN.CENTER,
        font=HEAD,
    )
    text(s, x + 0.15, 4.35, 1.97, 1.6, b, size=14, color=MUTED, align=PP_ALIGN.CENTER)

# 3 ── Today ────────────────────────────────────────────────────────────────
s = new(
    "Today every project carries exactly one Brian2 model, even slice-only ones. Biological data "
    "sits as loose fields on the project. Routines talk to three different host interfaces and "
    "switch on target strings. Simulated data is a live view of Brian2 monitors, not stored data, "
    "and data groups do not record which network or protocol produced them."
)
title(s, "Today: Brian2 at the centre")
picture(s, "01_before.png", 0.5, 1.4, 7.4, 5.6)
pains = [
    ("New substrate = touch everything", "alert"),
    ("Same value, different meaning", "alert"),
    ("Simulated ≠ stored data", "alert"),
    ("Results lose their origin", "alert"),
]
for i, (t, k) in enumerate(pains):
    y = 1.7 + i * 1.25
    box(s, 8.3, y, 4.45, 1.0, SUB[k][1])
    dot(s, 8.5, y + 0.25, 0.5, SUB[k][0], "!", size=18)
    text(s, 9.15, y + 0.1, 3.5, 0.8, t, size=17, bold=True, anchor=MSO_ANCHOR.MIDDLE)

# 4 ── Target ───────────────────────────────────────────────────────────────
s = new(
    "Defining a network stays substrate-specific: equations, chip configuration, field of view. "
    "Controlling and observing it is shared. A project holds networks plus three shared things: "
    "the protocol library, the run log and links between networks. Designers, routines, analyses "
    "and views only ever see the shared interface."
)
title(s, "Target: many networks, one interface")
picture(s, "02_target.png", 0.5, 1.35, 7.6, 5.85)
text(
    s,
    8.6,
    2.2,
    4.2,
    0.5,
    "Setting up",
    size=20,
    bold=True,
    font=HEAD,
    color=SUB["slice"][0],
)
text(s, 8.6, 2.7, 4.2, 0.9, "substrate-specific", size=17, color=MUTED)
text(
    s,
    8.6,
    3.9,
    4.2,
    0.5,
    "Control & readout",
    size=20,
    bold=True,
    font=HEAD,
    color=SUB["core"][0],
)
text(s, 8.6, 4.4, 4.2, 0.9, "shared by all", size=17, color=MUTED)

# 5 ── Five things ──────────────────────────────────────────────────────────
s = new(
    "Every network answers five questions in the same way. The table shows what each answer "
    "looks like for a Brian2 model, the BrainScaleS-2 chip and a slice field of view."
)
title(s, "Five things every network offers")
rows = [
    ("Neurons", "group + index", "chip neuron", "Cellpose cell"),
    (
        "Capabilities",
        "any port · any monitor",
        "spikes / currents · ≤2 voltages",
        "light ≥ 1 spiral · ΔF/F",
    ),
    ("Calibration", "gain per input", "max current / weight", "target laser power"),
    ("Clock", "continues · rewindable", "fresh every run", "continues · no rewind"),
    ("Compile · submit", "simulate window", "run on chip", "holography + imaging"),
]
cols = [("", None), ("Brian2", "brian2"), ("BrainScaleS-2", "bss2"), ("Slice", "slice")]
cw = [2.6, 3.15, 3.15, 3.15]
x0, y0, rh = 0.6, 1.55, 0.92
cx = [x0]
for w_ in cw[:-1]:
    cx.append(cx[-1] + w_ + 0.1)
for j, (c, col_key) in enumerate(cols):
    if col_key:
        box(s, cx[j], y0, cw[j], 0.65, SUB[col_key][0])
        text(
            s,
            cx[j],
            y0,
            cw[j],
            0.65,
            c,
            size=18,
            bold=True,
            color=WHITE,
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )
for i, r in enumerate(rows):
    y = y0 + 0.75 + i * (rh + 0.08)
    box(s, cx[0], y, cw[0], rh, SUB["core"][1])
    text(
        s,
        cx[0] + 0.15,
        y,
        cw[0] - 0.2,
        rh,
        r[0],
        size=17,
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )
    for j in (1, 2, 3):
        box(s, cx[j], y, cw[j], rh, CARD)
        text(
            s,
            cx[j] + 0.12,
            y,
            cw[j] - 0.24,
            rh,
            r[j],
            size=15,
            anchor=MSO_ANCHOR.MIDDLE,
            align=PP_ALIGN.CENTER,
        )

# 6 ── Run flow ─────────────────────────────────────────────────────────────
s = new(
    "Every run takes the same path, whether a person presses Run or a routine needs its next "
    "block. General checks first, then the adapter checks substrate limits and converts drive to "
    "native units. Errors stop the run; warnings are shown once and the user decides; routines log "
    "warnings instead of asking. The readout is stored in the run log with provenance: network, "
    "stim arrays and their content hash, window, accepted warnings."
)
title(s, "One run path for every network")
picture(s, "04_run.png", 0.5, 1.3, 6.2, 5.95)
steps = [
    ("Compile", "check + translate to native units", "core"),
    ("Report", "errors stop · warnings asked once", "alert"),
    ("Submit", "async · progress · cancel", "brian2"),
    ("Store", "run log + provenance", "slice"),
]
for i, (h, b, k) in enumerate(steps):
    card(s, 7.2, 1.45 + i * 1.42, 5.55, 1.25, h, b, k, num=i + 1, body_size=15)

# 7 ── Drive & calibration ──────────────────────────────────────────────────
s = new(
    "A portable protocol says how strongly to drive each channel, 0 off and 1 full. Each network "
    "holds a calibration that turns drive into its own units. Existing projects migrate safely: "
    "arrays already between 0 and 1 keep their numbers with gain 1, so simulations and SysCon2 laser "
    "power are unchanged; only arrays above 1 are rescaled; negative currents stay native and are "
    "never clipped."
)
title(
    s,
    "Same input on every network",
    "drive 0 – 1  →  each network's calibration  →  native units",
)
picture(s, "05_calibration.png", 0.6, 1.75, 12.1, 2.7)
mig = [
    ("Values 0 – 1", "relabelled · numbers unchanged", "slice"),
    ("Values above 1", "rescaled · gain stored", "core"),
    ("Negative values", "stay native · never clipped", "alert"),
]
text(s, 0.6, 4.6, 6, 0.4, "Migrating existing projects", size=18, bold=True, font=HEAD)
for i, (h, b, k) in enumerate(mig):
    card(s, 0.6 + i * 4.1, 5.15, 3.9, 1.6, h, b, k, body_size=15)

# 8 ── Time & state ─────────────────────────────────────────────────────────
s = new(
    "Every network has its own clock. The first run delivers the protocol from time zero, later "
    "runs continue where the last ended. Networks declare what happens between runs. BrainScaleS-2 "
    "runs 1000 times faster; results are stored in biological time. Restoring a Brian2 checkpoint "
    "overwrites later results as today, but first offers to keep a copy; routines skip the question. "
    "A network whose software is missing loads as unavailable and keeps its data intact."
)
title(s, "Time, state and rewinding")
st = [
    ("Brian2", "carries over · rewind to checkpoint", "brian2"),
    ("Python model", "declared by the model", "python"),
    ("BrainScaleS-2", "fresh each run · ×1000 speed", "bss2"),
    ("Slice", "carries over · no rewind", "slice"),
]
for i, (h, b, k) in enumerate(st):
    card(s, 0.6 + i * 3.1, 1.5, 2.9, 1.75, h, b, k, body_size=15)
picture(s, "06_lifecycle.png", 0.6, 3.55, 7.9, 2.3)
box(s, 8.9, 3.6, 3.85, 2.6, SUB["core"][1])
text(s, 9.1, 3.75, 3.5, 0.5, "Restoring a checkpoint", size=17, bold=True)
text(
    s,
    9.1,
    4.3,
    3.5,
    1.8,
    ["Later runs overwrite, as today", "New: offers to keep a copy first"],
    size=15,
)
text(
    s,
    0.6,
    6.05,
    7.9,
    0.5,
    'Missing software → network "unavailable", data kept',
    size=14,
    color=MUTED,
    italic=True,
)

# 9 ── Neuron identity ──────────────────────────────────────────────────────
s = new(
    "A stim array column is a channel, not a neuron. A binding connects channels to the neurons of "
    "one network. Models use identity. A slice binds through its Cellpose segmentation. This is the "
    "manuscript's neuronal ID matching, now owned by each network, so two slices keep two independent "
    "segmentations."
)
title(s, "Which neuron is which")
lanes = [
    ("Brian2", "channel 3", "binding: identity", "neuron 3", "brian2"),
    ("Slice", "channel 3", "binding: Cellpose", "cell #47 in this FOV", "slice"),
]
for i, (lab, a, b, c, k) in enumerate(lanes):
    y = 2.0 + i * 2.2
    text(
        s, 0.6, y + 0.35, 1.8, 0.6, lab, size=20, bold=True, font=HEAD, color=SUB[k][0]
    )
    for j, (t, fill) in enumerate(((a, CARD), (b, SUB[k][1]), (c, CARD))):
        x = 2.6 + j * 3.6
        box(s, x, y, 3.0, 1.3, fill)
        text(
            s,
            x,
            y,
            3.0,
            1.3,
            t,
            size=18,
            bold=(j == 1),
            align=PP_ALIGN.CENTER,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        if j < 2:
            arr = s.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(x + 3.07),
                Inches(y + 0.45),
                Inches(0.45),
                Inches(0.4),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = rgb(MUTED)
            arr.line.fill.background()
text(
    s,
    2.6,
    6.35,
    10,
    0.5,
    "Each network owns its own ID matching",
    size=16,
    color=MUTED,
    italic=True,
)

# 10 ── Slice ───────────────────────────────────────────────────────────────
s = new(
    "One slice seen through one field of view is one network; a second field of view is a second, "
    "linked network. Inside: holography as actuator, ScanImage as sensor, extraction to ΔF/F and "
    "inferred spikes. The rig's devices belong to the application and are lent to one run at a time. "
    "Direct mode runs everything automatically; hand-off mode writes the .seq file and waits, maybe "
    "for days, for the matching recording; none means recorded data only."
)
title(s, "A slice is a network", "one slice + one field of view")
picture(s, "07_slice.png", 0.5, 1.6, 5.6, 5.6)
modes = [
    ("Direct", "upload · record · extract", "slice"),
    ("Hand-off", ".seq for the rig · wait for import", "core"),
    ("None", "recorded data only", "recorded"),
]
for i, (h, b, k) in enumerate(modes):
    card(s, 6.6, 1.75 + i * 1.6, 6.15, 1.4, h, b, k, num=i + 1, body_size=15)

# 11 ── Routines ────────────────────────────────────────────────────────────
s = new(
    "Rheobase, STDP window and STDP synaptic tuning use only the shared interface. Instead of three "
    "hard-coded targets, the routine lists the project's networks; unsuitable ones are shown disabled "
    "with the reason. Limits such as shortest pulse come from capabilities, and drive values show "
    "their native meaning as a hint. Only the waiting time differs: milliseconds on the chip, seconds "
    "in Brian2, minutes on a slice. A test runs rheobase on networks that keep state and on ones that "
    "reset, proving the manuscript's claim in code."
)
title(s, "Closed-loop routines on any network")
picture(s, "08_routine.png", 0.5, 1.3, 5.4, 5.95)
rr = [
    ("Pick a network", "not a hard-coded target", "core"),
    ("Limits from capabilities", "pulse · resolution · drive hint", "brian2"),
    ("Only waiting differs", "ms chip · s model · min slice", "bss2"),
    ("Proven by test", "stateful and resetting networks", "slice"),
]
for i, (h, b, k) in enumerate(rr):
    card(s, 6.4, 1.45 + i * 1.42, 6.35, 1.25, h, b, k, num=i + 1, body_size=15)

# 12 ── Links ───────────────────────────────────────────────────────────────
s = new(
    "Because all networks share one interface they can be related and combined. Same tissue links "
    "two fields of view through the cells seen in both. A twin is a model mirroring a slice, with an "
    "observation model producing simulated calcium signals. Broadcast runs one protocol on several "
    "networks and lines up the results, the manuscript's Figure 3 as a feature. Cross-network control "
    "reads one network and writes the next block of another; block-based, so the delay is the block "
    "length plus delivery time."
)
title(s, "Connecting networks")
picture(s, "09_links.png", 0.5, 1.4, 6.6, 3.0)
ln = [
    ("Same tissue", "two FOVs, shared cells", "slice"),
    ("Twin", "model mirrors a slice", "brian2"),
    ("Broadcast", "one protocol, many networks", "bss2"),
    ("Cross-control", "read one, drive another", "core"),
]
for i, (h, b, k) in enumerate(ln):
    col, row = i % 2, i // 2
    card(s, 7.5 + col * 2.7, 1.5 + row * 2.6, 2.55, 2.35, h, b, k, body_size=15)
box(s, 0.6, 4.8, 6.4, 1.6, SUB["brian2"][1])
text(
    s,
    0.8,
    4.95,
    6.0,
    1.3,
    [
        [("Twins see what the rig sees", True)],
        "spikes → simulated ΔF/F, same data shape as the slice",
    ],
    size=16,
)

# 13 ── Layers ──────────────────────────────────────────────────────────────
s = new(
    "A new core package holds the shared interface and depends on neither Qt nor Brian2. Each "
    "substrate has its own package implementing it, found at run time through a registry, and new "
    "substrates can arrive as plugins. Four rules are enforced by tests on every change."
)
title(s, "How the code is organised")
picture(s, "10_layers.png", 0.5, 1.3, 7.0, 5.95)
rules = [
    "core: no Qt, no Brian2",
    "substrates never import each other",
    "only substrates/brian2 imports Brian2",
    "features reach substrates via core",
]
text(s, 8.0, 1.5, 4.8, 0.5, "Rules enforced by tests", size=19, bold=True, font=HEAD)
for i, rule in enumerate(rules):
    y = 2.15 + i * 0.95
    dot(s, 8.0, y + 0.1, 0.5, SUB["core"][0], str(i + 1), size=15)
    text(s, 8.65, y, 4.1, 0.75, rule, size=16, anchor=MSO_ANCHOR.MIDDLE)
box(s, 8.0, 6.05, 4.75, 0.85, SUB["python"][1])
text(
    s,
    8.2,
    6.05,
    4.4,
    0.85,
    "New substrate = one plugin package",
    size=16,
    bold=True,
    anchor=MSO_ANCHOR.MIDDLE,
)

# 14 ── Decisions ───────────────────────────────────────────────────────────
s = new(
    "Seven decisions were taken before the plan was written; the handouts must not re-open them."
)
title(s, "Decisions taken")
dec = [
    ("Biology", "1 slice + 1 FOV = 1 network", "slice"),
    ("Amplitude", "drive 0 – 1 + calibration", "core"),
    ("Data", "lives in the project run log", "python"),
    ("Control", "block-based, no streaming", "recorded"),
    ("Links", "twins & cross-control in scope", "bss2"),
    ("Brian2 count", "max one per project", "brian2"),
    ("Brian2 role", "one substrate among others", "brian2"),
]
for i, (h, b, k) in enumerate(dec):
    col, row = i % 4, i // 4
    card(s, 0.6 + col * 3.07, 1.55 + row * 2.75, 2.9, 2.5, h, b, k, body_size=16)

# 15 ── Phases ──────────────────────────────────────────────────────────────
s = new(
    "Twelve phases on branch substrate_agnostic_refactor, each with an instruction file in "
    ".ai_dev/handoffs. The first three change nothing users can see. Phase 04 makes Brian2 a "
    "network and adds one folder per network to project files. Then Python models, calibration, "
    "BrainScaleS-2 and the slice become networks; routines unify; the main window gets a Networks "
    "pane; links and recorded networks come last."
)
title(s, "Twelve phases")
picture(s, "11_phases.png", 0.5, 1.3, 3.6, 5.95)
ph = [
    ("01", "numpy & Brian2 confinement", "recorded"),
    ("02", "core interface", "core"),
    ("03", "Brian2 package move", "brian2"),
    ("04", "Brian2 network + file v3", "brian2"),
    ("05", "Python models", "python"),
    ("06", "drive & calibration", "core"),
    ("07", "BrainScaleS-2", "bss2"),
    ("08", "slice", "slice"),
    ("09", "unified routines", "recorded"),
    ("10", "Networks pane", "core"),
    ("11", "links & twins", "recorded"),
    ("12", "recorded networks & docs", "recorded"),
]
for i, (n, t, k) in enumerate(ph):
    col, row = i // 6, i % 6
    x, y = 4.5 + col * 4.25, 1.45 + row * 0.95
    box(s, x, y, 4.05, 0.8, SUB[k][1])
    dot(s, x + 0.12, y + 0.12, 0.56, SUB[k][0], n, size=13)
    text(s, x + 0.8, y, 3.2, 0.8, t, size=16, anchor=MSO_ANCHOR.MIDDLE)

# 16 ── Safety net ──────────────────────────────────────────────────────────
s = new(
    "Before anything changes, phase 01 freezes reference project files written by today's version, "
    "with fingerprints of their data. Every later phase must open them and reproduce the same data, "
    "except where a phase explicitly lists a change. Brian2 runs must stay identical number for number."
)
title(s, "Safety net")
for i, (big, small, k) in enumerate(
    [
        ("4", "frozen reference projects", "core"),
        ("12", "phases must reopen them", "slice"),
        ("0", "unlisted differences allowed", "alert"),
    ]
):
    x = 0.8 + i * 4.1
    box(s, x, 1.9, 3.7, 3.2, SUB[k][1])
    text(
        s,
        x,
        2.1,
        3.7,
        1.6,
        big,
        size=72,
        bold=True,
        font=HEAD,
        color=SUB[k][0],
        align=PP_ALIGN.CENTER,
    )
    text(s, x + 0.2, 3.85, 3.3, 1.0, small, size=17, align=PP_ALIGN.CENTER)
text(
    s,
    0.8,
    5.6,
    11.8,
    0.8,
    "Brian2 results identical, number for number",
    size=24,
    bold=True,
    font=HEAD,
    color=INK,
    align=PP_ALIGN.CENTER,
)

# 17 ── Users notice ────────────────────────────────────────────────────────
s = new(
    "What users will notice: simulated data is stored like any other data, in a group named after the "
    "network. Trimming a stim array no longer hides simulated data. Restoring a checkpoint offers to "
    "keep a copy. A run can be undone like other data edits, without rewinding the model. Slice-only "
    "projects no longer carry an empty Brian2 model. For one release, new files also contain the old "
    "Brian2 layout so older versions don't silently drop the model."
)
title(s, "What users will notice")
un = [
    ("Simulated data stored", "group named after the network", "brian2"),
    ("Trim keeps data", "stored data stays", "brian2"),
    ("Restore offers a copy", "nothing lost by accident", "core"),
    ("Runs can be undone", "model is not rewound", "core"),
    ("No empty model", "slice-only projects stay clean", "slice"),
    ("Old versions still read", "new files, for one release", "recorded"),
]
for i, (h, b, k) in enumerate(un):
    col, row = i % 3, i // 3
    card(
        s,
        0.6 + col * 4.1,
        1.55 + row * 2.75,
        3.9,
        2.5,
        h,
        b,
        k,
        num=i + 1,
        head_size=16,
        body_size=15,
    )

# 18 ── Risks ───────────────────────────────────────────────────────────────
s = new(
    "Risks and how the plan handles them. Stored simulation data uses more memory: only each run's "
    "window, single precision, warnings for very large readouts, undo keeps only what a run overwrote. "
    "Synapse matrices are huge for large networks: they keep today's size cap and the readout says so. "
    "Negative currents stay native and are never clipped; whether to add signed drive is open. Hardware "
    "code is Qt-based but the core is not; results always come back on the owning thread. Devices are "
    "lent to one run at a time. Missing software loads networks as unavailable with data kept."
)
title(s, "Risks and how they are handled")
rk = [
    ("Memory", "only the run window · lean undo"),
    ("Synapse matrices", "size cap kept · noted"),
    ("Negative currents", "stay native · open question"),
    ("Qt vs core", "results on owning thread"),
    ("Two tabs, one rig", "devices lent per run"),
    ("Missing software", '"unavailable", data kept'),
]
for i, (h, b) in enumerate(rk):
    col, row = i % 3, i // 3
    x, y = 0.6 + col * 4.1, 1.55 + row * 2.75
    box(s, x, y, 3.9, 2.5, CARD)
    text(s, x + 0.25, y + 0.2, 3.4, 0.5, h, size=18, bold=True, color=SUB["alert"][0])
    text(s, x + 0.25, y + 0.85, 3.4, 1.4, b, size=16)

# 19 ── Glossary ────────────────────────────────────────────────────────────
s = new("Reference: the terms used throughout the plan and the handouts.")
title(s, "Glossary")
gl = [
    ("Substrate", "what a network is made of"),
    ("Adapter", "makes a substrate look like a network"),
    ("Block", "a time window delivered in one go"),
    ("Drive", "strength 0 – 1, no unit"),
    ("Calibration", "drive → native units"),
    ("Binding", "channel → neuron"),
    ("Capabilities", "what can be driven / observed"),
    ("Compile report", "errors · warnings · notes"),
    ("Readout", "data a run returns, with kinds"),
    ("Run log", "data groups with provenance"),
    ("Session group", "all runs of one network"),
]
for i, (t, d) in enumerate(gl):
    col, row = i // 6, i % 6
    x, y = 0.6 + col * 6.2, 1.5 + row * 0.92
    box(s, x, y, 5.9, 0.78, CARD)
    text(s, x + 0.2, y, 2.0, 0.78, t, size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 2.25, y, 3.55, 0.78, d, size=15, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)

# 20 ── Close ───────────────────────────────────────────────────────────────
s = new(
    "Next step: implement phase 01. All handouts and this summary live on branch "
    "substrate_agnostic_refactor under .ai_dev.",
    dark=True,
)
text(
    s,
    0.85,
    2.0,
    11.5,
    1.2,
    "Next: phase 01",
    size=48,
    font=HEAD,
    bold=True,
    color=WHITE,
)
text(
    s,
    0.9,
    3.3,
    11,
    0.6,
    "numpy & Brian2 confinement · reference projects frozen",
    size=22,
    color="CADCE6",
)
text(
    s,
    0.9,
    5.3,
    11.5,
    1.0,
    [
        "branch  substrate_agnostic_refactor",
        "plans   .ai_dev/handoffs/substrate_agnostic_*.txt",
    ],
    size=16,
    color="9AA5AE",
    font="Courier New",
)
for i, k in enumerate(("brian2", "python", "bss2", "slice", "recorded")):
    dot(s, 0.9 + i * 0.55, 1.3, 0.38, SUB[k][0])

prs.save(OUT)
print("wrote", OUT, len(slides), "slides")
