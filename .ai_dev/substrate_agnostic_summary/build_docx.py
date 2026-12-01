"""Build the human-readable architecture summary (.docx) for the substrate-agnostic refactor."""

import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm
from docx.shared import Pt
from docx.shared import RGBColor

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])

FONT = "Arial"
INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5B, 0x67, 0x70)
ACCENT = RGBColor(0x8A, 0x5A, 0x00)
HEADER_FILL = "E9EDF1"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.2)
CONTENT_W = 21.0 - 4.6

styles = doc.styles
normal = styles["Normal"]
normal.font.name = FONT
normal.font.size = Pt(11)
normal.font.color.rgb = INK
normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

for name, size, before, after in (
    ("Title", 26, 0, 6),
    ("Heading 1", 17, 18, 6),
    ("Heading 2", 13, 12, 4),
):
    st = styles[name]
    st.font.name = FONT
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = INK
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), FONT)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(theme_attr)) is not None:
            del rf.attrib[qn(theme_attr)]
    pf = st.paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(before), Pt(after), True

for list_style in ("List Bullet", "List Number"):
    styles[list_style].font.name = FONT
    styles[list_style].font.size = Pt(11)
    styles[list_style].paragraph_format.space_after = Pt(3)

fig_no = [0]


def para(
    text="",
    *,
    bold_lead=None,
    italic=False,
    color=None,
    size=None,
    align=None,
    after=None,
):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if color is not None:
        r.font.color.rgb = color
    if size is not None:
        r.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def bullets(items, style="List Bullet"):
    for item in items:
        p = doc.add_paragraph(style=style)
        if isinstance(item, tuple):
            r = p.add_run(item[0])
            r.bold = True
            p.add_run(item[1])
        else:
            p.add_run(item)


def figure(png, caption, width_cm=None):
    fig_no[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(HERE / png), width=Cm(width_cm or CONTENT_W))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {fig_no[0]}. ")
    r.bold = True
    r.font.size = Pt(9.5)
    r.font.color.rgb = MUTED
    r2 = c.add_run(caption)
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = MUTED
    c.paragraph_format.space_after = Pt(10)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def table(header, rows, widths_cm):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        shade(cell, HEADER_FILL)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(val)
            r.font.size = Pt(10)
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for i, w in enumerate(widths_cm):
        t.columns[i].width = Cm(w)
    grid = t._tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths_cm[i] * 567)))
    keep_together = len(rows) <= 8
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trPr.append(cs)
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(2)
                if keep_together and ri < len(t.rows) - 1:
                    p.paragraph_format.keep_with_next = True
    # repeat header row on page breaks
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def callout(title, text):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    cell.width = Cm(CONTENT_W)
    shade(cell, "FFF6DD")
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run(title + " ")
    r.bold = True
    r.font.color.rgb = ACCENT
    p.add_run(text)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_number_footer():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("NeuroSeq architecture summary · page ")
    r.font.size = Pt(9)
    r.font.color.rgb = MUTED
    run = p.add_run()
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), tag)
            run._r.append(fc)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            run._r.append(it)


page_number_footer()

# ── Title ────────────────────────────────────────────────────────────────────
doc.add_paragraph("NeuroSeq: one interface for every neural network", style="Title")
para(
    "How the software will be restructured so that models, neuromorphic chips and living tissue are controlled the same way",
    color=MUTED,
    size=13,
    after=4,
)
para(
    "Summary of the substrate-agnostic refactor plan · 1 December 2026",
    color=MUTED,
    size=10,
    after=14,
)

doc.add_heading("In one page", level=1)
para(
    "The NeuroSeq manuscript argues that the same input protocol, the same closed-loop routine and the same analysis "
    "should work on any neural network, whether it is simulated in Brian2, emulated on the BrainScaleS-2 chip, or a "
    "hippocampal slice imaged with ScanImage and stimulated holographically. Today's code delivers this for users, but "
    "its internal structure does not: Brian2 is built into the core of the program, and every other system is attached "
    "around it with its own conventions."
)
para("The refactor makes the manuscript's idea the backbone of the code:")
bullets(
    [
        (
            "A project holds any number of networks. ",
            "Each network comes from a substrate: a Brian2 model, a Python model, a BrainScaleS-2 chip, a slice field of view, or a recording.",
        ),
        (
            "Every network offers the same five things. ",
            "A list of its neurons, a description of what can be driven and observed, a calibration, a lifecycle, and one way to run input on it and get a readout back.",
        ),
        (
            "Input is written once, in a neutral unit. ",
            "Stimulus strength is a drive between 0 and 1. Each network translates drive into its own units: millivolts, milliwatts of laser power, or chip currents.",
        ),
        (
            "Everything recorded is kept with its origin. ",
            "Every readout is stored in the project's run log, together with the network, the protocol and the time window that produced it.",
        ),
        (
            "Brian2 becomes one substrate among others. ",
            "Only one package in the code will import Brian2. The rest of the program will not know which simulator or device it is talking to.",
        ),
    ]
)
para(
    "The work is split into twelve phases. Each phase leaves the software working, keeps old project files readable, "
    "and is checked by tests that compare scientific results before and after the change."
)

# ── Why ──────────────────────────────────────────────────────────────────────
doc.add_heading("1. Where the code stands today", level=1)
para(
    "Figure 1 shows the current structure. A project always contains exactly one Brian2 model, even when it only holds "
    "slice data. Biological information such as cell segmentations, calcium movies and laser power tables is stored as "
    "loose fields directly on the project. The three hardware and simulation targets are reached through three different "
    "interfaces, so each closed-loop routine has to contain separate code for each target."
)
figure(
    "01_before.png",
    "Today: Brian2 is built in, the other systems are attached around it, and routines switch between three different host interfaces.",
    13.5,
)
para("Four consequences follow:")
bullets(
    [
        (
            "Adding a new substrate is expensive. ",
            "Each routine dialog, the project file and the main window must learn about it separately.",
        ),
        (
            "The same protocol does not mean the same thing everywhere. ",
            "A stimulus value is a physical unit for Brian2 but a fraction of full power for the holography and the chip.",
        ),
        (
            "Simulated data is not real data. ",
            "It lives as a live view of Brian2's monitors, so it behaves differently from recorded data when saved, trimmed or compared.",
        ),
        (
            "Results lose their origin. ",
            "A data group does not record which network or which protocol produced it.",
        ),
    ]
)

# ── Core idea ────────────────────────────────────────────────────────────────
doc.add_heading("2. The new structure", level=1)
para(
    "The manuscript separates two things. Defining and setting up a network is substrate-specific: writing equations "
    "for Brian2, configuring the chip, or choosing a field of view on a slice. Controlling and observing a network is "
    "shared. The new structure follows that split exactly. Each substrate keeps its own setup tools, and all substrates "
    "share one control interface."
)
figure(
    "02_target.png",
    "Target: a project holds any number of networks of any kind, plus a shared protocol library, a run log and links between networks. Everything else talks to networks through one interface.",
    13.5,
)
doc.add_heading("The five things every network offers", level=2)
figure(
    "03_interface.png",
    "The shared interface and the adapters that implement it for each substrate.",
    12.5,
)
table(
    ["Part", "What it answers", "Brian2 model", "BrainScaleS-2", "Slice field of view"],
    [
        [
            "Neuron registry",
            "Which neurons exist, and where are they?",
            "Group and index",
            "Chip neuron number",
            "Cellpose cell outline and position",
        ],
        [
            "Capabilities",
            "What can be driven and what can be observed?",
            "Any input the equations use; any monitored variable",
            "Spike sources or constant currents; spikes for all, voltage for one or two neurons",
            "Light pulses of at least one spiral period; ΔF/F and inferred spikes",
        ],
        [
            "Calibration",
            "How much is full drive?",
            "A gain per input, in the model's units",
            "Maximum current or synaptic weight",
            "Target laser power per spot",
        ],
        [
            "Lifecycle and clock",
            "Is it ready, and where is network time?",
            "Continues from the last run; can rewind to checkpoints",
            "Every run starts fresh",
            "Continues; cannot rewind",
        ],
        [
            "Compile and submit",
            "Can this input run here, and what came back?",
            "Simulates the window",
            "Runs the window on the chip",
            "Fires the holography and records the movie",
        ],
    ],
    [2.6, 3.4, 3.4, 3.3, 3.7],
)

# ── Run ──────────────────────────────────────────────────────────────────────
doc.add_heading("3. What happens when you press Run", level=1)
para(
    "Every run follows the same path, whether a person presses Run or a closed-loop routine asks for its next block. "
    "The input is first compiled: general checks run first, then the network's own adapter checks its limits and "
    "translates drive into native units. The result is a report that names every problem. Errors stop the run. "
    "Warnings are shown once, and the user decides whether to continue. Routines write warnings to their log instead "
    "of interrupting the user, because they submit many blocks unattended."
)
figure(
    "04_run.png",
    "One run path for every network. The report from the compile step is the same kind of report for every substrate.",
    11.5,
)
para(
    "After the run, the readout is stored in a normal data group of the project. The group records which network "
    "produced the data, which stim arrays were used and with what content, the time window, and which warnings the user "
    "accepted. This makes later comparisons between substrates traceable."
)

# ── Drive ────────────────────────────────────────────────────────────────────
doc.add_heading("4. The same input on every network", level=1)
para(
    "A portable protocol states how strongly to drive each channel, on a scale from 0 (off) to 1 (full drive). It never "
    "states millivolts or milliwatts. Each network holds a calibration that turns drive into its own units, as shown in "
    'Figure 5. This is what makes "the same input" mean the same thing on a model, a chip and a slice.'
)
figure(
    "05_calibration.png",
    "Drive values are translated into native units by each network's calibration. The holography path keeps today's rule that full drive means the target laser power.",
    15,
)
para(
    "Existing projects are converted automatically and carefully. A stim array whose values already lie between 0 and 1 "
    "is relabelled as drive with no change to its numbers. Its Brian2 input receives a gain of 1, so simulations give "
    "identical results and holographic exports keep the same power. Only arrays with values above 1 are rescaled, with "
    "the old maximum stored as the gain. Arrays with negative values, such as hyperpolarising currents, stay in their "
    "original units and are marked as not portable."
)

# ── Time ─────────────────────────────────────────────────────────────────────
doc.add_heading("5. Time, state and sessions", level=1)
para(
    "Every network has its own clock. A stimulus protocol starts at time zero, and a network's first run delivers the "
    "protocol from the beginning. Later runs continue where the last one ended, which is how Brian2 already behaves today. "
    "Networks differ in what happens between runs, and the interface states this explicitly:"
)
table(
    ["Network", "Between runs", "Can rewind?", "Time scale"],
    [
        [
            "Brian2 model",
            "State carries over",
            "Yes, to a saved checkpoint",
            "Biological time",
        ],
        ["Python model", "Declared by the model", "Usually no", "Biological time"],
        [
            "BrainScaleS-2",
            "Each run starts from a fresh state",
            "Not needed",
            "1000 times faster; stored in biological time",
        ],
        ["Slice", "State carries over", "No", "Biological time"],
    ],
    [3.4, 4.6, 4.2, 4.2],
)
para(
    "Rewinding a Brian2 model to a checkpoint works as it does today: later runs overwrite the results from the restored "
    "time onward. Before that happens, NeuroSeq now offers to keep a copy of the current results, so nothing is lost by "
    "accident. Routines that rewind before every measurement point, such as the STDP window in reset mode, skip the "
    "question. Figure 6 shows the lifecycle all networks share."
)
figure(
    "06_lifecycle.png",
    "Network lifecycle. A network whose adapter is missing on this computer, for example the chip software, loads as unavailable and its data is kept intact.",
    15,
)

# ── Identity ─────────────────────────────────────────────────────────────────
doc.add_heading("6. Which neuron is which", level=1)
para(
    "A stim array column is a channel, not a neuron. A binding connects channels to the neurons of one particular "
    "network. For models, channel 3 simply drives neuron 3. For a slice, the binding comes from the Cellpose segmentation, "
    "so channel 3 drives a particular cell in the field of view. This is the manuscript's neuronal ID matching, and it "
    "now belongs to each network rather than to the whole project. A project with two slices therefore keeps two "
    "independent segmentations."
)

# ── Slice ────────────────────────────────────────────────────────────────────
doc.add_heading("7. A slice as a network", level=1)
para(
    "One slice seen through one field of view is one network. Imaging a second field of view of the same slice creates "
    "a second network, linked to the first. Inside, a slice network is built from separate parts: the holographic "
    "stimulation as actuator, the ScanImage recording as sensor, and the extraction pipeline that turns the movie into "
    "ΔF/F traces and inferred spikes."
)
figure(
    "07_slice.png",
    "Inside a slice network. The rig's devices belong to the application and are lent to one run at a time.",
    10,
)
para("A slice can be run in two ways, and both produce the same kind of readout:")
table(
    ["Mode", "What happens", "When it is used"],
    [
        [
            "Direct",
            "NeuroSeq uploads the sequence, triggers the recording, waits, extracts and stores the readout.",
            "Automated sessions and closed-loop routines.",
        ],
        [
            "Hand-off",
            "NeuroSeq writes the .seq file. The run waits until the matching recording is imported, which can be days later.",
            "Manual delivery at the rig; offline planning.",
        ],
        [
            "None",
            "Nothing can be driven; the network only holds recorded data.",
            "Imported recordings from elsewhere.",
        ],
    ],
    [2.6, 8.4, 5.4],
)

# ── Routines ─────────────────────────────────────────────────────────────────
doc.add_heading("8. Closed-loop routines on any network", level=1)
para(
    "Rheobase search, the STDP window and STDP synaptic tuning become routines that only use the shared interface. "
    'Instead of a "stimulation target" list with three hard-coded entries, the routine offers the project\'s networks. '
    "Networks that cannot support the routine are shown but disabled, with the reason. One example is a network that "
    "cannot measure EPSPs. The routine reads the network's capabilities to set its limits, such as the shortest pulse or "
    "the time resolution, and it shows the native meaning of each drive value as a hint."
)
figure(
    "08_routine.png",
    "A routine's loop. Only the waiting time differs between substrates: milliseconds on the chip, seconds in Brian2, minutes on a slice.",
    11,
)
para(
    "A test with a simulated stand-in network will run the rheobase search on networks that keep their state and on "
    "networks that reset between runs. This demonstrates in code the manuscript's claim that interactive protocols do "
    "not depend on the network's origin."
)

# ── Links ────────────────────────────────────────────────────────────────────
doc.add_heading("9. Connecting networks to each other", level=1)
para("Because all networks share one interface, they can be related and combined:")
bullets(
    [
        (
            "Same tissue. ",
            "Two fields of view of one slice, with a list of the cells seen in both.",
        ),
        (
            "Twin. ",
            "A model built to mirror a slice, with one model neuron per cell. An observation model turns the twin's spikes into simulated calcium signals, so a protocol can be rehearsed on data shaped exactly like the rig's data.",
        ),
        (
            "Broadcast. ",
            "One protocol run on several networks at once, with the results lined up for comparison. This reproduces the manuscript's Figure 3 as a built-in feature.",
        ),
        (
            "Cross-network control. ",
            "A controller reads one network and writes the next block of another, for example slice activity driving a model twin. Control stays block-based, so the delay is the block length plus delivery time.",
        ),
    ]
)
figure(
    "09_links.png",
    "Links between networks, and a controller that reads one network and drives another.",
    14,
)

# ── Layers ───────────────────────────────────────────────────────────────────
doc.add_heading("10. How the code is organised", level=1)
para(
    "The code is arranged in layers, shown in Figure 10. A new core package holds the shared interface and depends on "
    "neither the user interface toolkit nor Brian2. Each substrate has its own package that implements the interface. "
    "Designers, routines, analyses and plots use only the core. Automated tests enforce these rules on every change:"
)
bullets(
    [
        "The core imports no user interface code, no Brian2 and no substrate package.",
        "Substrate packages never import each other.",
        "Only the Brian2 package, the example projects and the example models import Brian2.",
        "Designers, routines, plots, importers and exporters reach substrates only through the core.",
    ]
)
figure(
    "10_layers.png",
    "Layers of the new code. Arrows point from the user of a layer to the layer it uses.",
    13,
)
para(
    "New substrates can be added as plugins, without changing NeuroSeq itself. A lab with another microscope or another "
    "chip writes one adapter package, and every routine and analysis works with it immediately."
)

# ── Decisions ────────────────────────────────────────────────────────────────
doc.add_heading("11. Decisions already taken", level=1)
table(
    ["Topic", "Decision"],
    [
        [
            "Biological network",
            "One slice seen through one field of view. A new field of view is a new, linked network.",
        ],
        [
            "Stimulus amplitude",
            "Portable protocols use drive from 0 to 1, with a calibration per network.",
        ],
        [
            "Recorded data",
            "Readouts belong to the project's run log, not to a network. Removing a network keeps its data.",
        ],
        [
            "Control style",
            "Block-based: send a block, receive its readout. No continuous streaming for now.",
        ],
        [
            "Links between networks",
            "In scope: same-tissue links, model twins and cross-network controllers.",
        ],
        ["Brian2 networks", "At most one Brian2 network per project."],
        [
            "Role of Brian2",
            "Brian2 is one substrate among others, not part of the core.",
        ],
    ],
    [4.2, 12.2],
)

# ── Plan ─────────────────────────────────────────────────────────────────────
doc.add_heading("12. Migration plan", level=1)
para(
    "The work is done in twelve phases on the branch substrate_agnostic_refactor. Figure 11 shows the order. Each phase "
    "has a detailed instruction file in the repository, under .ai_dev/handoffs/."
)
figure(
    "11_phases.png",
    "Phase order. Phases on the same row can be developed in parallel.",
    8.5,
)
table(
    ["Phase", "What changes", "What users notice"],
    [
        [
            "01",
            "Internal cleanup so most modules no longer reach numpy through Brian2. Reference project files are frozen for later comparison.",
            "Nothing.",
        ],
        [
            "02",
            "The shared core interface is added and tested, not yet used.",
            "Nothing.",
        ],
        ["03", "Brian2 code moves into its own package.", "Nothing."],
        [
            "04",
            "The Brian2 model becomes a network. Project files gain one folder per network.",
            "Simulated data appears as a normal data group. Restoring a checkpoint offers to keep a copy.",
        ],
        [
            "05",
            "External Python models (ELiSe, PyNN, scripts) become networks.",
            "Several models can sit side by side in one project.",
        ],
        [
            "06",
            "Drive from 0 to 1 and per-network calibration.",
            "Stim arrays show drive; a calibration editor appears.",
        ],
        [
            "07",
            "BrainScaleS-2 becomes a network.",
            "Chip limits appear in the shared compile report.",
        ],
        [
            "08",
            "The slice becomes a network that owns segmentation, movies and laser settings.",
            "Imports ask which slice they belong to. Manual delivery waits for the matching recording.",
        ],
        [
            "09",
            "Routines run on any network.",
            "Routines offer networks instead of fixed targets.",
        ],
        [
            "10",
            'Networks pane and "Run on…" in the main window.',
            "Networks can be added, renamed and removed.",
        ],
        [
            "11",
            "Links, model twins, broadcast and cross-network control.",
            "New linking and comparison features.",
        ],
        [
            "12",
            "Recorded networks, analysis input checks, documentation.",
            "Analyses refuse data of the wrong kind, with a clear message.",
        ],
    ],
    [1.8, 7.8, 6.8],
)

callout(
    "Safety net.",
    "Before anything changes, phase 01 saves reference project files written by the current version, together with "
    "fingerprints of their data. Every later phase must open those files and reproduce the same data. Changes are allowed "
    "only where a phase explicitly lists them. Brian2 runs must stay identical number for number.",
)

doc.add_heading("13. What users will notice", level=1)
bullets(
    [
        (
            "Simulated data is stored like any other data. ",
            "It appears in a data group named after the network, and it is saved with the project.",
        ),
        (
            "Trimming a stim array no longer hides simulated data. ",
            "Once data is stored, it stays.",
        ),
        (
            "Restoring a checkpoint offers to keep a copy first. ",
            "Today the results are overwritten without asking.",
        ),
        (
            "A run can be undone like other data edits. ",
            "Undoing removes the run's data but does not rewind the model.",
        ),
        (
            "Projects without a model load without networks. ",
            "Slice-only projects no longer carry an empty Brian2 model.",
        ),
        (
            "Older NeuroSeq versions can still open new project files for one release. ",
            "New files also contain the Brian2 model in the old layout, so an older version does not silently drop it.",
        ),
    ]
)

doc.add_heading("14. Risks and open points", level=1)
table(
    ["Risk or open point", "How the plan handles it"],
    [
        [
            "Stored simulation data uses more memory than a live view.",
            "Only each run's window is collected, in single precision. A warning appears when a run would produce a very large readout. Undo keeps only what a run overwrote, not whole copies.",
        ],
        [
            "Synapse weight recordings are stored as full neuron-by-neuron matrices.",
            "For large networks these would not fit in memory. They keep today's size cap and are downsampled in time, and the readout says so. A compact format is a later improvement.",
        ],
        [
            "Negative currents do not fit a drive from 0 to 1.",
            "They stay in native units and are marked as not portable. Nothing is clipped. Whether to add a signed drive is still open.",
        ],
        [
            "Hardware control code runs in the user interface thread.",
            "The core is independent of the toolkit, while adapters may use it. Results are always delivered on the thread that owns the network.",
        ],
        [
            "Two open projects could try to use one rig.",
            "Devices belong to the application and are lent to one run at a time.",
        ],
        [
            "The chip or Python model software may be missing on a computer.",
            "The network loads as unavailable, shows the reason, and its data is saved back unchanged.",
        ],
    ],
    [6.2, 10.2],
)

doc.add_heading("Glossary", level=1)
table(
    ["Term", "Meaning"],
    [
        [
            "Substrate",
            "What a network is made of: a simulator, a chip, or living tissue with its recording and stimulation equipment.",
        ],
        [
            "Adapter",
            "The code that makes one kind of substrate look like a network to the rest of NeuroSeq.",
        ],
        ["Block", "A time window of a protocol that is delivered in one go."],
        [
            "Drive",
            "Stimulus strength from 0 (off) to 1 (full), independent of any physical unit.",
        ],
        ["Calibration", "A network's rule for turning drive into its own units."],
        ["Binding", "Which neuron of a network each stimulus channel drives."],
        [
            "Capabilities",
            "What a network can be driven with and what can be observed from it.",
        ],
        [
            "Compile report",
            "The list of errors, warnings and notes produced before a block runs.",
        ],
        [
            "Readout",
            "The data a run returns: traces, spikes or weights, labelled with what kind of signal each is.",
        ],
        [
            "Run log",
            "The project's data groups, each recording the network, protocol and window that produced it.",
        ],
        [
            "Session group",
            "The data group that collects all runs on one network, placed on the protocol timeline.",
        ],
    ],
    [3.6, 12.8],
)

doc.save(OUT)
print("wrote", OUT)
