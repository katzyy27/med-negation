# Build "Fixing What CLIP Can't See" - 10-slide 16:9 strictly B/W deck + 3 backup slides.
# Palette: #000000, #FFFFFF, #6B6B6B, #E6E6E6 only.
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY_D = RGBColor(0x6B, 0x6B, 0x6B)   # mid grey
GREY_L = RGBColor(0xE6, 0xE6, 0xE6)   # light grey

SERIF = "Georgia"
SANS = "Calibri"

SW, SH = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]


def new_slide(bg=WHITE):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = bg
    return s


def set_text(tf, text, size, font=SANS, bold=False, italic=False,
             color=BLACK, align=PP_ALIGN.LEFT, spacing=None):
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    f = r.font
    f.name = font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    if spacing is not None:
        p.line_spacing = spacing
    return p


def add_text(slide, x, y, w, h, text, size, font=SANS, bold=False, italic=False,
             color=BLACK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tb.text_frame.vertical_anchor = anchor
    set_text(tb.text_frame, text, size, font, bold, italic, color, align, spacing)
    return tb


def add_box(slide, x, y, w, h, line_color=BLACK, line_w=1.25, fill=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line_color
    sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    sh.text_frame.word_wrap = True
    return sh


def add_oval(slide, x, y, w, h, line_color=BLACK, line_w=1.25, fill=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, w, h)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = line_color
    sh.line.width = Pt(line_w)
    sh.shadow.inherit = False
    sh.text_frame.word_wrap = True
    return sh


def add_hline(slide, x, y, w, color=BLACK, thick=Pt(1.25)):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, Emu(0))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    sh.height = thick
    return sh


def add_vline(slide, x, y, h, color=BLACK, thick=Pt(1.25)):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, Emu(0), h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    sh.width = thick
    return sh


def add_title(slide, text, color=BLACK, size=36):
    return add_text(slide, Inches(0.8), Inches(0.55), Inches(11.7), Inches(1.1),
                    text, size, SERIF, bold=True, color=color)


def add_slide_number(slide, label, color=GREY_D):
    add_text(slide, Inches(12.35), Inches(6.95), Inches(0.8), Inches(0.4),
             label, 12, SANS, color=color, align=PP_ALIGN.RIGHT)


def set_notes(slide, notes):
    slide.notes_slide.notes_text_frame.text = notes


def shape_text(sh, text, size, font=SANS, bold=False, italic=False,
               color=BLACK, align=PP_ALIGN.CENTER):
    tf = sh.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    set_text(tf, text, size, font, bold, italic, color, align)


# ============================================================
# SLIDE 1: HOOK
# ============================================================
s = new_slide()
add_title(s, 'Photo search ignores the word "no."')

# Search bar
bar = add_box(s, Inches(0.8), Inches(2.0), Inches(7.0), Inches(0.7), line_w=2)
shape_text_placeholder = add_text(s, Inches(1.05), Inches(2.1), Inches(6.5), Inches(0.5),
                                  'photos with no dogs', 20, SANS, color=BLACK,
                                  anchor=MSO_ANCHOR.MIDDLE)
# caret
add_vline(s, Inches(3.35), Inches(2.2), Inches(0.3), thick=Pt(1))

# three result tiles
tile_w, tile_h = Inches(2.1), Inches(2.1)
tile_y = Inches(3.1)
tile_xs = [Inches(0.8), Inches(3.25), Inches(5.7)]
for x in tile_xs:
    add_box(s, x, tile_y, tile_w, tile_h, line_w=2)
    # dog line-icon: head oval + ears + eyes
    cx = x + tile_w / 2
    head_w, head_h = Inches(0.9), Inches(0.75)
    add_oval(s, cx - head_w / 2, tile_y + Inches(0.75), head_w, head_h, line_w=2)
    # ears (small outlined triangles)
    for dx in (-0.34, 0.18):
        tri = s.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,
                                 cx + Inches(dx), tile_y + Inches(0.48),
                                 Inches(0.16), Inches(0.2))
        tri.fill.background()
        tri.line.color.rgb = BLACK
        tri.line.width = Pt(2)
        tri.shadow.inherit = False
    # eyes
    for dx in (-0.18, 0.18):
        add_oval(s, cx + Inches(dx) - Inches(0.03), tile_y + Inches(1.05),
                 Inches(0.06), Inches(0.06), fill=BLACK, line_w=0.5)
    # bold X in corner
    add_text(s, x + tile_w - Inches(0.62), tile_y + Inches(0.08),
             Inches(0.5), Inches(0.5), "X", 30, SANS, bold=True, color=BLACK)

add_text(s, Inches(0.8), Inches(5.7), Inches(9.0), Inches(0.7),
         "3 of 3 results contain dogs.", 24, SANS, bold=True)

add_slide_number(s, "1")
set_notes(s, "HOOK - Open with a live demo of the failure (Google Photos or raw CLIP) if the "
             "room allows; otherwise this slide stands in for it. The point: this is not a bug "
             "in one product, it is how this model family works. CLIP scores images by "
             "similarity to the text prompt, and 'no dogs' is still mostly 'dogs' to it. "
             "Everything else in the talk builds on this observation.")

# ============================================================
# SLIDE 2: TITLE
# ============================================================
s = new_slide()
add_text(s, Inches(0.8), Inches(2.4), Inches(11.7), Inches(1.2),
         "Fixing What CLIP Can't See", 54, SERIF, bold=True)
add_hline(s, Inches(0.85), Inches(3.75), Inches(5.5))
add_text(s, Inches(0.8), Inches(4.0), Inches(10.5), Inches(1.0),
         "A certified error bound for \u201cimages with no X\u201d search, or an honest \u201cnone\u201d",
         22, SANS, color=GREY_D)
add_text(s, Inches(0.8), Inches(6.3), Inches(10.0), Inches(0.5),
         "[Your name], [Course / Department]", 18, SANS, color=BLACK)

add_slide_number(s, "2")
set_notes(s, "TITLE - One-sentence thesis: either certify the error rate of a 'no X' search, "
             "or return nothing. The method needs no training and no new theorem; it turns "
             "standard exact statistics into a promise about retrieval. Say the word "
             "'certified' deliberately - the whole talk hangs on it.")

# ============================================================
# SLIDE 3: WHY IT MATTERS
# ============================================================
s = new_slide()
add_title(s, "Models guess barely above chance on negated queries.")

bar_x = Inches(0.8)
full_w = Inches(8.0)          # represents 50%
scale = full_w / 0.50

# VLM bar (black, ~39%)
b1_y = Inches(2.6)
add_text(s, bar_x, Inches(2.05), Inches(8.0), Inches(0.45),
         "Vision-language model", 18, SANS, color=BLACK)
add_box(s, bar_x, b1_y, Inches(0.39) * scale, Inches(0.75), fill=BLACK, line_w=1.25)
add_text(s, bar_x + Inches(0.39) * scale + Inches(0.2), Inches(2.62), Inches(2.0), Inches(0.7),
         "~39%", 24, SANS, bold=True, color=BLACK)

# random bar (grey, 25%)
b2_y = Inches(4.3)
add_text(s, bar_x, Inches(3.75), Inches(8.0), Inches(0.45),
         "Random guessing", 18, SANS, color=GREY_D)
add_box(s, bar_x, b2_y, Inches(0.25) * scale, Inches(0.75), fill=GREY_D, line_w=1.25)
add_text(s, bar_x + Inches(0.25) * scale + Inches(0.2), Inches(4.32), Inches(2.0), Inches(0.7),
         "25%", 24, SANS, bold=True, color=GREY_D)

# axis
add_hline(s, bar_x, Inches(5.5), full_w, thick=Pt(1))
add_text(s, bar_x, Inches(5.55), Inches(3.0), Inches(0.4), "0%", 14, SANS, color=GREY_D)
add_text(s, bar_x + full_w - Inches(1.0), Inches(5.55), Inches(1.0), Inches(0.4),
         "50%", 14, SANS, color=GREY_D, align=PP_ALIGN.RIGHT)

add_text(s, Inches(0.8), Inches(6.15), Inches(8.0), Inches(0.5),
         "NegBench, CVPR 2025", 18, SANS, color=GREY_D)

add_slide_number(s, "3")
set_notes(s, "WHY IT MATTERS - Negation is not an edge case; 'no X' queries are common in "
             "real search and in clinical screening. On negated benchmarks, "
             "vision-language models land barely above chance. "
             "[Verify figures against the NegBench paper before presenting - tag: from paper, "
             "not read.]")

# ============================================================
# SLIDE 4: THE QUESTION
# ============================================================
s = new_slide()
add_title(s, 'Can we promise how often a "no X" result is wrong?')

add_text(s, Inches(0.8), Inches(2.3), Inches(11.7), Inches(1.0),
         "P( error rate \u2264 \u03b1 ) \u2265 1 \u2212 \u03b4", 40, SERIF, bold=True,
         align=PP_ALIGN.CENTER)

box_w, box_h = Inches(4.6), Inches(1.1)
b1 = add_box(s, Inches(1.2), Inches(3.9), box_w, box_h, line_w=2)
shape_text(b1, "\u03b1 : error we tolerate", 20, SANS, color=BLACK)
b2 = add_box(s, Inches(7.5), Inches(3.9), box_w, box_h, line_w=2)
shape_text(b2, "\u03b4 : chance we may be wrong", 20, SANS, color=BLACK)

add_text(s, Inches(0.8), Inches(5.7), Inches(11.7), Inches(0.6),
         "Standard statistics, new question. No new theorem.", 18, SANS, color=GREY_D)

add_slide_number(s, "4")
set_notes(s, "THE QUESTION - The formula is a standard finite-sample probability statement. "
             "Nothing here is a new theorem: exact binomial (Clopper-Pearson) bounds, "
             "fixed-sequence testing, in the spirit of Learn-then-Test. The novelty is "
             "pointing the machinery at exclusion retrieval, where nobody currently makes "
             "any promise at all.")

# ============================================================
# SLIDE 5: WHY THIS METHOD
# ============================================================
s = new_slide()
add_title(s, "We chose calibration over fine-tuning: no training, a real guarantee.")

# vertical rule
add_vline(s, Inches(6.9), Inches(2.2), Inches(4.2))

# CHOSEN column (heavy outline)
chosen = add_box(s, Inches(0.8), Inches(2.2), Inches(5.6), Inches(3.4), line_w=3)
add_text(s, Inches(1.15), Inches(2.5), Inches(5.0), Inches(0.6),
         "CHOSEN", 20, SANS, bold=True)
add_text(s, Inches(1.15), Inches(3.3), Inches(4.9), Inches(2.0),
         "Calibrated threshold.\nDeterministic.\nCertified bound.", 20, SANS, spacing=1.2)

# REJECTED column (thin outline)
rej = add_box(s, Inches(7.4), Inches(2.2), Inches(5.1), Inches(3.4), line_w=1)
add_text(s, Inches(7.75), Inches(2.5), Inches(4.5), Inches(0.6),
         "REJECTED", 20, SANS, bold=True, color=GREY_D)
add_text(s, Inches(7.75), Inches(3.3), Inches(4.4), Inches(2.0),
         "Fine-tuning or steering: no guarantee, needs data.\n"
         "Fixed cutoff: no error statement.", 18, SANS, color=GREY_D, spacing=1.2)

add_slide_number(s, "5")
set_notes(s, "WHY THIS METHOD - Honest scoping: we did not benchmark head-to-head against "
             "fine-tuning and we do not claim to beat it. The choice is about the guarantee, "
             "not accuracy. Calibration gives a deterministic, certified error statement "
             "off-the-shelf; the alternatives give none.")

# ============================================================
# SLIDE 6: HOW IT WORKS
# ============================================================
s = new_slide()
add_title(s, "Walk a threshold down. Stop at the first failure.")

steps = ["Query", "Score every image", "Test thresholds strictest first", "Return certified set"]
bx, by, bw, bh = Inches(0.8), Inches(2.1), Inches(2.55), Inches(1.3)
gap = Inches(0.45)
for i, label in enumerate(steps):
    x = Emu(bx) + i * (Emu(bw) + Emu(gap))
    box = add_box(s, x, by, bw, bh, line_w=2)
    shape_text(box, label, 16, SANS)
    if i < len(steps) - 1:
        add_text(s, x + Emu(bw) + Inches(0.03), by + Inches(0.35), Inches(0.4), Inches(0.6),
                 "\u2192", 24, SANS, bold=True, color=BLACK)

# six circles
circ_d = Inches(0.85)
cy = Inches(4.2)
cx0 = Inches(0.95)
cgap = Inches(1.55)
labels_under = {2: "your threshold", 3: "stop"}
for i in range(6):
    x = Emu(cx0) + i * Emu(cgap)
    if i < 3:
        o = add_oval(s, x, cy, circ_d, circ_d, fill=BLACK, line_w=1.25)
        shape_text(o, "\u2713", 26, SANS, bold=True, color=WHITE)
    elif i == 3:
        o = add_oval(s, x, cy, circ_d, circ_d, line_w=2.5)
        shape_text(o, "\u2715", 26, SANS, bold=True, color=BLACK)
    else:
        o = add_oval(s, x, cy, circ_d, circ_d, fill=GREY_L, line_w=0.75)
        shape_text(o, "", 20, SANS)
    if i in labels_under:
        add_text(s, x - Inches(0.45), cy + Inches(1.0), Inches(1.8), Inches(0.5),
                 labels_under[i], 15, SANS, bold=(i == 2), color=BLACK,
                 align=PP_ALIGN.CENTER)

add_text(s, Inches(0.8), Inches(6.3), Inches(9.0), Inches(0.6),
         "First test fails? Return nothing.", 22, SANS, bold=True)

add_slide_number(s, "6")
set_notes(s, "HOW IT WORKS - For each candidate threshold, the exact Clopper-Pearson upper "
             "bound on the violation rate is computed at confidence 1-delta. Thresholds are "
             "tested strictest-first; we stop at the first failure and keep the last "
             "certified one. The returned set is variable-size, not top-k, and yield is "
             "always reported next to the violation rate. If even the strictest threshold "
             "fails, the system abstains - returning no images is a valid, honest answer.")

# ============================================================
# SLIDE 7: RIGOR
# ============================================================
s = new_slide()
add_title(s, "Every decision was locked before any result existed.")

tiles = [
    ("Preregistered", "check"),
    ("Frozen\n(SHA-256 hashes)", "lock"),
    ("Patient-level splits\n(70 / 15 / 15)", "split"),
    ("One-shot radiologist\nlabels", "person"),
]
tw, th = Inches(2.7), Inches(3.0)
ty = Inches(2.2)
gap = Inches(0.25)
for i, (label, icon) in enumerate(tiles):
    x = Emu(Inches(0.8)) + i * (Emu(tw) + Emu(gap))
    add_box(s, x, ty, tw, th, line_w=2)
    cx = x + Emu(tw) / 2
    iy = ty + Inches(0.55)
    if icon == "check":
        add_box(s, cx - Inches(0.4), iy, Inches(0.8), Inches(0.8), line_w=2)
        add_text(s, cx - Inches(0.4), iy - Inches(0.02), Inches(0.8), Inches(0.8),
                 "\u2713", 30, SANS, bold=True, align=PP_ALIGN.CENTER)
    elif icon == "lock":
        add_box(s, cx - Inches(0.35), iy + Inches(0.35), Inches(0.7), Inches(0.55), line_w=2)
        add_oval(s, cx - Inches(0.22), iy - Inches(0.05), Inches(0.44), Inches(0.5), line_w=2)
        add_text(s, cx - Inches(0.35), iy + Inches(0.33), Inches(0.7), Inches(0.6),
                 "\u2022", 18, SANS, bold=True, align=PP_ALIGN.CENTER)
    elif icon == "split":
        add_box(s, cx - Inches(0.4), iy, Inches(0.8), Inches(0.8), line_w=2)
        add_vline(s, cx, iy, Inches(0.8), thick=Pt(1.25))
        add_hline(s, cx - Inches(0.4), iy + Inches(0.4), Inches(0.4), thick=Pt(1.25))
    else:
        add_oval(s, cx - Inches(0.15), iy, Inches(0.3), Inches(0.3), line_w=2)
        add_hline(s, cx - Inches(0.35), iy + Inches(0.75), Inches(0.7), thick=Pt(2.5))
        add_vline(s, cx, iy + Inches(0.32), Inches(0.45), thick=Pt(2.5))
    add_text(s, x + Inches(0.15), ty + Inches(1.85), Emu(tw) - Inches(0.3), Inches(1.0),
             label, 16, SANS, align=PP_ALIGN.CENTER, spacing=1.1)

add_text(s, Inches(0.8), Inches(5.75), Inches(9.0), Inches(0.6),
         "We can't quietly change the rules.", 20, SANS, bold=True)

add_slide_number(s, "7")
set_notes(s, "RIGOR - All choices (findings, alphas, delta, label policy, splits, scoring "
             "rule) were frozen in a dated, append-only preregistration before results "
             "existed. Artifacts are hash-frozen; splits are patient-level with zero "
             "overlap. Calibration and test data were never used for model selection. The "
             "one deviation that occurred is disclosed in a dated amendment, not hidden.")

# ============================================================
# SLIDE 8: RESULTS (BLACK BACKGROUND - CLIMAX)
# ============================================================
s = new_slide(bg=BLACK)
add_text(s, Inches(0.8), Inches(0.55), Inches(11.7), Inches(1.1),
         "On chest X-rays, nothing could be certified.", 36, SERIF, bold=True, color=WHITE)

add_text(s, Inches(0.8), Inches(1.9), Inches(11.7), Inches(2.2),
         "0.50", 150, SERIF, bold=True, color=WHITE)

add_text(s, Inches(0.85), Inches(3.85), Inches(11.0), Inches(0.6),
         "AUROC, zero-shot BiomedCLIP. A coin flip.", 20, SANS, color=WHITE)

# scale 0.5 -> 1.0
sc_x, sc_y, sc_w = Inches(0.9), Inches(5.0), Inches(11.0)
add_hline(s, sc_x, sc_y, sc_w, color=WHITE, thick=Pt(1.5))
# dot at 0.5 (left end)
add_oval(s, sc_x - Inches(0.09), sc_y - Inches(0.09), Inches(0.22), Inches(0.22),
         fill=WHITE, line_w=0.5)
# end tick at 1.0
add_vline(s, sc_x + sc_w, sc_y - Inches(0.12), Inches(0.24), color=WHITE, thick=Pt(1.5))
add_text(s, sc_x - Inches(0.35), sc_y + Inches(0.18), Inches(0.9), Inches(0.4),
         "0.5", 15, SANS, color=WHITE)
add_text(s, sc_x + sc_w - Inches(0.9), sc_y + Inches(0.18), Inches(0.9), Inches(0.4),
         "1.0", 15, SANS, color=WHITE, align=PP_ALIGN.RIGHT)

add_text(s, Inches(0.85), Inches(6.1), Inches(11.5), Inches(0.7),
         "3 of 3 findings abstained. Abstaining is the guarantee working.",
         22, SERIF, italic=True, color=WHITE)

add_slide_number(s, "8", color=GREY_D)
set_notes(s, "RESULTS - Slow down here. Across all four findings the zero-shot BiomedCLIP "
             "score distributions for positive and negative cases overlap completely "
             "(measured AUROCs 0.5004-0.5093 [verified by run]). The evidence carries almost "
             "no signal, so the strictest threshold already fails the exact test and the "
             "system abstains on all eligible findings. A naive system would return images "
             "anyway - confidently wrong. Ours refuses. The trained presence head reached "
             "AUROC 0.85-0.91 on held-out development data, but the certified calibration "
             "still abstained under the primary policy; abstention, not accuracy, is the "
             "headline. [Verified by run: notes/experiment_log.md, 2026-11-08 entries.]")

# ============================================================
# SLIDE 9: COCO + LIMITS
# ============================================================
s = new_slide()
add_title(s, "The guarantee held on COCO; our claim stops there.")

# left half
add_text(s, Inches(0.8), Inches(2.5), Inches(5.6), Inches(1.3),
         "500 of 500", 60, SERIF, bold=True)
add_text(s, Inches(0.85), Inches(3.9), Inches(5.4), Inches(0.8),
         "splits within \u03b1\n(dog \u00b7 CLIP \u00b7 \u03b1 = 0.05)", 18, SANS, color=BLACK, spacing=1.1)
add_text(s, Inches(0.85), Inches(5.1), Inches(5.4), Inches(0.8),
         "caveat: splits overlap", 16, SANS, italic=True, color=GREY_D)

# vertical rule
add_vline(s, Inches(6.9), Inches(2.3), Inches(4.0))

# right half
add_text(s, Inches(7.3), Inches(2.5), Inches(5.3), Inches(0.6),
         "LIMITS", 20, SANS, bold=True)
lines = [
    "Not shown: usefulness on chest X-rays.",
    "Not shown: radiologist-label agreement.",
    "Not shown: transfer to other datasets.",
]
for i, ln in enumerate(lines):
    add_text(s, Inches(7.3), Inches(3.3) + i * Inches(0.85), Inches(5.3), Inches(0.7),
             ln, 19, SANS, color=BLACK)

add_slide_number(s, "9")
set_notes(s, "COCO + LIMITS - The COCO prototype: 500 calibration/test splits; for the "
             "flagship configuration (dog, CLIP, alpha=0.05) all 500 certified with pool "
             "exceedance rate 0.000 [verified by run]. Across 19 configurations, 17 "
             "certified with exceedance 0.000-0.005, within delta=0.10. Caveats: splits "
             "overlap (shared image pool), and the guarantee is per (source, concept, "
             "alpha) - not global. Chest X-ray usefulness, radiologist-label agreement, and "
             "transfer to other datasets are not demonstrated; radiologist-label check was "
             "not completed. Claims stop where the evidence stops.")

# ============================================================
# SLIDE 10: TAKEAWAY AND QUESTIONS
# ============================================================
s = new_slide()
add_title(s, "It refuses to certify when evidence is uninformative, and we claim nothing more.")

cards = [
    ("Why this method?", "No training, finite-sample guarantee, abstains."),
    ("Is it real?", "Preregistered, frozen, patient-level splits, exact bound."),
    ("Where does it fail?", "Evidence near chance: all findings abstained."),
]
cw, ch = Inches(3.7), Inches(3.2)
cy = Inches(2.3)
for i, (q, a) in enumerate(cards):
    x = Emu(Inches(0.8)) + i * (Emu(cw) + Inches(0.3))
    add_box(s, x, cy, cw, ch, line_w=2)
    add_text(s, x + Inches(0.3), cy + Inches(0.35), Emu(cw) - Inches(0.6), Inches(0.7),
             q, 20, SANS, bold=True)
    add_hline(s, x + Inches(0.3), cy + Inches(1.15), Emu(cw) - Inches(0.6), thick=Pt(1))
    add_text(s, x + Inches(0.3), cy + Inches(1.4), Emu(cw) - Inches(0.6), Inches(1.6),
             a, 18, SANS, spacing=1.2)

add_text(s, Inches(0.8), Inches(6.15), Inches(9.0), Inches(0.6),
         "Questions", 24, SERIF, bold=True)

add_slide_number(s, "10")
set_notes(s, "TAKEAWAY - Close on the honest claim: the contribution is a certified answer - "
             "either a bounded-error set or a refusal - not a leaderboard win. Invite "
             "questions; the backup slides carry the precise guarantee, the disclosed "
             "solver deviation, and the radiologist-label status.")

# ============================================================
# BACKUP SLIDES (plain text, labelled BACKUP)
# ============================================================
def backup_slide(label, title, body, notes):
    s = new_slide()
    add_text(s, Inches(0.8), Inches(0.45), Inches(3.0), Inches(0.5),
             "BACKUP", 16, SANS, bold=True, color=GREY_D)
    add_text(s, Inches(0.8), Inches(1.1), Inches(11.7), Inches(0.9),
             title, 30, SERIF, bold=True)
    add_hline(s, Inches(0.85), Inches(2.05), Inches(6.0))
    add_text(s, Inches(0.8), Inches(2.35), Inches(11.7), Inches(4.2),
             body, 18, SANS, spacing=1.25)
    add_slide_number(s, label)
    set_notes(s, notes)
    return s


backup_slide(
    "B1",
    "The precise guarantee",
    "r(t) = P(Y = 1 | s \u2264 t) - violation rate of the returned set at threshold t.\n\n"
    "Fixed-sequence testing: thresholds walked strictest-first; each tested with the exact "
    "Clopper-Pearson binomial upper bound at confidence 1 - \u03b4.\n\n"
    "Stop at the first failing threshold; return the last certified one as a variable-size "
    "set. If none certifies, abstain (return no images).\n\n"
    "The guarantee is per (source, concept, alpha); yield is always reported alongside the "
    "violation rate.",
    "Use if a professor asks for the exact statistical statement. Standard exact binomial "
    "bounds; no new theorem. Emphasize the variable-size set and explicit abstention.")

backup_slide(
    "B2",
    "Disclosed deviation",
    "The approved amendment specified solver lbfgs; the artifact-freeze script executed and "
    "saved liblinear (C = 10).\n\n"
    "Discrepancy found after development results existed; the frozen models were preserved "
    "as-is and not retrained.\n\n"
    "Recorded in a dated, append-only amendment (2026-11-09) with the frozen artifact "
    "hashes (manifest SHA-256: 97b980ba...17836).\n\n"
    "All downstream results use the liblinear heads; the original amendment text is "
    "unchanged.",
    "Use if asked about protocol integrity. The deviation is disclosed, dated, and "
    "append-only; frozen artifacts were preserved rather than retrained after results.")

backup_slide(
    "B3",
    "Radiologist-label status",
    "The radiologist-label comparison (rung 2) was not completed.\n\n"
    "The earlier attempt stopped on engineering errors before any protected data access; "
    "the single-use execution state was consumed and blocks any silent retry.\n\n"
    "No estimates were produced; no numbers are claimed from that arm.\n\n"
    "Any retry requires a separate, disclosed human decision (Authorization ID 0416 "
    "mechanism).",
    "Use if asked about label-source validation. Be direct: this check did not happen; "
    "there are no numbers from it, and the fail-closed state prevents a quiet retry.")

prs.save("Fixing_What_CLIP_Cant_See.pptx")
print("Saved: Fixing_What_CLIP_Cant_See.pptx")
print("Slides:", len(prs.slides.__iter__.__self__._sldIdLst))
