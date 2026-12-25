"""Fill the course poster template (90 x 120 cm) with the Name That LLM project."""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.oxml.ns import qn

BASE = '/tmp/claude-0/s/365220237148/scratchpad/poster'
PURPLE, PURPLE_D, TINT = RGBColor(0x82, 0x31, 0x8E), RGBColor(0x4A, 0x16, 0x5A), RGBColor(0xF4, 0xED, 0xF7)
AMBER, INK, MUTED, GREY = RGBColor(0xC9, 0x7A, 0x00), RGBColor(0x1F, 0x1A, 0x24), RGBColor(0x5A, 0x55, 0x60), RGBColor(0xB9, 0xB3, 0xBF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = 'Arial'

prs = Presentation(f'{BASE}/template.pptx')
s = prs.slides[0]
sp = s.shapes

# remove the "Suggested Format" placeholder text box; fill the footer
for shp in list(sp):
    t = shp.text_frame.text if shp.has_text_frame else ''
    if t.startswith('Suggested Format'):
        shp._element.getparent().remove(shp._element)
    elif t.startswith('Contact') or t.startswith('Email'):
        shp.left, shp.width = Inches(1.0), prs.slide_width - Inches(2.0)
        if t.startswith('Contact'):
            r = shp.text_frame.paragraphs[0].runs[0]
            r.text = 'Contact: Matías Manuel Zeballos · Helina Mesfin Geresu · Maëli Carcassès'


def text(x, y, w, h, paras, size=44, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         space_after=10, name=None, line=1.0):
    """paras: list of str | list of (text, {opts}) runs | ('bullet', str|runs)."""
    tb = sp.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    for m in ('margin_left', 'margin_right', 'margin_top', 'margin_bottom'): setattr(tf, m, 0)
    for i, p in enumerate(paras):
        bullet = isinstance(p, tuple) and p[0] == 'bullet'
        if bullet: p = p[1]
        runs = [(p, {})] if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align; para.space_after = Pt(space_after); para.line_spacing = line
        if bullet:
            pPr = para._p.get_or_add_pPr()
            pPr.set('marL', str(Emu(Inches(0.55)))); pPr.set('indent', str(-Emu(Inches(0.55))))
            bu = pPr.makeelement(qn('a:buChar'), {'char': '•'}); pPr.append(bu)
        for t, o in runs:
            r = para.add_run(); r.text = t
            f = r.font; f.name = FONT; f.size = Pt(o.get('size', size)); f.bold = o.get('bold', bold)
            f.italic = o.get('italic', False); f.color.rgb = o.get('color', color)
    return tb


def box(x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None, radius=0.06):
    b = sp.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: b.name = name
    b.fill.solid(); b.fill.fore_color.rgb = fill
    if line is None: b.line.fill.background()
    else: b.line.color.rgb = line; b.line.width = Pt(4)
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: b.adjustments[0] = radius
    b.shadow.inherit = False
    return b


def heading(x, y, num, title, w=16.3):
    c = box(x, y + 0.05, 1.0, 1.0, fill=PURPLE, shape=MSO_SHAPE.OVAL, name=f'Section {num} marker')
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = str(num)
    r.font.name = FONT; r.font.size = Pt(54); r.font.bold = True; r.font.color.rgb = WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    text(x + 1.35, y, w - 1.35, 1.1, [title], size=66, bold=True, color=PURPLE_D, anchor=MSO_ANCHOR.MIDDLE,
         name=f'Section {num} title')


def picture(path, x, y, w, alt):
    pic = sp.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    pic._element.nvPicPr.cNvPr.set('descr', alt)
    return pic


W = 35.43
X1, X2, CW = 1.0, 18.13, 16.3

# ---- title block ---------------------------------------------------------------------------------
text(1.0, 5.45, W - 2, 1.55, ['Name That LLM: Who Wrote This Text?'], size=100, bold=True, color=PURPLE_D,
     align=PP_ALIGN.CENTER, name='Project title')
text(1.0, 7.05, W - 2, 0.85, ['Telling apart 18 language models from six labs using only a short answer they wrote'],
     size=54, color=MUTED, align=PP_ALIGN.CENTER, name='Subtitle')
text(1.0, 7.95, W - 2, 0.8, [[('Matías Manuel Zeballos · Helina Mesfin Geresu · Maëli Carcassès', {'bold': True}),
                               ('   |   ACP Master, Tsinghua University', {})]],
     size=48, color=INK, align=PP_ALIGN.CENTER, name='Authors')

# ---- stat strip ----------------------------------------------------------------------------------
stats = [('18', 'LLMs from 6 labs to tell apart'), ('2,699', 'texts: 150 prompts, each answered by all 18'),
         ('68.5%', 'best public score (first: 37.2%)'), ('80%', 'right family; only 49% right model')]
cw, gap, y0 = (W - 2 - 3 * 0.6) / 4, 0.6, 9.15
for i, (num, lab) in enumerate(stats):
    x = 1.0 + i * (cw + gap)
    box(x, y0, cw, 3.15, name=f'Stat card {i + 1}')
    text(x + 0.35, y0 + 0.2, cw - 0.7, 1.25, [num], size=84, bold=True, color=PURPLE if i != 2 else AMBER,
         name=f'Stat {i + 1} number')
    text(x + 0.35, y0 + 1.5, cw - 0.7, 1.5, [lab], size=44, color=INK, name=f'Stat {i + 1} label')

# ---- left column ---------------------------------------------------------------------------------
heading(X1, 12.8, 1, 'The problem and the data')
text(X1, 14.15, CW, 3.6, [
    ('bullet', [('Task: ', {'bold': True}), ('name which of 18 LLMs wrote a 36–274-word answer.', {})]),
    ('bullet', [('Metric: ', {'bold': True}), ('balanced accuracy (mean recall per model).', {})]),
    ('bullet', [('Validation: ', {'bold': True}), ('5 folds grouped by prompt.', {})]),
], space_after=14, name='Section 1 text')
picture(f'{BASE}/out/style.png', X1, 17.95, CW, 'Heatmap of six style features per model family')
text(X1, 23.95, CW, 0.7, [[('Style per family: ', {'bold': True}), ('darker = higher, per row.', {})]],
     color=MUTED, name='Style caption')

heading(X1, 24.95, 2, 'Style vs. topic')
text(X1, 26.2, CW, 2.25, ['StyleDistance embeddings (built to ignore topic) only partly split the families: GPT forms its own island, Claude and GLM overlap.'],
     name='Section 2 text')
picture(f'{BASE}/out/pacmap.png', X1, 28.45, CW, 'PaCMAP projection of StyleDistance embeddings, one panel per family highlighted in purple')
text(X1, 34.1, CW, 1.5, ["Purple: the panel's family. 16 outlier texts from one unusual prompt are hidden."],
     color=MUTED, name='Projection caption')

box(X1, 35.85, CW, 7.95, fill=PURPLE_D, name='Lessons card')
text(X1 + 0.5, 36.1, CW - 1.0, 1.0, ['What we learned'], size=60, bold=True, color=WHITE, name='Lessons title')
text(X1 + 0.5, 37.25, CW - 1.0, 6.4, [
    ('bullet', 'More training data beat a bigger vocabulary (char-SVM +3.5).'),
    ('bullet', 'Fine-tuning beats frozen features (+4); bigger LLMs help less and less.'),
    ('bullet', 'Averaging different models wins: +3.3 for ours, 68.5% for the large ensemble.'),
    ('bullet', 'Check what new evidence changes: style features fixed 43 errors but added 27.'),
], size=44, color=WHITE, space_after=12, name='Lessons text')


def bars(name, steps, y, h, vmax):
    cd = CategoryChartData(); cd.categories = [a for a, _, _ in steps]; cd.add_series(name, [v for _, v, _ in steps])
    gf = sp.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(X2), Inches(y), Inches(CW), Inches(h), cd)
    gf.name = name
    ch = gf.chart; ch.has_title = False; ch.has_legend = False
    ch.font.size = Pt(44); ch.font.name = FONT; ch.font.color.rgb = INK
    plot = ch.plots[0]; plot.gap_width = 40; plot.vary_by_categories = False
    for i, (_, _, kind) in enumerate(steps):
        pt = plot.series[0].points[i]; pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = {'base': GREY, 'mid': PURPLE, 'best': AMBER}[kind]
    plot.has_data_labels = True
    dl = plot.data_labels; dl.number_format = '0.0"%"'; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(44); dl.font.bold = True; dl.font.color.rgb = INK
    bp = dl._element.find(qn('c:txPr')).find(qn('a:bodyPr')); bp.set('wrap', 'none'); bp.set('anchor', 'ctr')
    ca = ch.category_axis; ca.reverse_order = True; ca.tick_labels.font.size = Pt(44)
    ca.format.line.color.rgb = GREY; ca.has_major_gridlines = False
    va = ch.value_axis; va.maximum_scale = vmax; va.minimum_scale = 0; va.visible = False; va.has_major_gridlines = False


# ---- right column: public leaderboard ------------------------------------------------------------
heading(X2, 12.8, 3, 'Submissions: 30.8% → 68.5%')
bars('Public leaderboard chart', [('Linear SVM, official texts', 30.8, 'base'), ('Char-SVM + 54k Open Pool', 37.2, 'mid'),
     ('Adaptive ensemble', 66.1, 'mid'), ('+ OLMo, StyleDistance', 65.2, 'mid'), ('Close-Call Ensemble', 68.5, 'best')],
     14.0, 4.5, 100)
text(X2, 18.55, CW, 0.7, ['Kaggle public leaderboard, balanced accuracy.'], color=MUTED, name='Leaderboard caption')

# ---- right column: the Close-Call Ensemble -------------------------------------------------------
heading(X2, 19.55, 4, 'Best: the Close-Call Ensemble')
inputs = ['Qwen, Llama, DeBERTa readers', 'Prompt-group centring', 'SVM + TF-IDF text classifiers']
by = 20.8
for i, a in enumerate(inputs):
    yy = by + i * 1.32
    box(X2, yy, 10.0, 1.12, fill=TINT, name=f'Close-call input {i + 1}')
    text(X2 + 0.3, yy, 9.6, 1.12, [[(a, {'bold': True})]], anchor=MSO_ANCHOR.MIDDLE, name=f'Close-call input {i + 1} text')
blend = box(X2 + 11.1, by, 5.2, 3.76, fill=PURPLE, name='Blend box')
text(X2 + 11.3, by, 4.8, 3.76, [[('Weighted', {'bold': True})], [('blend of', {'bold': True})], [('log-scores', {'bold': True})]],
     color=WHITE, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, space_after=0, name='Blend text')
for i in range(3):
    yy = by + i * 1.32 + 0.56
    c = sp.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(X2 + 10.0), Inches(yy), Inches(X2 + 11.1), Inches(by + 1.88))
    c.line.color.rgb = GREY; c.line.width = Pt(6); c.name = f'Close-call arrow {i + 1}'
    ln = c.line._get_or_add_ln(); ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
c = sp.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(X2 + 13.7), Inches(by + 3.76), Inches(X2 + 13.7), Inches(by + 4.2))
c.line.color.rgb = GREY; c.line.width = Pt(6); c.name = 'Close-call arrow down'
ln = c.line._get_or_add_ln(); ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
box(X2, by + 4.25, CW, 1.85, fill=AMBER, name='Refinement box')
text(X2 + 0.35, by + 4.25, CW - 0.7, 1.85, [[('Close calls: ', {'bold': True}), ('family style, GLM likelihood, second-opinion readers', {})]],
     color=WHITE, anchor=MSO_ANCHOR.MIDDLE, name='Refinement text')
text(X2, by + 6.25, CW, 0.7, ['Adapted from public Kaggle work (pretrained readers).'], color=MUTED, name='Close-call credit')

# ---- right column: our own models (grouped CV) ---------------------------------------------------
heading(X2, 28.2, 5, 'Our models, no extra data')
bars('Grouped cross-validation chart', [('TF-IDF + log. regression', 31.7, 'base'), ('Frozen Qwen3.5-4B + LR', 40.3, 'mid'),
     ('LoRA Qwen3.5-2B', 44.3, 'mid'), ('LoRA Qwen3.5-9B', 45.9, 'mid'), ('Average of 10 models', 49.2, 'best')],
     29.4, 4.5, 70)
text(X2, 33.95, CW, 0.7, ['Trained on the 2,699 texts only; grouped 5-fold CV.'], color=MUTED, name='CV caption')

# ---- right column: errors ------------------------------------------------------------------------
heading(X2, 34.95, 6, 'What is still hard')
picture(f'{BASE}/out/confusion.png', X2, 36.2, 8.4, 'Family confusion matrix of the 10-model average, row percentages')
text(X2 + 8.7, 36.3, CW - 8.7, 7.4, [
    [('GLM', {'bold': True}), (' is called Claude 43% of the time.', {})],
    [('Kimi, Qwen', {'bold': True}), (' drift to GPT.', {})],
    [('61%', {'bold': True}), (' of errors pick a sibling in the right family.', {})],
    [('Rows: true family; columns: predicted (%).', {'color': MUTED})],
], space_after=16, name='Errors text')

prs.save(f'{BASE}/name-that-llm-poster.pptx')
print('saved')
