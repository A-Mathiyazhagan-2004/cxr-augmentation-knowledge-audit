"""Rating workbook + one-page instructions for the blinded radiologist plausibility study."""
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

OUT = Path(sys.argv[1])
ids = sorted(p.stem for p in (OUT / "images").glob("R*.png"))

Q = [("Q1 Realism", "1 = clearly digitally altered ... 5 = an unaltered clinical radiograph", '"1,2,3,4,5"'),
     ("Q2 Diagnostic quality", "Could this film be used for diagnosis?", '"Diagnostic,Limited,Non-diagnostic"'),
     ("Q3 Anatomy orientation", "Is the left-right anatomy as expected for a normal PA film?",
      '"Yes,No,Unsure"'),
     ("Q4 Main alteration seen", "The most obvious alteration, if any",
      '"None,Mirroring / laterality,Exposure / contrast,Field of view / cropping,Blur / sharpness,'
      'Rotation / positioning,Other"'),
     ("Q5 Clinical action", "What would you do with this film in practice?",
      '"Report,Report with caveat,Request repeat"'),
     ("Q6 Judged from side marker?", "Did a text / side marker (R, L, PA) drive your answer to Q3?",
      '"Yes,No,No marker visible"'),
     ("Comments", "Optional free text", None)]

wb = Workbook()
ins = wb.active; ins.title = "Instructions"
lines = [
    ("Chest radiograph plausibility rating", True),
    ("", False),
    ("Purpose: to judge whether each image looks like a real, unaltered frontal chest radiograph. Some images are "
     "unmodified; others have been digitally modified. There is no fixed proportion.", False),
    ("Images: 110 files R001-R110 in the 'images' folder (de-identified public research datasets). Please rate them "
     "in order, without going back, and without consulting anyone or any reference.", False),
    ("Viewing: any image viewer at full size; standard window. Time: about 45-60 minutes (20-30 s per image).", False),
    ("Answer on the 'Ratings' sheet using the drop-down lists:", False),
] + [(f"  {q}: {d}", False) for q, d, _ in Q] + [
    ("", False),
    ("Q1 guide: 5 = would not suspect any modification; 4 = probably unaltered; 3 = unsure; "
     "2 = probably altered; 1 = clearly altered.", False),
    ("Q2 guide: Diagnostic = reportable as is; Limited = reportable with reservations (exposure, positioning, "
     "field); Non-diagnostic = would not report.", False),
    ("Please also complete the 'Rater info' sheet (no name needed). Thank you for your time.", False)]
for i, (t, b) in enumerate(lines, 1):
    c = ins.cell(row=i, column=1, value=t); c.font = Font(bold=b, size=14 if b else 11)
    c.alignment = Alignment(wrap_text=True, vertical="top")
ins.column_dimensions["A"].width = 120

ws = wb.create_sheet("Ratings")
hdr = ["Image ID"] + [q for q, _, _ in Q]
fill = PatternFill("solid", fgColor="DDE7F3"); thin = Side(style="thin", color="999999")
for j, h in enumerate(hdr, 1):
    c = ws.cell(row=1, column=j, value=h)
    c.font = Font(bold=True); c.fill = fill; c.alignment = Alignment(wrap_text=True, horizontal="center")
for i, rid in enumerate(ids, 2):
    ws.cell(row=i, column=1, value=rid).font = Font(bold=True)
    for j in range(1, len(hdr) + 1):
        ws.cell(row=i, column=j).border = Border(top=thin, bottom=thin, left=thin, right=thin)
for j, (_, _, opts) in enumerate(Q, 2):
    col = ws.cell(row=1, column=j).column_letter
    ws.column_dimensions[col].width = 24 if opts else 50
    if opts:
        dv = DataValidation(type="list", formula1=opts, allow_blank=True, showErrorMessage=True)
        ws.add_data_validation(dv); dv.add(f"{col}2:{col}{len(ids) + 1}")
ws.column_dimensions["A"].width = 11
ws.freeze_panes = "B2"
ws.row_dimensions[1].height = 32

ri = wb.create_sheet("Rater info")
for i, (q, opts) in enumerate([("Rater code (any initials or number)", None),
                               ("Role", '"Consultant radiologist,Radiology resident,Other clinician"'),
                               ("Years of experience reading chest radiographs", None),
                               ("Date of rating", None),
                               ("Display used", '"Diagnostic monitor,Standard laptop/desktop monitor,Other"')], 1):
    ri.cell(row=i, column=1, value=q).font = Font(bold=True)
    if opts:
        dv = DataValidation(type="list", formula1=opts, allow_blank=True); ri.add_data_validation(dv); dv.add(f"B{i}")
ri.column_dimensions["A"].width = 48; ri.column_dimensions["B"].width = 36
wb.active = 1
wb.save(OUT / "rating_sheet.xlsx")

# one-page instructions (Word)
d = Document()
for s in d.sections:
    s.top_margin = s.bottom_margin = Cm(2); s.left_margin = s.right_margin = Cm(2.2)
d.styles["Normal"].font.size = Pt(11)
d.add_heading("Chest radiograph plausibility rating: instructions for the rater", 1)
d.add_paragraph("Thank you for helping. This takes about 45-60 minutes.")
for t in ["The folder 'images' holds 110 frontal chest radiographs (R001-R110) from de-identified public research "
          "datasets. No patient can be identified.",
          "Some images are unmodified and some have been digitally modified. There is no fixed proportion.",
          "Please rate the images in order, about 20-30 seconds each, without going back to change answers and "
          "without consulting anyone or any reference.",
          "Record your answers in 'rating_sheet.xlsx' (sheet 'Ratings') using the drop-down lists, and fill in the "
          "short 'Rater info' sheet. No name is needed.",
          "Return only the completed rating_sheet.xlsx."]:
    d.add_paragraph(t, style="List Bullet")
d.add_heading("Questions for each image", 2)
t = d.add_table(rows=1, cols=3); t.style = "Light Grid Accent 1"
for c, h in zip(t.rows[0].cells, ["Question", "What it asks", "Answers"]):
    c.text = h
for q, desc, opts in Q:
    r = t.add_row().cells
    r[0].text, r[1].text = q, desc
    r[2].text = opts.strip('"').replace(",", " / ") if opts else "free text"
d.add_heading("Realism scale (Q1)", 2)
for t_ in ["5: would not suspect any modification", "4: probably unaltered", "3: unsure",
           "2: probably altered", "1: clearly altered"]:
    d.add_paragraph(t_, style="List Bullet")
d.add_paragraph("Your ratings will be reported only in aggregate, with your role and experience, and "
                "acknowledged in the paper if you wish.")
d.save(OUT / "Instructions_for_rater.docx")
print("ok", len(ids))
