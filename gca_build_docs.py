#!/usr/bin/env python3
"""gca_build_docs.py -- converts the manuscript, SI, cover letter and response to the review (Markdown) to DOCX with page and line numbers, then to PDF.
Usage: python3 gca_build_docs.py <docs_dir> <figure_dir>"""
import re, shutil, subprocess, sys
from pathlib import Path
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DOCS = Path(sys.argv[1]); FIG = Path(sys.argv[2])


def prep_md(src, dst):
    s = src.read_text(encoding="utf-8")
    s = re.sub(r"!\[(.*?)\]\((\S+?\.png)\)", lambda m: f"![{m.group(1)}]({FIG / m.group(2)}){{width=6.3in}}", s)
    dst.write_text(s, encoding="utf-8")


def add_field(run, instr):
    for tag, text in (("begin", None), (None, instr), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag); run._r.append(el)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text; run._r.append(el)


def finish(path, line_numbers=True, spacing=1.5):
    d = docx.Document(path)
    for st in ("Normal", "Body Text", "First Paragraph", "Compact", "Caption", "Image Caption", "Table Caption"):
        try:
            f = d.styles[st].font; f.name = "Arial"; f.size = Pt(11 if st not in ("Caption", "Image Caption", "Table Caption", "Compact") else 9.5)
            d.styles[st].element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
            if st in ("Normal", "Body Text", "First Paragraph"):
                d.styles[st].paragraph_format.line_spacing = spacing
        except KeyError:
            pass
    for st in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        try:
            f = d.styles[st].font; f.name = "Arial"; f.color.rgb = RGBColor(0, 0, 0)
            f.size = Pt({"Title": 15, "Heading 1": 13, "Heading 2": 12, "Heading 3": 11}[st]); f.bold = True
        except KeyError:
            pass
    for sec in d.sections:
        sec.left_margin = sec.right_margin = Inches(1.0); sec.top_margin = sec.bottom_margin = Inches(1.0)
        if line_numbers:
            ln = OxmlElement("w:lnNumType"); ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "300")
            sec._sectPr.append(ln)
        p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
        p.alignment = 1; r = p.add_run(); add_field(r, "PAGE")
        sup = OxmlElement("w:suppressLineNumbers"); p._p.get_or_add_pPr().append(sup)
    for t in d.tables:
        t.style = d.styles["Table Grid"] if "Table Grid" in [s.name for s in d.styles] else t.style
        for row in t.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.line_spacing = 1.0
                    for run in para.runs:
                        run.font.size = Pt(8.5)
    d.core_properties.author = "Jonathan Karl Bily"
    d.save(path)


def build(md_name, out_name, line_numbers=True, spacing=1.5):
    tmp = DOCS / ("_" + md_name)
    prep_md(DOCS / md_name, tmp)
    out = DOCS / out_name
    subprocess.run(["pandoc", str(tmp), "-o", str(out), "--from", "markdown+pipe_tables+implicit_figures"], check=True)
    tmp.unlink()
    finish(out, line_numbers, spacing)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(DOCS), str(out)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("built", out.name)


if __name__ == "__main__":
    build("GCA_manuscript_v1.6.md", "GCA_Grand_Canal_Alsace_EPJET_manuscript_v1.6.docx")
    build("GCA_SI_v1.6.md", "GCA_Grand_Canal_Alsace_EPJET_SI_v1.6.docx", spacing=1.15)
    build("GCA_cover_letter_v1.6.md", "GCA_Grand_Canal_Alsace_EPJET_cover_letter_v1.6.docx", line_numbers=False, spacing=1.15)
    build("GCA_AI_use_enquiry_to_editors_v1.6.md", "GCA_Grand_Canal_Alsace_EPJET_AI_use_enquiry_v1.6.docx", line_numbers=False, spacing=1.15)
    build("GCA_response_to_review_v1.6.md", "GCA_internal_response_to_review_v1.6.docx", line_numbers=False, spacing=1.15)
