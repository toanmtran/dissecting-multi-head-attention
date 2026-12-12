"""Set native slide text as full vector lines with the project's embedded print fonts."""
from io import BytesIO
import json
from pathlib import Path
import sys

import fitz
from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
EMU_PER_POINT = 12700
FACES = {
    bold: ROOT / "src/fonts" / f"SourceSans3-{weight}.ttf"
    for bold, weight in ((False, "Regular"), (True, "Bold"))
}
METRICS = {bold: fitz.Font(fontfile=str(path)) for bold, path in FACES.items()}
ALIASES = {False: "CourseSans", True: "CourseSansBold"}

def embedded_faces(slides):
    # Build the character map before passing the fonts to the PDF encoder.
    # This also keeps unused alternatives for spaces and punctuation out of the PDF.
    used=set()
    for slide in slides:
        for element in slide["elements"]:
            groups=[element.get("paragraphs", [])]
            groups.extend(cell["paragraphs"] for row in element.get("table",{}).get("rows",[])
                          for cell in row["cells"])
            for paragraphs in groups:
                for paragraph in paragraphs:
                    for run in paragraph.get("runs",[]):
                        used.update(map(ord,run.get("text","")))
    result={}
    for bold, path in FACES.items():
        with TTFont(path) as face:
            select=subset.Subsetter()
            select.populate(unicodes=used)
            select.subset(face)
            stream=BytesIO()
            face.save(stream)
            result[bold]=stream.getvalue()
    return result


def frame(box):
    x, y, width, height = (box[k] / EMU_PER_POINT for k in ("xEmu","yEmu","widthEmu","heightEmu"))
    return fitz.Rect(x, y, x + width, y + height)


def draw_text(page, box, paragraphs, default):
    if not paragraphs:
        return
    lines = []
    for paragraph in paragraphs:
        runs = paragraph.get("runs", [])
        if not runs:
            continue
        words = "".join(run.get("text", "") for run in runs)
        style = {**default, **paragraph.get("textStyle", {}), **runs[0].get("textStyle", {})}
        assert all(run.get("textStyle", {}) == runs[0].get("textStyle", {}) for run in runs)
        if words:
            lines.append((words, style))
    if not lines:
        return
    size = lines[0][1]["fontSize"] / 100
    leading = 1.19 * size
    # Center the lines around the native frame. Source Sans capitals rise about
    # 0.66 em above the baseline, and lowercase descenders extend below it.
    baseline = (box.y0 + box.y1) / 2 - (len(lines) - 1) * leading / 2 + .28 * size
    for i, (words, style) in enumerate(lines):
        bold = bool(style.get("bold"))
        assert abs(style["fontSize"]/100 - size)<.01
        width = METRICS[bold].text_length(words, fontsize=size)
        alignment = style.get("alignment", 1)
        x = box.x0 if alignment == 1 else box.x1 - width if alignment == 3 else (box.x0 + box.x1 - width)/2
        rgb = style["fill"]["color"]["value"]
        color = tuple(int(rgb[n:n+2],16)/255 for n in (0,2,4))
        assert x >= -1 and x+width < page.rect.width+1, words
        page.insert_text((x,baseline+i*leading), words, fontsize=size,
                         fontname=ALIASES[bold], color=color)


def draw_table(page, box, table):
    y = box.y0
    for row in table["rows"]:
        h = row["heightEmu"] / EMU_PER_POINT
        x = box.x0
        for width, cell in zip(table["columnWidths"], row["cells"]):
            w = width / EMU_PER_POINT
            left = cell.get("marginLeft", 0) / EMU_PER_POINT
            right = cell.get("marginRight", 0) / EMU_PER_POINT
            draw_text(page,fitz.Rect(x+left,y,x+w-right,y+h),cell["paragraphs"],cell["textStyle"])
            x += w
        y += h


def main():
    snapshot = json.loads((ROOT / "slides/deck_snapshot.json").read_text(encoding="utf-8"))
    faces=embedded_faces(snapshot["slides"])
    with fitz.open(stream=BytesIO(sys.stdin.buffer.read()),filetype="pdf") as deck:
        assert len(deck) == len(snapshot["slides"])
        for page, slide in zip(deck,snapshot["slides"]):
            for bold, source in faces.items():
                page.insert_font(fontname=ALIASES[bold],fontbuffer=source)
            for element in slide["elements"]:
                box = frame(element["bbox"])
                if "table" in element:
                    draw_table(page,box,element["table"])
                elif element.get("paragraphs"):
                    draw_text(page,box,element["paragraphs"],element.get("textStyle",{}))
        path = ROOT / "output/pdf/capstone_slides.pdf"
        path.write_bytes(deck.tobytes(garbage=4, deflate=True))
        print(f"Exported {len(deck)} slides to {path}")


if __name__ == "__main__":
    main()
