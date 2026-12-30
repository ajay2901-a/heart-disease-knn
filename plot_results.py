"""Render a self-contained SVG for GitHub from the aggregate experiment output."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET


def render(report):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1100",
                     height="490", viewBox="0 0 1100 490", role="img")
    ET.SubElement(svg, "title").text = "KNN validation and holdout confusion matrix"
    navy, ink, grey = "#12293E", "#122E45", "#506678"
    teal, light, white = "#007F70", "#8AF2D5", "#FFFFFF"

    def rect(x, y, w, h, color, radius=0):
        ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h),
                      rx=str(radius), fill=color)

    def text(x, y, value, size=16, color=ink, bold=False, anchor="start"):
        attrs = {"font-family": "Arial, Helvetica, sans-serif", "font-size": str(size),
                 "font-weight": "700" if bold else "400", "text-anchor": anchor}
        ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color, **attrs).text = str(value)

    k = report["selected_k"]
    test = report["test"]
    scores = report["validation_balanced_accuracy"]
    rect(0, 0, 1100, 490, navy, 18)
    text(36, 39, "UCI  /  CLEVELAND", 15, light, True)
    text(35, 84, "Heart disease classification", 31, white, True)
    for x, label, value in [(580, "Selected k", k), (750, "Test accuracy", f"{test['accuracy']:.1%}"),
                            (925, "Test recall", f"{test['recall']:.1%}")]:
        text(x, 39, label, 16, "#C3D9E8")
        text(x, 84, value, 32, light, True)

    rect(24, 116, 602, 318, "#F6FAFC", 12)
    text(48, 153, "Neighbour selection", 21, ink, True)
    text(48, 180, "Mean balanced accuracy across five validation folds", 16, grey)
    low = min(0.76, min(scores.values()) - 0.01)
    high = max(0.84, max(scores.values()) + 0.01)
    for tick in range(5):
        y = 220 + tick * 36
        rect(102, y, 490, 1, "#D5E0E7")
        text(87, y + 5, f"{high - tick * (high - low) / 4:.0%}", 14, grey, anchor="end")
    coords = [(108 + 475 * i / (len(scores) - 1), 220 + 144 * (high - v) / (high - low))
              for i, v in enumerate(scores.values())]
    ET.SubElement(svg, "polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in coords),
                  fill="none", stroke=teal, **{"stroke-width": "3"})
    for (x, y), (key, score) in zip(coords, scores.items()):
        chosen = int(key) == k
        if chosen:
            text(x, y - 16, f"{score:.1%}", 16, teal, True, "middle")
        ET.SubElement(svg, "circle", cx=str(x), cy=str(y), r="8" if chosen else "5",
                      fill=teal if chosen else white, stroke=teal, **{"stroke-width": "3"})
        text(x, 398, key, 16, teal if chosen else grey, chosen, "middle")
    text(62, 398, "k", 16, ink, True)

    rect(642, 116, 434, 318, "#F6FAFC", 12)
    text(666, 153, "Held-out predictions", 21, ink, True)
    text(666, 180, f"{report['test_rows']} test records  /  {test['tp'] + test['tn']} correct", 16, grey)
    for x, label in [(831, "Predicted 0"), (980, "Predicted 1")]:
        text(x, 216, label, 15, grey, True, "middle")
    for y, label in [(271, "Actual 0"), (363, "Actual 1")]:
        text(666, y + 4, label, 15, grey, True)
    for i, key in enumerate(("tn", "fp", "fn", "tp")):
        x, y = 760 + (i % 2) * 149, 229 + (i // 2) * 92
        correct = key in ("tn", "tp")
        rect(x, y, 141, 84, teal if correct else "#FDE7D9", 7)
        text(x + 71, y + 52, test[key], 29, white if correct else "#883B1F", True, "middle")
    text(36, 468, "0 = absent     /     1 = present     •     Educational benchmark only", 16, "#CBDFED")
    text(1064, 468, f"Random seed {report['seed']}", 16, light, True, "end")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    summary = json.loads(Path("results.json").read_text(encoding="utf-8"))
    Path("results.svg").write_text(render(summary), encoding="utf-8")
