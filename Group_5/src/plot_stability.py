from pathlib import Path
import csv
from statistics import mean

out = Path(__file__).resolve().parents[1] / "results"
def plot():
    """Write the stability curve after validating the full K range."""
    rows = list(csv.DictReader((out/"pendigits_sweep.csv").open()))
    scores = [float(r["nmi"]) for r in rows]
    if [int(r["k"]) for r in rows] != list(range(1, 201)):
        raise ValueError("Expected K=1..200")
    print(min(scores[49:]),max(scores[49:]),mean(scores[49:]))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 400" width="820" height="400" font-family="Arial" fill="#16334a"><rect width="100%" height="100%" fill="white"/>',
           '<text x="48" y="31" font-size="20">DenMune / Pen-Based Digits  ·  NMI theo K</text>']
    for i in range(6):
        y=340-i*56
        svg.append(f'<path d="M60 {y}H780" stroke="#dae4ee"/><text x="25" y="{y+5}">{i/5:.1f}</text>')
    for k in (1,25,50,75,100,125,150,175,200):
        svg.append(f'<text text-anchor="middle" x="{60+720*(k-1)/199}" y="367">{k}</text>')
    points=" ".join(f"{60+720*i/199:.1f},{340-280*v:.2f}" for i,v in enumerate(scores))
    svg.append(f'<polyline points="{points}" fill="none" stroke="#067f7b" stroke-width="3"/>')
    svg.append('<path d="M60 93.6H780" stroke="#bc5822" stroke-dasharray="5 4"/><text x="547" y="56" fill="#bc5822">Bảng 9 · NMI tốt nhất 0,88</text></svg>')
    (out/"stability.svg").write_text("".join(svg),encoding="utf8")


if __name__ == "__main__":
    plot()
