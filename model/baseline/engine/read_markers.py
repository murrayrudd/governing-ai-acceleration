"""Optional cross-check of frontier.csv against the exact 45-page PDF.
Usage: python read_markers.py supplied.pdf. Requires PyMuPDF and NumPy.
Marker indices are specific to this file and the PyMuPDF drawing order.
"""
from pathlib import Path
from datetime import date, timedelta
import sys
import hashlib
import fitz
import numpy as np

paper = Path(sys.argv[1])
digest = "1794d91beb21ed2e81dcdef7569857fe9d92c4145114c751dc639c974b3ea7ad"
if hashlib.sha256(paper.read_bytes()).hexdigest()!=digest:
    raise ValueError("Different PDF version. Check the layout and marker identities first.")
pdf = fitz.open(paper)
base = date(2024,1,1)
ticks = [(date(y,m,1)-base).days for y,m in
         [(2024,1),(2024,7),(2025,1),(2025,7),(2026,1),(2026,7),(2027,1)]]

def center(d):
    r = d["rect"]
    return [(r.x0+r.x1)/2,(r.y0+r.y1)/2]

def read(page,low,first):
    draws = pdf[page-1].get_drawings()
    ax = np.poly1d(np.polyfit([center(p)[0] for p in draws[2:9]],ticks,1))
    scores = np.arange(low,201,10)
    ay = np.poly1d(np.polyfit([center(p)[1] for p in draws[9:9+2*len(scores):2]],scores,1))
    markers = draws[first:first+18]
    assert all(len(d["items"])==8 and d["rect"].width<6 for d in markers)
    x,y = np.array([center(p) for p in markers]).T
    return ax(x),ay(y)

t,y = read(2,110,36)
t4,y4 = read(12,120,32)
print("Largest disagreement across figures, days and points:",max(abs(t4-t)),max(abs(y4-y)))
assert max(abs(t4-t))<.001 and max(abs(y4-y))<.001
check = Path(__file__).with_name("frontier.csv").read_text().splitlines()[1:]
assert len(check)==len(y)==18
for ti,yi,line in zip(t,y,check):
    di = (base+timedelta(days=round(ti))).isoformat()
    recorded,score = line.split(",")
    assert di==recorded and round(yi,2)==float(score)
    print(di,round(yi,2))
