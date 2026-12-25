"""Turn a SQLite export of an Nsight Systems report into a zoomable HTML timeline.

    python scripts/timeline.py profiles/pytorch_baseline.sqlite

Writes profiles/pytorch_baseline.html, which works offline in any browser.
Add #START-END (milliseconds) to the page address to open it at a given range.
"""

import html
import json
import sqlite3
import sys
from pathlib import Path

PAGE = r'''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>__TITLE__</title><style>

body{font:15px system-ui,sans-serif;margin:24px;background:#fff;color:#1c1f23}h1{font-size:21px;margin:0 0 4px}p{margin:4px 0 14px;color:#50565e}
canvas{width:100%;height:330px;display:block;border:1px solid #d5d9de;cursor:grab}button{font:inherit;padding:5px 12px;margin:0 6px 12px 0}
#i{min-height:24px;margin-top:10px;font-weight:600}
</style>

<h1>__TITLE__</h1><p>__STEPS__ steps. Scroll to zoom, drag to move, point at a bar for details. The CPU rows show when work was queued or waited on; the GPU rows show when it ran.</p>
<button id="a">Whole run</button><button id="o">One step</button><button id="z">Zoom in</button><button id="y">Zoom out</button>
<canvas id="c"></canvas><div id="i"></div>
<script>

const R=__D__,T=__T__,c=document.getElementById('c'),x=c.getContext('2d'),I=document.getElementById('i'),L=150,H=58;let v0=0,v1=T,W=0,drag=null;
const P=['#2f6fb0','#c2571a','#2e8461','#8a4fa3','#a88200','#b83a5e','#3d7f8c','#6b6f76'],m={};let k=0;const col=n=>m[n.replace(/_\d+$/,'')]??=P[k++%P.length];
R.forEach(r=>r[1].forEach(e=>col(e[0]))); // fix colors up front so zooming never changes them
const X=t=>L+(t-v0)/(v1-v0)*(W-L);
function draw(){const d=devicePixelRatio||1;W=c.clientWidth;c.width=W*d;c.height=330*d;x.setTransform(d,0,0,d,0,0);x.clearRect(0,0,W,330);x.font='13px system-ui,sans-serif';x.textBaseline='middle';
R.forEach(([n,e],r)=>{const y=40+r*(H+12);x.fillStyle='#f1f3f5';x.fillRect(L,y,W-L,H);x.save();x.beginPath();x.rect(L,y,W-L,H);x.clip();
for(const[s,a,b]of e){if(b<v0||a>v1)continue;const p=X(a),w=Math.max(X(b)-p,.7);x.fillStyle=col(s);x.fillRect(p,y,w,H);if(w>4){x.fillStyle='#fff';x.fillRect(p+w-1,y,1,H)}
const l=Math.max(p,L),vw=p+w-l;if(vw>x.measureText(s).width+10){x.fillStyle='#fff';x.fillText(s,l+5,y+H/2)}}x.restore();x.fillStyle='#1c1f23';x.fillText(n,8,y+H/2)});
x.fillStyle='#50565e';for(let j=0;j<6;j++){const t=v0+(v1-v0)*j/6;x.fillText(t.toFixed(v1-v0<20?2:0)+' ms',X(t),18)}}
function set(a,b){let s=Math.min(Math.max(b-a,.05),T);a=Math.max(0,Math.min(a,T-s));v0=a;v1=a+s;draw()}
function zoom(f,t=(v0+v1)/2){set(t-(t-v0)*f,t+(v1-t)*f)}
const at=e=>v0+(e.offsetX-L)/(W-L)*(v1-v0);
c.onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?1.25:.8,Math.max(v0,at(e)))};c.onmousedown=e=>drag=[e.offsetX,v0,v1];onmouseup=()=>drag=null;
c.onmousemove=e=>{if(drag){const d=(e.offsetX-drag[0])/(W-L)*(drag[2]-drag[1]);set(drag[1]-d,drag[2]-d);return}
const r=Math.floor((e.offsetY-40)/(H+12)),t=at(e),h=R[r]&&e.offsetX>L&&R[r][1].find(q=>q[1]<=t&&q[2]>=t);I.textContent=h?`${h[0]}: ${(h[2]-h[1]).toFixed(3)} ms, starting at ${h[1].toFixed(2)} ms`:''};
a.onclick=()=>set(0,T);o.onclick=()=>{const s=T/__STEPS__,i=Math.floor(__STEPS__/2);set(i*s,(i+1)*s)};z.onclick=()=>zoom(.5);y.onclick=()=>zoom(2);
onresize=draw;const h=location.hash.match(/^#([\d.]+)-([\d.]+)$/);h?set(+h[1],+h[2]):draw()
</script>
</html>
'''


def build(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path}: no such file")
    db = sqlite3.connect(path)
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}

    def query(table, sql):
        # nsys omits a table entirely when it recorded no such events
        return db.execute(sql).fetchall() if table in tables else []

    ranges = query(
        "NVTX_EVENTS",
        "SELECT COALESCE(e.text, s.value), e.start, e.end FROM NVTX_EVENTS e "
        "LEFT JOIN StringIds s ON e.textId = s.id WHERE e.end IS NOT NULL",
    )
    window = next(((a, b) for name, a, b in ranges if name == "measured"), None)
    if window is None:
        raise ValueError(f"{path}: no 'measured' NVTX range; was workload.py profiled?")
    lo, hi = window
    kernels = query(
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id",
    )
    copies = query("CUPTI_ACTIVITY_KIND_MEMCPY", "SELECT bytes, start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY")
    gpu = query("TARGET_INFO_GPU", "SELECT name FROM TARGET_INFO_GPU LIMIT 1")
    db.close()

    def events(rows):
        return sorted(
            ([name, round((a - lo) / 1e6, 4), round((b - lo) / 1e6, 4)] for name, a, b in rows if b > lo and a < hi),
            key=lambda e: e[1],
        )

    steps = [r for r in ranges if r[0].startswith("step_")]
    phases = [r for r in ranges if r[0] != "measured" and not r[0].startswith("step_")]
    rows = [
        ["CPU: training step" if any(r[0] == "backward" for r in ranges) else "CPU: step", events(steps)],
        ["CPU: phase", events(phases)],
        ["GPU: kernels", events(kernels)],
        ["GPU: memory copies", events((f"copy {n / 1024:.1f} KiB", a, b) for n, a, b in copies)],
    ]
    title = path.stem + (f" on {gpu[0][0]}" if gpu else "")
    page = PAGE.replace("__TITLE__", html.escape(title)).replace("__STEPS__", str(len(steps)))
    page = page.replace("__T__", str((hi - lo) / 1e6)).replace("__D__", json.dumps(rows).replace("<", "\\u003c"))
    out = path.with_suffix(".html")
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: timeline.py REPORT.sqlite")
    try:
        print(f"Open in a browser: {build(sys.argv[1])}")
    except (ValueError, sqlite3.Error) as e:
        raise SystemExit(f"error: {e}")
