"""sim2webgl (Community Edition) — Single-file offline WebGL2 exporter for 3D simulation meshes."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Optional, Union

import numpy as np

__version__ = "0.1.0"
MAX_COMMUNITY_TRIANGLES = 25_000
PRO_URL = "https://lhxplorer3.gumroad.com/l/sim2webgl-pro"


class MeshSizeLimitError(ValueError):
    """Raised when a mesh exceeds the Community Edition triangle limit."""


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #090d16; color: #e2e8f0; overflow: hidden; height: 100vh; display: flex; flex-direction: column; }
  header { height: 50px; background: #0f172a; border-bottom: 1px solid #1e293b; padding: 0 18px; display: flex; align-items: center; justify-content: space-between; }
  h1 { font-size: 14px; font-weight: 600; color: #f8fafc; }
  .meta { font-family: monospace; font-size: 11.5px; color: #94a3b8; }
  .btn { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; padding: 5px 10px; border-radius: 6px; font-size: 11.5px; cursor: pointer; }
  .btn:hover { background: #334155; }
  main { flex: 1; position: relative; }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .cbar-box { position: absolute; bottom: 18px; right: 18px; width: 250px; background: rgba(15,23,42,0.92); border: 1px solid #1e293b; border-radius: 8px; padding: 10px 12px; }
  .row { display: flex; justify-content: space-between; font-size: 11px; color: #cbd5e1; }
  .bar { height: 10px; border-radius: 4px; margin: 6px 0 4px 0; background: linear-gradient(90deg,#440154,#21918c,#fde725); border: 1px solid #334155; }
  .nums { display: flex; justify-content: space-between; font-family: monospace; font-size: 10.5px; color: #94a3b8; }
  .foot { position: absolute; bottom: 18px; left: 18px; font-size: 11px; color: #94a3b8; background: rgba(15,23,42,0.88); padding: 6px 10px; border-radius: 6px; border: 1px solid #1e293b; }
  .foot a { color: #38bdf8; text-decoration: none; }
  .foot a:hover { text-decoration: underline; }
</style>
</head>
<body>
<header>
  <div>
    <h1>__TITLE__</h1>
    <div class="meta" id="meshStats"></div>
  </div>
  <div style="display:flex;gap:8px;">
    <button class="btn" id="btnSpin">Auto-Rotate: ON</button>
    <button class="btn" id="btnReset">Reset View</button>
  </div>
</header>
<main>
  <canvas id="gl"></canvas>
  <div class="cbar-box">
    <div class="row"><span id="fName"></span><span id="fUnit" style="font-family:monospace;color:#38bdf8;"></span></div>
    <div class="bar"></div>
    <div class="nums"><span id="vMin"></span><span id="vMid"></span><span id="vMax"></span></div>
  </div>
  <div class="foot">
    Drag: Orbit &middot; Right-drag: Pan &middot; Wheel: Zoom &middot;
    Built with <a href="https://github.com/haoxiangNtu/sim2webgl" target="_blank" rel="noopener">sim2webgl</a>
    (<a href="https://lhxplorer3.gumroad.com/l/sim2webgl-pro" target="_blank" rel="noopener">Pro: 1M+ faces &amp; X/Y/Z slicer</a>)
  </div>
</main>
<script>
const P = __PAYLOAD__;
function f32(b){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Float32Array(u.buffer);}
function u32(b){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Uint32Array(u.buffer);}
const X=f32(P.v), F=u32(P.f), S=f32(P.s);
const nV=X.length/3, nF=F.length/3;
document.getElementById('meshStats').textContent = `${nV.toLocaleString()} vertices | ${nF.toLocaleString()} triangles | P95: ${P.p95.toFixed(3)} ${P.unit}`;
document.getElementById('fName').textContent = P.field_name;
document.getElementById('fUnit').textContent = P.unit;
document.getElementById('vMin').textContent = P.min.toFixed(3);
document.getElementById('vMid').textContent = (0.5*(P.min+P.max)).toFixed(3);
document.getElementById('vMax').textContent = P.max.toFixed(3);

let mn=[1e9,1e9,1e9], mx=[-1e9,-1e9,-1e9];
for(let i=0;i<nV;i++)for(let d=0;d<3;d++){const v=X[3*i+d];if(v<mn[d])mn[d]=v;if(v>mx[d])mx[d]=v;}
const ctr=[(mn[0]+mx[0])/2,(mn[1]+mx[1])/2,(mn[2]+mx[2])/2];
const rad=Math.max(1e-6,Math.hypot(mx[0]-mn[0],mx[1]-mn[1],mx[2]-mn[2])*0.5);

const N=new Float32Array(X.length);
for(let t=0;t<nF;t++){
  const a=F[3*t],b=F[3*t+1],c=F[3*t+2];
  const ax=X[3*b]-X[3*a],ay=X[3*b+1]-X[3*a+1],az=X[3*b+2]-X[3*a+2];
  const bx=X[3*c]-X[3*a],by=X[3*c+1]-X[3*a+1],bz=X[3*c+2]-X[3*a+2];
  const nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx;
  N[3*a]+=nx;N[3*a+1]+=ny;N[3*a+2]+=nz;
  N[3*b]+=nx;N[3*b+1]+=ny;N[3*b+2]+=nz;
  N[3*c]+=nx;N[3*c+1]+=ny;N[3*c+2]+=nz;
}
for(let i=0;i<nV;i++){const l=Math.hypot(N[3*i],N[3*i+1],N[3*i+2])||1;N[3*i]/=l;N[3*i+1]/=l;N[3*i+2]/=l;}

const cv=document.getElementById('gl'), gl=cv.getContext('webgl2',{antialias:true});
const vs=`#version 300 es
layout(location=0) in vec3 aP;
layout(location=1) in vec3 aN;
layout(location=2) in float aS;
uniform mat4 uM; uniform vec3 uC; uniform float uR;
out vec3 vN; out float vS;
void main(){ vN=aN; vS=aS; gl_Position=uM*vec4((aP-uC)*uR,1.0); }`;
const fs=`#version 300 es
precision highp float;
in vec3 vN; in float vS;
uniform float uLo; uniform float uHi;
out vec4 o;
void main(){
  float t=clamp((vS-uLo)/max(1e-8,uHi-uLo),0.0,1.0);
  vec3 c=mix(mix(vec3(0.267,0.005,0.329),vec3(0.128,0.567,0.551),clamp(t*2.0,0.0,1.0)),
             vec3(0.993,0.906,0.144),clamp((t-0.5)*2.0,0.0,1.0));
  vec3 n=normalize(gl_FrontFacing?vN:-vN);
  float d=0.32+0.55*max(dot(n,normalize(vec3(0.5,0.7,0.6))),0.0)+0.20*max(dot(n,normalize(vec3(-0.6,-0.3,0.5))),0.0);
  o=vec4(c*d,1.0);
}`;
function sh(t,s){const q=gl.createShader(t);gl.shaderSource(q,s);gl.compileShader(q);return q;}
const pr=gl.createProgram();gl.attachShader(pr,sh(gl.VERTEX_SHADER,vs));gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(pr);
const vao=gl.createVertexArray();gl.bindVertexArray(vao);
function buf(tg,ar,lc,sz){const b=gl.createBuffer();gl.bindBuffer(tg,b);gl.bufferData(tg,ar,gl.STATIC_DRAW);if(lc>=0){gl.enableVertexAttribArray(lc);gl.vertexAttribPointer(lc,sz,gl.FLOAT,false,0,0);}}
buf(gl.ARRAY_BUFFER,X,0,3);buf(gl.ARRAY_BUFFER,N,1,3);buf(gl.ARRAY_BUFFER,S,2,1);buf(gl.ELEMENT_ARRAY_BUFFER,F,-1,0);

let yaw=-0.6,pitch=0.4,dist=2.4,px=0,py=0,drag=false,bt=0,lx=0,ly=0,spin=true;
cv.oncontextmenu=e=>e.preventDefault();
cv.onmousedown=e=>{drag=true;bt=e.button;lx=e.clientX;ly=e.clientY;};
window.onmouseup=()=>drag=false;
window.onmousemove=e=>{if(!drag)return;const dx=e.clientX-lx,dy=e.clientY-ly;lx=e.clientX;ly=e.clientY;if(bt===0){yaw+=dx*0.008;pitch=Math.max(-1.45,Math.min(1.45,pitch+dy*0.008));}else{px+=dx*0.0025;py-=dy*0.0025;}};
cv.onwheel=e=>{e.preventDefault();dist=Math.max(0.7,Math.min(8.0,dist*(1+e.deltaY*0.001)));};
document.getElementById('btnReset').onclick=()=>{yaw=-0.6;pitch=0.4;dist=2.4;px=0;py=0;};
document.getElementById('btnSpin').onclick=e=>{spin=!spin;e.target.textContent=spin?'Auto-Rotate: ON':'Auto-Rotate: OFF';};

function mm(a,b){const o=new Float32Array(16);for(let i=0;i<4;i++)for(let j=0;j<4;j++)o[j*4+i]=a[i]*b[j*4]+a[4+i]*b[j*4+1]+a[8+i]*b[j*4+2]+a[12+i]*b[j*4+3];return o;}
function ps(f,a,n,z){const t=1/Math.tan(f/2),d=1/(n-z);return new Float32Array([t/a,0,0,0,0,t,0,0,0,0,(z+n)*d,-1,0,0,2*z*n*d,0]);}
function loop(){
  const dpr=Math.min(window.devicePixelRatio||1,2),w=Math.floor(cv.clientWidth*dpr),h=Math.floor(cv.clientHeight*dpr);
  if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
  gl.viewport(0,0,w,h);gl.clearColor(0.035,0.051,0.086,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
  if(spin&&!drag)yaw+=0.003;
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const ry=new Float32Array([cy,0,-sy,0,0,1,0,0,sy,0,cy,0,0,0,0,1]);
  const rx=new Float32Array([1,0,0,0,0,cp,sp,0,0,-sp,cp,0,0,0,0,1]);
  const tr=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,px,py,-dist,1]);
  const mvp=mm(ps(0.68,w/Math.max(1,h),0.05,25),mm(tr,mm(rx,ry)));
  gl.useProgram(pr);gl.bindVertexArray(vao);
  gl.uniformMatrix4fv(gl.getUniformLocation(pr,'uM'),false,mvp);
  gl.uniform3fv(gl.getUniformLocation(pr,'uC'),ctr);
  gl.uniform1f(gl.getUniformLocation(pr,'uR'),1/rad);
  gl.uniform1f(gl.getUniformLocation(pr,'uLo'),P.min);
  gl.uniform1f(gl.getUniformLocation(pr,'uHi'),P.max);
  gl.drawElements(gl.TRIANGLES,F.length,gl.UNSIGNED_INT,0);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def load_stl_numpy(path: Union[str, Path]) -> tuple[np.ndarray, np.ndarray]:
    """Zero-dependency binary/ASCII STL loader using pure NumPy."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n_tri = struct.unpack("<I", raw[80:84])[0]
        if 84 + n_tri * 50 == len(raw):
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            recs = np.frombuffer(raw, dtype=dt, offset=84)
            pts = recs["v"].reshape(-1, 3)
            verts, inv = np.unique(pts, axis=0, return_inverse=True)
            faces = inv.reshape(-1, 3).astype(np.uint32)
            return verts.astype(np.float32), faces

    # ASCII STL fallback
    coords = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("vertex "):
            parts = s.split()
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not coords or len(coords) % 3 != 0:
        raise ValueError(f"Could not parse STL geometry from {path}")
    pts = np.asarray(coords, dtype=np.float32)
    verts, inv = np.unique(pts, axis=0, return_inverse=True)
    return verts.astype(np.float32), inv.reshape(-1, 3).astype(np.uint32)


def export_webgl2_html(
    vertices: np.ndarray,
    faces: np.ndarray,
    scalar: Optional[np.ndarray] = None,
    field_name: str = "Scalar Field",
    unit: str = "",
    title: str = "3D Simulation Viewer",
    out_html: Union[str, Path] = "viewer.html",
) -> dict:
    """Export a triangle mesh (<=25,000 faces) and vertex scalar field to a single offline WebGL2 HTML file."""
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {f.shape}")

    if len(f) > MAX_COMMUNITY_TRIANGLES:
        raise MeshSizeLimitError(
            f"Mesh has {len(f):,} triangles (sim2webgl Community Edition limit: {MAX_COMMUNITY_TRIANGLES:,}).\n"
            f"For 1M+ triangle quantized meshes, real-time X/Y/Z shader cross-section slicing, "
            f"multi-field switching, deformation warp animation, and 4 colormaps, use Sim2WebGL Pro ($39):\n"
            f"  {PRO_URL}"
        )

    if scalar is None:
        s = v[:, 2].astype(np.float32)
        if field_name == "Scalar Field":
            field_name = "Coordinate Z"
    else:
        s = np.asarray(scalar, dtype=np.float32).ravel()
        if len(s) != len(v):
            raise ValueError(f"scalar length {len(s)} must match vertex count {len(v)}")

    payload = {
        "v": _b64(v),
        "f": _b64(f),
        "s": _b64(s),
        "field_name": field_name,
        "unit": unit,
        "min": float(np.min(s)),
        "p95": float(np.percentile(s, 95)),
        "max": float(np.max(s)),
    }
    html = (
        _HTML_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    )
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return {
        "out_html": str(out_path),
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "vertices": int(len(v)),
        "triangles": int(len(f)),
        "field_name": field_name,
    }
