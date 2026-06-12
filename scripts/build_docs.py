#!/usr/bin/env python3
"""Konversi dokumen Markdown -> HTML standalone (render Mermaid + KaTeX + tema zkpass).

Markdown di-inline ke dalam HTML sehingga file bisa dibuka langsung (file://) tanpa server.
Butuh internet untuk memuat marked.js / mermaid / KaTeX dari CDN.

Pakai ulang: .venv/bin/python scripts/build_docs.py   (atau python3 scripts/build_docs.py)
Output: docs/penjelasan.html, docs/design.html  (artifact development, tidak disubmit)
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0A0B0A; --bg-soft:#111311; --surface:rgba(255,255,255,.04);
  --border:rgba(255,255,255,.10); --text:#EDEFEA; --muted:#9AA29A;
  --accent:#CDFB45; --accent-2:#7CF6C3;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);
  font-family:'Space Grotesk',Inter,system-ui,sans-serif;line-height:1.7;}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background:radial-gradient(60% 40% at 80% 0%,rgba(205,251,69,.10),transparent 60%),
             radial-gradient(40% 40% at 0% 100%,rgba(124,246,195,.07),transparent 60%);}
.wrap{position:relative;z-index:1;max-width:900px;margin:0 auto;padding:64px 28px 120px;}
.topbar{position:sticky;top:0;z-index:5;backdrop-filter:blur(8px);
  background:rgba(10,11,10,.7);border-bottom:1px solid var(--border);
  display:flex;gap:18px;align-items:center;padding:14px 28px;
  font-family:'JetBrains Mono',monospace;font-size:13px;letter-spacing:.05em;}
.topbar a{color:var(--muted);text-decoration:none;}
.topbar a:hover,.topbar a.active{color:var(--accent);}
.topbar .brand{color:var(--accent);font-weight:700;margin-right:auto;}
h1,h2,h3,h4{font-family:'Space Grotesk';letter-spacing:-.02em;line-height:1.2;margin:1.6em 0 .5em;}
h1{font-size:2.6em;margin-top:.2em;}
h2{font-size:1.7em;padding-top:.4em;border-top:1px solid var(--border);}
h3{font-size:1.25em;color:#fff;} h4{font-size:1.05em;color:var(--accent-2);}
h1,h2{position:relative;}
h2::after{content:"";display:block;width:54px;height:3px;background:var(--accent);margin-top:.35em;}
a{color:var(--accent);}
p,li{font-size:1.05em;}
strong{color:#fff;}
code{font-family:'JetBrains Mono',monospace;background:var(--bg-soft);
  border:1px solid var(--border);border-radius:6px;padding:.12em .4em;font-size:.88em;color:var(--accent-2);}
pre{background:var(--bg-soft);border:1px solid var(--border);border-radius:12px;
  padding:1em 1.2em;overflow:auto;}
pre code{background:none;border:none;padding:0;color:var(--text);}
blockquote{margin:1.2em 0;padding:.6em 1.2em;border-left:3px solid var(--accent);
  background:var(--surface);border-radius:0 10px 10px 0;color:var(--text);}
blockquote strong{color:var(--accent);}
table{border-collapse:collapse;width:100%;margin:1.2em 0;font-size:.95em;
  background:var(--surface);border-radius:10px;overflow:hidden;}
th,td{border:1px solid var(--border);padding:.55em .8em;text-align:left;}
th{color:var(--accent);background:rgba(205,251,69,.06);font-weight:600;}
hr{border:none;border-top:1px solid var(--border);margin:2.2em 0;}
.mermaid{background:var(--bg-soft);border:1px solid var(--border);border-radius:14px;
  padding:18px;margin:1.4em 0;text-align:center;}
.katex{color:var(--text);font-size:1.05em;}
ul,ol{padding-left:1.3em;}
img{max-width:100%;border-radius:10px;border:1px solid var(--border);}
</style>
</head>
<body>
<div class="topbar">
  <span class="brand">UTS Deep Learning</span>
  <a href="penjelasan.html" id="nav-penjelasan">Penjelasan</a>
  <a href="engineering.html" id="nav-engineering">Engineering</a>
  <a href="design.html" id="nav-design">Design Spec</a>
  <a href="../slides/index.html">Slides ↗</a>
</div>
<div class="wrap"><article id="content"></article></div>

<script id="md-src" type="text/markdown">__MARKDOWN__</script>
<script src="https://cdn.jsdelivr.net/npm/marked@13/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<script>
  // tandai tab aktif
  var here = location.pathname.split('/').pop();
  var nav = document.getElementById('nav-' + here.replace('.html',''));
  if (nav) nav.classList.add('active');

  // render markdown -> HTML, blok ```mermaid jadi <div class="mermaid">
  var md = document.getElementById('md-src').textContent;
  marked.use({ renderer: { code(code, lang){
    var t = (typeof code === 'object') ? code.text : code;
    var l = (typeof code === 'object') ? code.lang : lang;
    if (l === 'mermaid') return '<div class="mermaid">' + t + '</div>';
    return '<pre><code>' + t.replace(/&/g,'&amp;').replace(/</g,'&lt;') + '</code></pre>';
  }}});
  document.getElementById('content').innerHTML = marked.parse(md);

  // render diagram lalu rumus matematika
  mermaid.initialize({ startOnLoad:false, theme:'dark',
    themeVariables:{ primaryColor:'#111311', primaryTextColor:'#EDEFEA',
      lineColor:'#9AA29A', fontFamily:'JetBrains Mono, monospace' } });
  mermaid.run({ querySelector:'.mermaid' }).then(function(){
    renderMathInElement(document.body, { delimiters:[
      {left:'$$',right:'$$',display:true},
      {left:'$',right:'$',display:false} ], throwOnError:false });
  });
</script>
</body>
</html>
"""

def build(md_path: pathlib.Path, out_name: str, title: str):
    md = md_path.read_text(encoding="utf-8")
    # amankan agar tidak menutup tag <script> lebih awal
    md = md.replace("</script>", "<\\/script>")
    html = TEMPLATE.replace("__TITLE__", title).replace("__MARKDOWN__", md)
    (DOCS / out_name).write_text(html, encoding="utf-8")
    print(f"OK -> docs/{out_name}  ({len(md)} char markdown)")

build(ROOT / "PENJELASAN.md",  "penjelasan.html",  "Penjelasan — UTS Deep Learning")
build(ROOT / "ENGINEERING.md", "engineering.html", "Engineering Deep-Dive — UTS Deep Learning")
build(ROOT / "getdesign.md",   "design.html",      "Design Spec — UTS Deep Learning")
