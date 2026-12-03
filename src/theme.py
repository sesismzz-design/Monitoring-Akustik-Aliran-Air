"""
theme.py
========
Tema visual dashboard: palet "air" (biru dan tosca), CSS global, dan animasi
(gelombang, gelembung, equalizer, fade-in). Dipanggil sekali dari app.py.

Semua animasi dimatikan otomatis bila pengguna memilih "kurangi gerakan" di sistemnya.
"""
from __future__ import annotations

import streamlit as st

# Palet (dipakai juga oleh src/plots.py)
DEEP = "#0B3C5D"     # biru laut dalam
OCEAN = "#0284C7"    # biru
CYAN = "#0891B2"     # biru-tosca
TEAL = "#14B8A6"     # tosca
AQUA = "#5EEAD4"     # aqua terang
MIST = "#E6F7FA"     # busa/kabut
FOAM = "#F4FBFD"     # latar

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&display=swap');
:root{
  --deep:#0B3C5D; --ocean:#0284C7; --cyan:#0891B2; --teal:#14B8A6; --aqua:#5EEAD4;
  --mist:#E6F7FA; --foam:#F4FBFD; --line:#CDEBF1; --ink:#0B2A3C;
}

/* ---------- Latar halaman ---------- */
.stApp{
  background:
    radial-gradient(1100px 480px at 92% -8%, #C9F1F3 0%, transparent 62%),
    radial-gradient(900px 520px at -8% 6%, #D3E8FA 0%, transparent 58%),
    var(--foam);
}
[data-testid="stHeader"]{background:transparent;}

/* ---------- Judul ---------- */
.stApp h1,.stApp h2,.stApp h3{font-family:'Poppins',system-ui,sans-serif;letter-spacing:-0.01em;}
.stApp h1{color:var(--deep);font-weight:700;}
.stApp h1::after{
  content:"";display:block;height:4px;width:72px;margin-top:8px;border-radius:4px;
  background:linear-gradient(90deg,var(--ocean),var(--teal),var(--aqua));
  animation:growbar 1.1s cubic-bezier(.2,.8,.2,1) both;
}
.stApp h2,.stApp h3{color:#0B4F6C;font-weight:600;}
@keyframes growbar{from{width:0;opacity:.2}to{width:72px;opacity:1}}

/* ---------- Muncul halus ---------- */
[data-testid="stElementContainer"],.element-container{animation:fadeup .55s ease both;}
@keyframes fadeup{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{
  background:linear-gradient(185deg,#E3F8FB 0%,#D2F0F4 55%,#BFE8EE 100%);
  border-right:1px solid var(--line);
}
[data-testid="stSidebarHeader"]::before{
  content:"💧 Aliran Air";font-family:'Poppins',sans-serif;font-weight:700;font-size:1.05rem;color:var(--deep);
}
[data-testid="stSidebarNav"] a,[data-testid="stSidebarNavLink"]{
  border-radius:12px;transition:background .2s,transform .2s,box-shadow .2s;
}
[data-testid="stSidebarNav"] a:hover,[data-testid="stSidebarNavLink"]:hover{
  background:rgba(20,184,166,.16);transform:translateX(3px);
}
[data-testid="stSidebarNav"] a[aria-current="page"],[data-testid="stSidebarNavLink"][aria-current="page"]{
  background:#fff;box-shadow:0 4px 14px rgba(8,145,178,.15);border-left:4px solid var(--teal);
}

[data-testid="stSidebar"] [data-testid="stAlert"]{
  background:rgba(255,255,255,.72);border:1px solid #BFE6EE;border-left:5px solid var(--teal);color:var(--ink);
}

/* ---------- Tombol ---------- */
button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,var(--ocean),var(--teal));border:0;color:#fff;border-radius:999px;
  font-weight:600;padding:.5rem 1.3rem;box-shadow:0 6px 16px rgba(2,132,199,.28);
  transition:transform .15s,box-shadow .2s,filter .2s;
}
button[data-testid="stBaseButton-primary"]:hover{
  transform:translateY(-2px);box-shadow:0 12px 24px rgba(20,184,166,.38);filter:saturate(1.15);color:#fff;
}
button[data-testid="stBaseButton-primary"]:active{transform:translateY(0)}
button[data-testid="stBaseButton-secondary"]{
  border-radius:999px;border:1px solid #9ADCE6;color:var(--deep);background:#fff;
  transition:background .2s,transform .15s,border-color .2s;
}
button[data-testid="stBaseButton-secondary"]:hover{
  background:var(--mist);border-color:var(--teal);color:var(--deep);transform:translateY(-1px);
}

/* ---------- Tab ---------- */
button[data-baseweb="tab"]{font-weight:600;font-family:'Poppins',sans-serif;font-size:.92rem;}
button[data-baseweb="tab"][aria-selected="true"]{color:#0E7490;}
div[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--ocean),var(--teal))!important;height:3px!important;border-radius:3px;}

/* ---------- Kartu metrik ---------- */
[data-testid="stMetric"]{
  background:#fff;border:1px solid var(--line);border-left:5px solid var(--teal);border-radius:16px;
  padding:14px 16px;box-shadow:0 8px 20px rgba(8,145,178,.09);transition:transform .2s,box-shadow .2s;
}
[data-testid="stMetric"]:hover{transform:translateY(-3px);box-shadow:0 14px 28px rgba(8,145,178,.17);}
[data-testid="stMetricLabel"]{color:#35687F;font-weight:500;}
[data-testid="stMetricValue"]{font-family:'Poppins',sans-serif;color:var(--deep);font-size:1.7rem;}
[data-testid="stMetricValue"] > div{white-space:normal;overflow:visible;text-overflow:clip;}

/* ---------- Komponen lain ---------- */
[data-testid="stAlert"]{border-radius:14px;border:1px solid rgba(8,145,178,.18);}
[data-testid="stExpander"] details{border-radius:14px;border:1px solid var(--line);background:#fff;}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;border:1px solid var(--line);}
[data-testid="stFileUploader"] section{border-radius:16px;border:2px dashed #7FD3DF;background:rgba(230,247,250,.6);}
.stProgress div[role="progressbar"] > div,[data-testid="stProgress"] div[role="progressbar"] > div{
  background:linear-gradient(90deg,var(--ocean),var(--teal),var(--aqua),var(--teal),var(--ocean))!important;
  background-size:200% 100%;animation:flow 2.2s linear infinite;
}
@keyframes flow{to{background-position:200% 0}}
hr{border-color:var(--line)!important;}

/* ---------- Penunjuk alur (stepper) ---------- */
.stp{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 18px 0;}
.stp span{
  padding:5px 12px;border-radius:999px;background:#E3F5F8;color:#0B4F6C;font-size:.78rem;
  border:1px solid #BFE6EE;white-space:nowrap;transition:transform .2s,box-shadow .2s;
}
.stp span:hover{transform:translateY(-2px);box-shadow:0 6px 12px rgba(8,145,178,.15);}
.stp span.on{
  color:#fff;border-color:transparent;font-weight:600;
  background:linear-gradient(110deg,var(--ocean),var(--teal),var(--ocean));background-size:200% 100%;
  animation:shimmer 3.5s linear infinite;box-shadow:0 6px 14px rgba(2,132,199,.28);
}
@keyframes shimmer{to{background-position:200% 0}}

/* ---------- Kartu indikator aliran ---------- */
.stat{
  --c:#0284C7;position:relative;border-left:8px solid var(--c);background:linear-gradient(100deg,color-mix(in srgb,var(--c) 11%,#fff),#fff 70%);
  padding:14px 18px 14px 20px;border-radius:14px;margin-bottom:10px;box-shadow:0 8px 20px rgba(8,145,178,.10);
}
.stat .k{font-size:.78rem;opacity:.7;letter-spacing:.06em}
.stat .v{font-family:'Poppins',sans-serif;font-size:1.6rem;font-weight:700;color:var(--c)}
.stat .m{font-size:.95rem}
.stat.pulse::after{
  content:"";position:absolute;right:20px;top:50%;width:14px;height:14px;margin-top:-7px;border-radius:50%;
  background:var(--c);animation:ping 1.8s ease-out infinite;
}
@keyframes ping{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--c) 55%,transparent)}100%{box-shadow:0 0 0 22px transparent}}

/* ---------- Banner utama (hero) ---------- */
.hero{
  position:relative;overflow:hidden;border-radius:24px;padding:34px 34px 74px 34px;margin:4px 0 18px 0;color:#fff;
  background:linear-gradient(125deg,#062F4A 0%,#0A5C86 42%,#0E8FA0 78%,#14B8A6 100%);
  box-shadow:0 18px 40px rgba(6,47,74,.28);
}
.hero .kick{font-size:.78rem;letter-spacing:.16em;color:#9FF0E4;font-weight:600}
.hero .ttl{font-family:'Poppins',sans-serif;font-weight:700;font-size:2.35rem;line-height:1.15;margin:8px 0 6px}
.hero .ttl em{font-style:normal;background:linear-gradient(90deg,#9FF0E4,#fff);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero .sub{max-width:640px;font-size:1.02rem;color:#D8F4F7;margin:0 0 14px}
.hero .chips{display:flex;flex-wrap:wrap;gap:8px;position:relative;z-index:3}
.hero .chips span{
  background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.28);padding:5px 13px;border-radius:999px;
  font-size:.82rem;backdrop-filter:blur(4px);transition:transform .2s,background .2s;
}
.hero .chips span:hover{transform:translateY(-3px);background:rgba(255,255,255,.26)}
.hero .eq{position:absolute;right:30px;bottom:72px;display:flex;align-items:flex-end;gap:5px;height:58px;opacity:.9;z-index:2}
@media (max-width:980px){.hero .eq{display:none}.hero .ttl{font-size:1.8rem}}
.hero .eq i{
  display:block;width:6px;height:100%;border-radius:4px;background:linear-gradient(180deg,#9FF0E4,#38BDF8);
  transform-origin:bottom;animation:eq 1.25s ease-in-out infinite;animation-delay:calc(var(--i) * -0.11s);
}
@keyframes eq{0%,100%{transform:scaleY(.18)}50%{transform:scaleY(var(--h,.9))}}
.hero .bub{position:absolute;inset:0;overflow:hidden;z-index:1;pointer-events:none}
.hero .bub b{
  position:absolute;bottom:-24px;left:var(--x);width:var(--s);height:var(--s);border-radius:50%;
  border:1.5px solid rgba(255,255,255,.55);background:radial-gradient(circle at 30% 30%,rgba(255,255,255,.55),rgba(255,255,255,.05));
  animation:rise var(--d) linear infinite;animation-delay:var(--dl);
}
@keyframes rise{0%{transform:translateY(0) translateX(0);opacity:0}12%{opacity:1}100%{transform:translateY(-330px) translateX(14px);opacity:0}}
.hero .wave{position:absolute;left:0;bottom:-1px;width:200%;height:64px;z-index:2;pointer-events:none}
.hero .wave.w1{fill:rgba(244,251,253,.35);animation:drift 11s linear infinite}
.hero .wave.w2{fill:rgba(244,251,253,.6);height:50px;animation:drift 17s linear infinite reverse}
.hero .wave.w3{fill:#F4FBFD;height:30px;animation:drift 24s linear infinite}
@keyframes drift{to{transform:translateX(-50%)}}

/* ---------- Kurangi gerakan ---------- */
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important;}
}
</style>
"""

_WAVE = ("M0 30 Q150 0 300 30 T600 30 T900 30 T1200 30 T1500 30 T1800 30 T2100 30 T2400 30 V64 H0 Z")


def apply() -> None:
    """Pasang CSS tema. Panggil sekali di app.py setelah st.set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(judul: str, aksen: str, subjudul: str, kicker: str, chips: list[str]) -> None:
    """Banner utama beranda dengan gelombang, gelembung, dan equalizer beranimasi."""
    hs = [.35, .7, .5, .95, .6, .85, .4, 1.0, .55, .8, .45, .9, .65, .3, .75, .5, .95, .6, .4, .85, .55, .7]
    eq = "".join(f'<i style="--i:{i};--h:{h}"></i>' for i, h in enumerate(hs))
    bub = [(6, 14, 9, 0), (17, 9, 12, 3), (29, 18, 10, 1), (42, 8, 13, 5), (55, 12, 9, 2),
           (66, 16, 11, 6), (78, 9, 12, 4), (88, 13, 10, 1.5), (95, 8, 14, 7)]
    bubbles = "".join(f'<b style="--x:{x}%;--s:{s}px;--d:{d}s;--dl:-{dl}s"></b>' for x, s, d, dl in bub)
    chip_html = "".join(f"<span>{c}</span>" for c in chips)
    waves = "".join(f'<svg class="wave {k}" viewBox="0 0 2400 64" preserveAspectRatio="none"><path d="{_WAVE}"/></svg>'
                    for k in ("w1", "w2", "w3"))
    html = (f'<div class="hero"><div class="bub">{bubbles}</div><div class="eq">{eq}</div>'
            f'<div class="kick">{kicker}</div>'
            f'<div class="ttl">{judul} <em>{aksen}</em></div>'
            f'<p class="sub">{subjudul}</p><div class="chips">{chip_html}</div>{waves}</div>')
    st.markdown(html, unsafe_allow_html=True)
