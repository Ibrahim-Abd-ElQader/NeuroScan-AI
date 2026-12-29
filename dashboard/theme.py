"""Visual theme for NeuroScan AI: dark radiology HUD look with high-contrast widgets."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import streamlit as st

HERO_BG_PATH: Path = Path(__file__).resolve().parent / "assets" / "hero_bg.jpg"

_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');
:root{
  --bg-top:#05080f;
  --bg-bottom:#0a1626;
  --panel:rgba(12,24,38,0.75);
  --panel-border:rgba(34,211,238,0.16);
  --cyan:#22d3ee;
  --blue:#3b82f6;
  --teal:#2dd4bf;
  --neon-soft:rgba(34,211,238,0.35);
  --ink:#e8f2ff;
  --muted:#94a3b8;
}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important;}
[data-testid="stHeader"]{background:transparent!important;height:0!important;min-height:0!important;overflow:visible!important;}
[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important;}
[data-testid="stAppViewContainer"]{
  background-color:#05080f!important;
  background-image:
    radial-gradient(rgba(56,189,248,0.12) 1px, transparent 1px),
    radial-gradient(ellipse 760px 440px at 50% 18%, rgba(34,211,238,0.13), rgba(37,99,235,0.06) 48%, transparent 74%),
    linear-gradient(180deg,#05080f 0%,#0a1626 100%)!important;
  background-size:26px 26px, 100% 100%, 100% 100%!important;
  color:var(--ink)!important;
}
[data-testid="stMainBlockContainer"]{
  padding-top:0!important;
  padding-bottom:2.5rem!important;
  max-width:1280px!important;
}
html,body,[class*="css"]{
  font-family:'Inter','Space Grotesk',system-ui,sans-serif;
  color:var(--ink);
}
h1,h2,h3,h4,p,li,label,span{color:var(--ink);}
/* Full-width sticky header */
.ns-sticky-header{
  position:sticky;
  top:0;
  z-index:999;
  margin:0 -1rem 0.9rem -1rem;
  padding:0.85rem 1.75rem;
  background:rgba(5,8,15,0.88);
  backdrop-filter:blur(16px);
  -webkit-backdrop-filter:blur(16px);
  border-bottom:1px solid rgba(34,211,238,0.16);
  box-shadow:0 8px 28px rgba(0,0,0,0.45);
  display:flex;
  align-items:center;
  justify-content:flex-start;
  gap:1rem;
}
.ns-header-left{
  display:flex;
  align-items:center;
  gap:0.85rem;
  min-width:0;
}
.ns-brand-wrap{
  display:flex;
  align-items:center;
  gap:0.65rem;
  text-decoration:none!important;
}
.ns-brand-glyph{
  width:36px;
  height:36px;
  flex-shrink:0;
  filter:drop-shadow(0 0 10px rgba(34,211,238,0.55));
}
.ns-brand-text{
  font-family:'Space Grotesk','Inter',sans-serif;
  font-size:1.34rem;
  font-weight:700;
  letter-spacing:-0.02em;
  white-space:nowrap;
}
.ns-brand-main{color:#ffffff;}
.ns-brand-ai{color:#22d3ee;}
.ns-header-divider{
  width:1px;
  height:20px;
  background:rgba(148,163,184,0.32);
  flex-shrink:0;
}
.ns-header-tagline{
  font-size:0.9rem;
  color:#94a3b8;
  font-weight:400;
  white-space:nowrap;
  overflow:hidden;
  text-overflow:ellipsis;
}
/* Centered 6-link navigation row: equal widths, equal gaps, vertically aligned */
.st-key-ns_nav_bar{
  width:100%!important;
  max-width:1120px!important;
  margin:0 auto 1.15rem auto!important;
}
.st-key-ns_nav_bar [data-testid="stElementContainer"],
.st-key-ns_nav_bar [data-testid="stPageLink"]{
  width:100%!important;
  min-width:0!important;
  margin:0!important;
}
.st-key-ns_nav_bar [data-testid="stPageLink-NavLink"]{
  width:100%!important;
  height:42px!important;
  min-height:42px!important;
  padding:0 0.75rem!important;
  margin:0!important;
  display:flex!important;
  align-items:center!important;
  justify-content:center!important;
  gap:0.42rem!important;
  border-radius:999px!important;
  background:rgba(12,24,38,0.62)!important;
  border:1px solid rgba(34,211,238,0.34)!important;
  text-decoration:none!important;
  box-sizing:border-box!important;
  transition:all 0.2s ease!important;
}
.st-key-ns_nav_bar [data-testid="stPageLink-NavLink"]:hover{
  background:rgba(34,211,238,0.14)!important;
  border-color:#22d3ee!important;
  box-shadow:0 0 18px rgba(34,211,238,0.24)!important;
}
.st-key-ns_nav_bar [data-testid="stPageLink-NavLink"] p,
.st-key-ns_nav_bar [data-testid="stPageLink-NavLink"] span{
  color:#e8f2ff!important;
  font-size:0.86rem!important;
  font-weight:600!important;
  white-space:nowrap!important;
  overflow:hidden!important;
  text-overflow:ellipsis!important;
  margin:0!important;
  line-height:1!important;
}
.st-key-ns_nav_active [data-testid="stPageLink-NavLink"]{
  background:#22d3ee!important;
  border:1px solid #22d3ee!important;
  box-shadow:0 0 22px rgba(34,211,238,0.48)!important;
}
.st-key-ns_nav_active [data-testid="stPageLink-NavLink"]:hover{
  background:#38e1f7!important;
  border-color:#38e1f7!important;
}
.st-key-ns_nav_active [data-testid="stPageLink-NavLink"] p,
.st-key-ns_nav_active [data-testid="stPageLink-NavLink"] span,
.st-key-ns_nav_active [data-testid="stPageLink-NavLink"] svg{
  color:#05080f!important;
  fill:#05080f!important;
  font-weight:700!important;
}
/* Hero section: 55/45 two-column grid with hero_bg.jpg cover + dark overlay + cyan glow */
.ns-hero-stage{
  position:relative;
  padding:2.5rem 2.4rem 2.75rem 2.4rem;
  margin-bottom:1.35rem;
  border-radius:22px;
  border:1px solid rgba(34,211,238,0.20);
  box-shadow:0 22px 54px rgba(0,0,0,0.52),0 0 38px rgba(34,211,238,0.08);
  background-size:cover;
  background-position:center;
  background-repeat:no-repeat;
  overflow:hidden;
}
.ns-hero-arc{
  position:absolute;
  left:0;
  right:0;
  bottom:-2px;
  width:100%;
  height:70px;
  pointer-events:none;
  z-index:1;
}
.ns-hero-grid{
  position:relative;
  z-index:2;
  display:grid;
  grid-template-columns:minmax(0,55fr) minmax(0,45fr);
  gap:2.2rem;
  align-items:center;
}
.ns-hero-copy{
  display:flex;
  flex-direction:column;
  align-items:flex-start;
  text-align:left;
}
.ns-hero-h1{
  margin:0 0 0.85rem 0;
  font-family:'Inter','Space Grotesk',sans-serif;
  font-size:clamp(2.2rem,3.8vw,3.45rem);
  font-weight:800;
  line-height:1.12;
  letter-spacing:-0.025em;
  color:#ffffff;
}
.ns-grad-text{
  background:linear-gradient(90deg,#22d3ee 0%,#38bdf8 52%,#3b82f6 100%);
  -webkit-background-clip:text;
  background-clip:text;
  -webkit-text-fill-color:transparent;
}
.ns-hero-tagline{
  margin:0 0 0.9rem 0;
  font-size:1.3rem;
  font-weight:700;
  color:#f1f5f9;
  letter-spacing:-0.01em;
}
.ns-hero-desc{
  margin:0 0 1.85rem 0;
  font-size:1rem;
  line-height:1.65;
  color:#cbd5e1;
  max-width:32rem;
}
.ns-cta{
  display:inline-flex;
  align-items:center;
  gap:0.75rem;
  padding:0.9rem 2rem;
  border-radius:999px;
  background:linear-gradient(90deg,#22d3ee 0%,#0ea5e9 46%,#2563eb 100%);
  color:#ffffff!important;
  font-size:1rem;
  font-weight:700;
  letter-spacing:0.01em;
  text-decoration:none!important;
  border:1px solid rgba(186,230,253,0.45);
  box-shadow:0 0 28px rgba(34,211,238,0.48),0 10px 26px rgba(37,99,235,0.36);
  transition:transform 0.22s ease,box-shadow 0.22s ease,filter 0.22s ease;
}
.ns-cta:hover{
  transform:translateY(-2px);
  box-shadow:0 0 38px rgba(34,211,238,0.68),0 14px 30px rgba(37,99,235,0.45);
  filter:brightness(1.06);
  color:#ffffff!important;
}
.ns-cta-icon,.ns-cta-arrow{
  width:20px;
  height:20px;
  flex-shrink:0;
}
/* Right side: MRI HUD frame + overlapping floating cards */
.ns-hero-visual{
  position:relative;
  display:flex;
  align-items:center;
  justify-content:center;
  padding:0.5rem 2.35rem 0.5rem 0.5rem;
}
.ns-mri-hud{
  position:relative;
  width:100%;
  max-width:330px;
  aspect-ratio:1/1;
  padding:15px;
  border-radius:22px;
  background:radial-gradient(circle at 50% 45%,rgba(14,35,62,0.84) 0%,rgba(5,11,22,0.95) 75%);
  border:1px solid rgba(34,211,238,0.24);
  box-shadow:0 0 44px rgba(34,211,238,0.20),0 20px 50px rgba(0,0,0,0.65);
}
.ns-mri-img-wrap{
  width:100%;
  height:100%;
  border-radius:16px;
  overflow:hidden;
  position:relative;
  background:#040a14;
  border:1px solid rgba(56,189,248,0.20);
}
.ns-mri-img{
  width:100%;
  height:100%;
  object-fit:cover;
  display:block;
  filter:contrast(1.12) brightness(1.04) saturate(1.15);
}
.ns-mri-tint{
  position:absolute;
  inset:0;
  pointer-events:none;
  background:
    radial-gradient(circle at 50% 50%,rgba(34,211,238,0.06) 35%,rgba(5,12,24,0.52) 100%),
    linear-gradient(180deg,rgba(56,189,248,0.10),rgba(37,99,235,0.08));
  mix-blend-mode:screen;
}
.ns-mri-placeholder{
  width:100%;
  height:100%;
  display:flex;
  flex-direction:column;
  align-items:center;
  justify-content:center;
  gap:0.75rem;
  background:radial-gradient(circle at 50% 50%,rgba(34,211,238,0.16) 0%,rgba(10,22,38,0.88) 62%,#040912 100%);
  color:#7dd3fc;
  font-size:0.82rem;
  letter-spacing:0.12em;
  text-transform:uppercase;
}
.ns-mri-placeholder-ring{
  width:128px;
  height:128px;
  border-radius:50%;
  border:2px dashed rgba(34,211,238,0.45);
  box-shadow:0 0 28px rgba(34,211,238,0.22),inset 0 0 24px rgba(34,211,238,0.18);
}
.ns-hud-corner{
  position:absolute;
  width:24px;
  height:24px;
  pointer-events:none;
  border-color:#22d3ee;
  border-style:solid;
  border-width:0;
  filter:drop-shadow(0 0 6px rgba(34,211,238,0.82));
}
.ns-hud-corner.tl{top:-2px;left:-2px;border-top-width:2px;border-left-width:2px;border-top-left-radius:6px;}
.ns-hud-corner.tr{top:-2px;right:-2px;border-top-width:2px;border-right-width:2px;border-top-right-radius:6px;}
.ns-hud-corner.bl{bottom:-2px;left:-2px;border-bottom-width:2px;border-left-width:2px;border-bottom-left-radius:6px;}
.ns-hud-corner.br{bottom:-2px;right:-2px;border-bottom-width:2px;border-right-width:2px;border-bottom-right-radius:6px;}
.ns-float-stack{
  position:absolute;
  right:0;
  top:50%;
  transform:translateY(-50%);
  display:flex;
  flex-direction:column;
  gap:0.75rem;
  z-index:4;
}
.ns-float-card{
  width:116px;
  padding:0.62rem 0.68rem;
  border-radius:14px;
  background:rgba(8,20,38,0.85);
  backdrop-filter:blur(12px);
  -webkit-backdrop-filter:blur(12px);
  border:1px solid rgba(56,189,248,0.30);
  box-shadow:0 10px 28px rgba(0,0,0,0.52),0 0 18px rgba(34,211,238,0.14);
}
.ns-float-bars{
  display:flex;
  flex-direction:column;
  gap:4px;
  margin-top:6px;
}
.ns-float-bar{
  height:3px;
  border-radius:999px;
  background:linear-gradient(90deg,#22d3ee,#3b82f6);
  opacity:0.82;
}
/* Stat row: 3 equal-width, equal-height cards with aligned tops & bottoms */
.ns-stats-grid{
  display:grid;
  grid-template-columns:repeat(3,minmax(0,1fr));
  gap:1.35rem;
  align-items:stretch;
  margin-top:0.25rem;
}
.ns-stat-card{
  position:relative;
  display:flex;
  flex-direction:column;
  justify-content:space-between;
  height:100%;
  border-radius:16px;
  background:linear-gradient(160deg,rgba(12,24,38,0.86) 0%,rgba(6,15,29,0.95) 100%);
  border:1px solid rgba(34,211,238,0.20);
  box-shadow:0 14px 34px rgba(0,0,0,0.45),inset 0 1px 0 rgba(255,255,255,0.06);
  overflow:hidden;
  transition:transform 0.22s ease,border-color 0.22s ease,box-shadow 0.22s ease;
}
.ns-stat-card:hover{
  transform:translateY(-3px);
  border-color:rgba(34,211,238,0.48);
  box-shadow:0 18px 40px rgba(0,0,0,0.52),0 0 24px rgba(34,211,238,0.16);
}
.ns-stat-body{
  display:flex;
  align-items:center;
  gap:1.05rem;
  padding:1.35rem 1.45rem 0.65rem 1.45rem;
}
.ns-stat-badge{
  width:54px;
  height:54px;
  border-radius:50%;
  display:flex;
  align-items:center;
  justify-content:center;
  flex-shrink:0;
}
.ns-stat-badge.cyan{
  background:radial-gradient(circle,rgba(34,211,238,0.24) 0%,rgba(14,165,233,0.06) 72%);
  border:1px solid rgba(34,211,238,0.34);
  box-shadow:0 0 22px rgba(34,211,238,0.22);
  color:#22d3ee;
}
.ns-stat-badge.blue{
  background:radial-gradient(circle,rgba(59,130,246,0.26) 0%,rgba(37,99,235,0.06) 72%);
  border:1px solid rgba(96,165,250,0.34);
  box-shadow:0 0 22px rgba(59,130,246,0.22);
  color:#60a5fa;
}
.ns-stat-badge.teal{
  background:radial-gradient(circle,rgba(45,212,191,0.24) 0%,rgba(13,148,136,0.06) 72%);
  border:1px solid rgba(45,212,191,0.34);
  box-shadow:0 0 22px rgba(45,212,191,0.22);
  color:#2dd4bf;
}
.ns-stat-meta{
  display:flex;
  flex-direction:column;
  text-align:left;
  min-width:0;
}
.ns-stat-label{
  font-size:0.78rem;
  font-weight:600;
  letter-spacing:0.08em;
  text-transform:uppercase;
  color:#94a3b8;
  margin-bottom:0.2rem;
}
.ns-stat-val{
  font-family:'Space Grotesk','Inter',sans-serif;
  font-size:2.15rem;
  font-weight:700;
  line-height:1.1;
  color:#f8fafc;
}
.ns-stat-unit{
  color:#22d3ee;
  font-size:1.55rem;
  font-weight:700;
  margin-left:2px;
}
.ns-stat-wave{
  display:block;
  width:100%;
  height:44px;
  margin-top:auto;
}
/* High-contrast styling for EVERY native Streamlit widget (no white-on-white anywhere) */
[data-testid="stAlert"],
[data-testid="stAlertContainer"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div,
[data-testid="stAlertContainer"] p,
[data-testid="stAlertContainer"] span{
  color:#e8f2ff!important;
}
[data-testid="stExpander"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
  overflow:hidden!important;
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary{
  background:rgba(12,24,38,0.75)!important;
  color:#e8f2ff!important;
}
[data-testid="stExpander"] p,
[data-testid="stExpander"] span,
[data-testid="stExpander"] svg{
  color:#e8f2ff!important;
  fill:#e8f2ff!important;
}
[data-testid="stTabs"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  padding:0.75rem 1rem!important;
  color:#e8f2ff!important;
}
[data-testid="stTabs"] [role="tablist"]{
  background:transparent!important;
  border-bottom:1px solid rgba(34,211,238,0.16)!important;
}
[data-testid="stTabs"] [role="tab"]{
  color:#94a3b8!important;
  background:transparent!important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{
  color:#22d3ee!important;
}
[data-testid="stTabs"] [role="tabpanel"]{
  color:#e8f2ff!important;
}
[data-testid="stDataFrame"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  overflow:hidden!important;
  color:#e8f2ff!important;
}
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] div{
  color:#e8f2ff!important;
}
[data-testid="stFileUploaderDropzone"] button{
  background:rgba(34,211,238,0.16)!important;
  border:1px solid rgba(34,211,238,0.40)!important;
  color:#e8f2ff!important;
  border-radius:999px!important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInput"] [data-baseweb="base-input"],
[data-testid="stTextInput"] [data-baseweb="input"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
}
[data-testid="stSelectbox"] span,
[data-testid="stSelectbox"] div,
[data-testid="stSelectbox"] input,
[data-testid="stNumberInput"] input{
  color:#e8f2ff!important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"]{
  background:#0c1826!important;
  border:1px solid rgba(34,211,238,0.22)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
}
[role="option"]{
  background:transparent!important;
  color:#e8f2ff!important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"]{
  background:rgba(34,211,238,0.18)!important;
  color:#ffffff!important;
}
[data-testid="stCode"],
[data-testid="stCode"] pre,
[data-testid="stCodeBlock"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  color:#e8f2ff!important;
}
code{
  background:rgba(12,24,38,0.85)!important;
  color:#67e8f9!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:6px!important;
  padding:0.1rem 0.35rem!important;
}
[data-testid="stCode"] code{
  background:transparent!important;
  border:none!important;
  color:#e8f2ff!important;
  padding:0!important;
}
[data-testid="stCaptionContainer"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  padding:0.55rem 0.9rem!important;
  color:#e8f2ff!important;
}
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span{
  color:#cbd5e1!important;
  margin:0!important;
}
[data-testid="stMarkdownContainer"] table{
  width:100%!important;
  border-collapse:separate!important;
  border-spacing:0!important;
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  overflow:hidden!important;
  color:#e8f2ff!important;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stMarkdownContainer"] td{
  background:transparent!important;
  color:#e8f2ff!important;
  border-color:rgba(34,211,238,0.14)!important;
  padding:0.6rem 0.85rem!important;
}
[data-testid="stMarkdownContainer"] th{
  background:rgba(15,32,52,0.85)!important;
  font-weight:600!important;
}
[data-testid="stButtonGroup"] button{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.22)!important;
  color:#e8f2ff!important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"]{
  background:#22d3ee!important;
  border-color:#22d3ee!important;
  color:#05080f!important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p{
  color:#05080f!important;
}
.stButton>button{
  border-radius:999px!important;
  border:1px solid var(--neon-soft)!important;
  background:linear-gradient(135deg,rgba(34,211,238,0.18),rgba(56,189,248,0.08))!important;
  color:#e8f2ff!important;
  padding:0.55rem 1.4rem!important;
  transition:transform 0.22s ease,box-shadow 0.22s ease,border-color 0.22s ease!important;
}
.stButton>button:hover{
  transform:translateY(-2px);
  box-shadow:0 0 24px rgba(34,211,238,0.40);
  border-color:var(--cyan)!important;
}
.stButton>button[kind="primary"]{
  background:linear-gradient(90deg,#22d3ee 0%,#0ea5e9 50%,#2563eb 100%)!important;
  border-color:rgba(186,230,253,0.45)!important;
  color:#ffffff!important;
  font-weight:700!important;
}
[data-testid="stMetric"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  padding:1rem 1.2rem!important;
  backdrop-filter:blur(10px);
}
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] div{
  color:#e8f2ff!important;
}
[data-testid="stVerticalBlockBorderWrapper"]{
  background:rgba(12,24,38,0.75)!important;
  border:1px solid rgba(34,211,238,0.16)!important;
  border-radius:16px!important;
  backdrop-filter:blur(10px);
}
/* Responsive layout: wrap nav into 2 perfectly aligned rows of 3 only when 6 pills cannot fit */
@media (max-width:860px){
  .st-key-ns_nav_bar,
  .st-key-ns_nav_bar > div{
    grid-template-columns:repeat(3,minmax(0,1fr))!important;
  }
  .ns-hero-grid{grid-template-columns:1fr;gap:2rem;}
  .ns-hero-stage{padding:1.75rem 1.35rem 2.1rem 1.35rem;}
  .ns-hero-visual{padding:0.5rem 1.2rem;}
  .ns-stats-grid{grid-template-columns:1fr;}
  .ns-header-tagline,.ns-header-divider{display:none;}
}
[data-testid="stAppViewContainer"]::-webkit-scrollbar{width:9px}
[data-testid="stAppViewContainer"]::-webkit-scrollbar-thumb{
  background:rgba(34,211,238,0.30);border-radius:9px;
}
</style>"""


@st.cache_data(show_spinner=False)
def _load_image_data_uri(path_str: str, mtime_ns: int) -> Optional[str]:
    _ = mtime_ns
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    ext = path.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def get_hero_bg_data_uri() -> Optional[str]:
    """Return a data URI for dashboard/assets/hero_bg.jpg using a page-independent path."""
    if not HERO_BG_PATH.exists() or not HERO_BG_PATH.is_file():
        return None
    return _load_image_data_uri(str(HERO_BG_PATH), HERO_BG_PATH.stat().st_mtime_ns)


def inject_theme() -> None:
    """Inject the global dark theme stylesheet."""
    st.markdown(_CSS, unsafe_allow_html=True)
