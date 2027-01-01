// The stylesheet, injected once by ui.js: here what every screen shares and the menus, the HUD in hudStyles.js, the garage and
// the track selector in browseStyles.js. Everything is under .ag and sized in rem, the interface's own unit (index.html).
import { HUD_CSS } from './hudStyles.js';
import { BROWSE_CSS } from './browseStyles.js';

const UI_CSS = /* css */`
.ag,.ag *,.ag *::before,.ag *::after{box-sizing:border-box}
.ag{position:absolute;inset:0;overflow:hidden;pointer-events:none;user-select:none;-webkit-user-select:none;-webkit-tap-highlight-color:transparent;
  --n:7,10,18;--i:245,242,236;--green:#62e6a0;--purple:#c792ff;--amber:#ffc45c;--red:#ff5a52;--hair:rgba(var(--i),.16);
  font-size:1rem;line-height:1.3;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
:where(.ag) :is(b,i){font-weight:inherit;font-style:normal}
:where(.ag) :is(h1,h2,h3,p,dl,dd){margin:0}
:where(.ag) button{font:inherit;color:inherit;background:none;border:0;margin:0;padding:0;cursor:pointer;pointer-events:auto;outline:none;touch-action:manipulation}

/* ---- the voices: a caption over a figure, a page's heading, what is on show with the line over it, small print */
.ag-cap{font-size:.76rem;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:var(--ink-dim)}
.ag-mhead{flex:none;margin-bottom:.5em;font-size:2.5rem;font-style:italic;font-stretch:102%;font-weight:830;letter-spacing:-.03em;line-height:1;text-transform:uppercase}
.ag-kick{font-size:.87rem;font-weight:650;letter-spacing:.2em;text-transform:uppercase;color:var(--glow)}
.ag-name{font-size:min(3.4rem,10vw);font-style:italic;font-stretch:86%;font-weight:850;letter-spacing:-.03em;line-height:.98;text-transform:uppercase;text-wrap:balance}
.ag-note{font-size:1rem;color:var(--ink-dim)}
/* a caption and its figure (settings.js addStat) */
.ag-stat{display:flex;flex-direction:column;gap:.25em;min-width:0}
.ag-stat b{font-size:1.5rem;font-stretch:80%;font-weight:700;line-height:1;white-space:nowrap}
.ag-stat b.me{color:var(--glow-hot)}
.ag-stat b.best{color:var(--purple)}
.ag-stat b.worn{color:var(--amber)}
.ag-stat small{margin-left:.3em;font-size:.55em;font-weight:600;letter-spacing:.1em;color:var(--ink-dim)}
/* a key cap, or a gamepad's button */
.ag kbd{display:inline-flex;align-items:center;justify-content:center;min-width:1.9em;height:1.85em;padding:0 .42em;margin-right:.28em;border:1px solid rgba(var(--i),.34);border-bottom-width:2px;border-radius:.34em;
  background:rgba(var(--i),.06);font:inherit;font-size:.88em;font-weight:600;font-stretch:88%;letter-spacing:0;color:var(--ink)}
.ag kbd.pad{border-radius:1em;border-color:rgba(159,216,255,.5);border-bottom-width:1px;color:var(--ice)}
/* a prompt holds both, the key first, and shows the one for the device in use */
.ag-help{display:flex;align-items:center;gap:1.75em;font-size:.87rem;font-weight:550}
.ag-help span{display:flex;align-items:center}
.ag-prompt kbd:is(:last-child,:has(+.pad)){margin-right:.6em}
.ag-prompt .pad,.ag[data-pad] .ag-prompt kbd:has(+.pad){display:none}
.ag[data-pad] .ag-prompt kbd+.pad{display:inline-flex}
/* the last banner's text, for screen readers only */
.ag-live{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}

/* ---- screens and backdrops: one margin for all of them (--edge at the sides, --v above and below, or the phone's own) */
.ag-sec,.ag-over{position:absolute;inset:0;--edge:5vw;--v:5.6vh;
  --pl:max(16px,var(--edge),env(safe-area-inset-left,0px));--pr:max(16px,var(--edge),env(safe-area-inset-right,0px));
  --pt:max(var(--v),env(safe-area-inset-top,0px));--pb:max(var(--v),env(safe-area-inset-bottom,0px))}
.ag-sec{padding:var(--pt) var(--pr) var(--pb) var(--pl);opacity:0;visibility:hidden;transition:opacity .35s ease,visibility 0s linear .35s}
.ag-sec.on{opacity:1;visibility:visible;transition:opacity .35s ease}
.ag-scrim{position:absolute;inset:0;opacity:0;transition:opacity .45s ease}
.ag:is([data-screen="boot"],[data-screen="error"]) .ag-scrim{opacity:1;background:var(--night)}
.ag[data-screen="film"]:not(:has(.ag-film.out)) .ag-scrim,.ag[data-screen="intro"]:not(:has(.ag-intro.bare)) .ag-scrim{opacity:1;transition:opacity .6s ease .2s;background:linear-gradient(0deg,rgba(var(--n),.92),rgba(var(--n),.55) 34%,transparent 64%)}
.ag[data-screen="pause"] .ag-scrim{opacity:1;background:rgba(var(--n),.72);backdrop-filter:blur(8px) saturate(.8)}
.ag[data-screen="results"] .ag-scrim{opacity:1;background:rgba(var(--n),.84);backdrop-filter:blur(8px) saturate(.8)}
/* black over the picture while a race is set up behind it, or the title */
.ag-cover{position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .55s ease}
.ag-cover[data-kind]{opacity:1;transition:opacity .1s ease-out}

/* ---- the frame of the title, the pause, loading and an error: the mark above, the page, the prompts below. A menu's
   heading stands at one height whichever page is open. */
:is(.ag-title,.ag-boot,.ag-error,.ag-pause).ag-sec{display:grid;grid-template-rows:1.76rem minmax(0,1fr) auto;--menu:41.5rem;grid-template-columns:minmax(0,1fr);overflow:hidden;isolation:isolate}
.ap-content{grid-row:2;display:flex;flex-direction:column;gap:1.15rem;min-height:0;width:min(100%,var(--menu));padding:2.2rem 0 1rem}
.ap-content:has([data-page="main"]){justify-content:center;gap:1.4rem;padding:0}
/* Keep the shaded area with the text, including as the title fades over the departing car. */
.ag-title{--end:calc(var(--pl) + var(--menu));--u:min(1rem,1.33vw);background:
  linear-gradient(101deg,rgba(var(--n),.91),rgba(var(--n),.82) calc(var(--pl) + 31 * var(--u)),rgba(var(--n),.7) calc(var(--pl) + 42 * var(--u)),rgba(var(--n),.14) calc(var(--pl) + 61 * var(--u)),transparent calc(var(--pl) + 74 * var(--u))),
  linear-gradient(0deg,rgba(var(--n),.9),rgba(var(--n),.64) calc(var(--pb) + 5rem),transparent calc(var(--pb) + 14rem),transparent 84%,rgba(var(--n),.76))}
.ag-title::before{content:"";position:absolute;inset:0;z-index:-1;opacity:0;transition:opacity .2s ease;background:linear-gradient(101deg,rgba(var(--n),.76) var(--end),transparent calc(var(--end) + 22rem))}
.ag-title:not(:has([data-page="main"]))::before{opacity:1}
.ag-title:has([data-page="main"]) .ap-back,.ag-title:not(:has(.step)) .ap-adjust{display:none}
.ap-course{position:absolute;right:var(--pr);bottom:var(--pb);display:flex;align-items:center;gap:1.3rem;text-align:right;text-shadow:0 1px 6px #000}
.ap-course b{display:block;margin-bottom:.25em;font-size:1.55rem;font-stretch:105%;font-style:italic;font-weight:760;letter-spacing:-.02em}
.ap-course span{display:block;font-size:.87rem;font-weight:510;letter-spacing:.04em;line-height:1.52;white-space:pre}
/* a circuit's plan (front.js courseSvg) */
.ap-plan{width:7rem;height:6rem}
:is(.ap-plan,.br-mark) svg{display:block;width:100%;height:100%;overflow:visible}
.ap-plan svg{filter:drop-shadow(0 2px 6px #0006)}
.ap-outline{stroke:currentColor;stroke-width:14}
.ap-start{fill:var(--glow);stroke:var(--night);stroke-width:6}
.ap-split{fill:#fff;stroke:var(--night);stroke-width:2}
.ap-trace{stroke:var(--glow);stroke-width:20;stroke-linecap:round;stroke-dasharray:1;stroke-dashoffset:calc(1 - var(--loaded,0));transition:stroke-dashoffset .3s ease-out}

/* ---- menus */
.ag-menu{display:flex;flex-direction:column;min-height:0;padding-right:2px;overflow:hidden auto;overscroll-behavior:contain;touch-action:pan-y;pointer-events:auto;scrollbar-width:thin;scrollbar-color:rgba(var(--i),.4) transparent}
.ag-row{position:relative;flex:none;display:flex;align-items:center;justify-content:space-between;gap:.68em;min-height:3.1rem;padding:0 .85em;border-bottom:1px solid var(--hair);
  font-size:1.19rem;font-weight:550;cursor:pointer;outline:none;transition:background-color .12s,color .12s}
.ag-row.primary{font-size:1.35rem;font-style:italic;font-stretch:108%;font-weight:810;letter-spacing:.03em;text-transform:uppercase;color:var(--glow)}
.ag-row.back{color:var(--ink-dim);border:none}
.ag-row.focus{background:var(--glow);color:var(--night);border-color:transparent}
.ag-row.disabled{opacity:.42}
.ag-row .lab{min-width:0;overflow:hidden;text-overflow:ellipsis;overflow-wrap:anywhere}
.ag-row.sub .lab{display:flex;flex:1;align-items:baseline;justify-content:space-between;gap:1em;padding:.5em 0}
.ag-row .go{font-size:1.45em;line-height:1;transition:transform .14s ease-out}
.ag-row.primary .go{font-size:1.15em}
.ag-row.focus .go{transform:translateX(.25em)}
.ag-row :is(.sum,.ro){font-size:.9em;font-weight:470;color:var(--ink-dim)}
.ag-row.focus :is(.sum,.ro){color:inherit}
.ag-row .sum{overflow:hidden;text-overflow:ellipsis}
.ag-row .val{display:flex;align-items:center;min-width:0;font-weight:620;white-space:nowrap}
.ag-row .step{display:flex;align-items:center;justify-content:space-between;min-width:13.4rem}
.ag-row .step b{flex:1;min-width:4.6rem;text-align:center}
.ag-row .arr{padding:.46em .58em;font-size:1.23em;line-height:1;opacity:.8}
.ag-row .arr.off{opacity:.27}
.ag-row .sl{width:5rem;height:3px;margin-right:.7rem;background:rgba(127,127,127,.35)}
.ag-row .sl i{display:block;height:100%;background:currentColor;transform-origin:left center}
/* what goes with the rows: a line of text, a table, the credits, the controls (career.js, lobby.js, menu.js) */
.ag-card{flex:none;padding:.3rem 1rem .7rem;font-size:1rem;line-height:1.4;color:var(--ink-dim)}
.ag-row+.ag-card{margin-top:.6rem}
.ag-card p{margin-bottom:.5rem}
.ag-card :is(b,strong){font-weight:650;color:var(--ink)}
.ag-card h3{margin:1.1rem 0 .3rem;font-size:.8rem;font-weight:650;letter-spacing:.14em;text-transform:uppercase;color:var(--glow-hot)}
.ag-card h3:first-child{margin-top:.2rem}
.ag-card a{color:inherit;text-underline-offset:.22em}
.ag-card a:is(:focus-visible,:hover){color:var(--glow-hot)}
.ag-card.text{user-select:text;-webkit-user-select:text;overflow-wrap:anywhere}
.ag-card .tb{display:grid;grid-template-columns:1.6em minmax(0,1fr) auto;column-gap:.7em;padding:.36em 0;border-top:1px solid var(--hair);font-stretch:90%}
.ag-card .tb+p{margin:-.1em 0 .7em 2.3em}
.ag-card .tb span{color:var(--ink)}
.ag-card .tb span:first-child{text-align:right;font-weight:700;color:var(--ink-dim)}
.ag-card .tb span:nth-child(2){overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ag-card .tb span:nth-child(3){font-weight:600}
.ag-card .tb.me span{color:var(--glow-hot)}
.ag-card .bar{height:3px;margin-bottom:1rem;background:var(--hair)}
.ag-card .bar i{display:block;height:100%;background:var(--glow)}
.ag-card .gr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem .8rem}
.ag-card .credit-model{display:grid;gap:.15em;margin-bottom:.8em}
.ag-card .credit-model>:first-child{justify-self:start;font-weight:650;color:var(--ink)}
.ag-card .pl{display:flex;align-items:baseline;justify-content:space-between;gap:1em;padding:.3em 0;border-top:1px solid var(--hair);color:var(--ink)}
.ag-card .pl.me{color:var(--glow-hot)}
.ag-card .ok{color:var(--ink)}
.ag-card .ok::before{content:"";display:inline-block;width:.55em;height:.55em;margin-right:.5em;border-radius:50%;background:var(--green)}
.ag-card ol{margin:0 0 .6rem;padding-left:1.3em}
.ag-card li{margin-bottom:.35em}
.ag-card code{display:block;margin:.4em 0 .2em;padding:.55em .7em;border:1px solid var(--hair);border-radius:3px;background:rgba(var(--n),.6);font:11px/1.45 ui-monospace,Consolas,monospace;color:var(--ink);word-break:break-all;user-select:all;-webkit-user-select:all}
.ag-field{cursor:text}
.ag-field input{flex:1;min-width:0;max-width:14rem;padding:.35em .5em;border:1px solid var(--hair);border-radius:3px;background:rgba(var(--n),.5);color:var(--ink);font:inherit;text-align:right}
.ag-field input:focus{outline:none;border-color:var(--glow)}
.ag-keys{display:grid;grid-template-columns:auto auto auto;justify-content:space-between;align-items:center;gap:.3rem 1.1rem}
.ag-card.ag-keys h3{margin:0}
.ag-keys .or{margin-right:.3em;opacity:.6}
/* the descriptions of a page's rows share one cell, as tall as the tallest: moving along the rows moves nothing else */
.ag-hint{flex:none;display:grid;min-height:2.64em;line-height:1.32;overflow-wrap:anywhere;text-shadow:0 1px 5px #03070e}
.ag-hint>span{grid-area:1/1}
.ag-hint>span:not(.current){visibility:hidden}

/* The title's first page: the ways to race are type on the picture, what else there is stands in one line of a smaller scale */
.ag-menu[data-page="main"]{display:grid;grid-template-columns:repeat(3,max-content) minmax(0,1fr);grid-auto-rows:max-content;align-content:start;column-gap:min(2.6rem,2.5vw);padding:0}
[data-page="main"] .ag-row{min-height:0;width:max-content;padding:0;border:none;background:none;text-shadow:0 2px 12px rgba(1,6,14,.44)}
[data-page="main"] .ag-row.focus{color:var(--glow)}
[data-page="main"] .ag-row :is(.sum,.go){display:none}
[data-page="main"] .ag-row:not(.quick){grid-column:1/-1;padding-right:1em;font-size:min(3.75rem,10.4vw);font-stretch:91%;font-weight:820;line-height:1.19;letter-spacing:-.035em;font-style:italic;text-transform:uppercase}
[data-page="main"] .ag-row:not(.quick) .lab{padding:.025em .16em .025em 0}
[data-page="main"] .ag-row:not(.quick)::after{content:"";position:absolute;top:20%;bottom:20%;right:.18em;width:.54em;transform:skewX(-23deg);
  background:linear-gradient(90deg,currentColor 0 37%,transparent 37% 56%,currentColor 56%);opacity:0;transition:opacity .12s}
[data-page="main"] .ag-row.focus::after{opacity:1}
[data-page="main"] .ag-row.quick{margin-top:2rem;gap:.54em;min-height:2.8rem;font-size:min(1.36rem,max(12px,1.9vw));font-weight:620}
[data-page="main"] .quick .lab{padding:0}
[data-page="main"] .quick.focus .lab{color:var(--glow-hot);text-decoration:underline;text-underline-offset:.3em;text-decoration-thickness:.1em}
[data-page="main"] .quick svg{width:1.18em;fill:none;stroke:currentColor;stroke-width:1.72;stroke-linejoin:round;stroke-linecap:round}

/* ---- loading, and an error: the dusk over the Alps (front.js drawAlps). The course's trace and the rule below show one progress. */
.ag-boot,.ag-boot.on{transition:none}
.bt-sky{position:absolute;inset:0;z-index:-1;background:
  radial-gradient(ellipse 48% 32% at 58% 57%,#ffe9b6 0%,#fa8555 14%,#b14847 32%,transparent 80%),
  linear-gradient(#090e1a,#1d2d46 24%,#825067 52%,#0c1220 75%)}
.bt-sky::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,rgba(var(--n),.66),transparent 53%),linear-gradient(0deg,rgba(var(--n),1),transparent 45%)}
.bt-sky canvas{position:absolute;inset:0;width:100%;height:100%}
.bt-course{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:5vw;align-items:center;min-height:0}
.bt-copy{display:flex;flex-direction:column;min-width:0;gap:1.2rem}
.bt-copy .ag-name{font-size:min(5.2rem,10.4vw)}
.bt-copy p:not(.ag-kick){max-width:36rem;font-size:1.19rem;line-height:1.5;color:var(--ink-dim);pointer-events:auto;user-select:text;-webkit-user-select:text;white-space:pre-wrap}
.bt-stats{min-height:1.3em;font-weight:610;letter-spacing:.06em}
.bt-course .ap-plan{width:auto;height:min(51vh,38vw)}
.bt-course .ap-outline{stroke-width:5;opacity:.7}
.bt-course .ap-trace{stroke-width:7}
.bt-course .ap-start{stroke:var(--ink);stroke-width:3}
.bt-row{display:flex;justify-content:space-between;align-items:baseline;gap:.5em;letter-spacing:.04em}
.bt-row b{font-weight:720;font-size:1.45em;font-style:italic;letter-spacing:0}
.bt-bar{height:max(3px,.2rem);margin-top:1rem;background:var(--hair)}
.bt-bar i{display:block;height:100%;background:var(--glow);transform-origin:left center;transform:scaleX(0);transition:transform .28s ease-out}

/* ---- the car on its way out of the garage: a widescreen frame, the race's card, and the loading at its foot, inside the bar
   (--foot: the strip under the card, the black bar where there is one) */
.ag-film{--bar:clamp(0px,calc((100vh - 100vw/2.39)/2),11vh);--foot:max(var(--bar),calc(var(--pb) + 3.4rem));pointer-events:auto;cursor:pointer}
.ag-film.on{transition:opacity .35s ease .25s}
.ag-film::before,.ag-film::after{content:"";position:absolute;left:0;right:0;height:var(--bar);background:#000;transition:transform .5s ease-in-out}
.ag-film::before{top:0;transform:translateY(-101%)}
.ag-film::after{bottom:0;transform:translateY(101%)}
.ag-film.on:not(.out):is(.ag-film)::before,.ag-film.on:not(.out)::after{transform:none}
.ag-film.out::before,.ag-film.out::after{transition-duration:.28s}
.ag-film .in-card{z-index:1;bottom:calc(var(--foot) + 1.1rem);transition:opacity .2s ease}
.ag-film.out .in-card{opacity:0}
/* (what is being loaded, and in its place the way to skip once it is) */
.fm-foot{position:absolute;left:0;top:calc(100% + 1.1rem);height:var(--foot);display:grid;align-items:center}
.fm-foot>*{grid-area:1/1;justify-self:start}
.fm-load{display:flex;align-items:center;gap:1rem;font-size:.87rem;color:var(--ink-dim);transition:opacity .3s ease}
.fm-load.done{opacity:0}
.fm-load .ap-plan{width:3.4rem;height:3.4rem}
.fm-load .ap-outline{stroke-width:16;opacity:.75}
.fm-load .ap-split{display:none}
.ag-skip{display:inline-flex;align-items:center;padding:.5em 0;pointer-events:auto;cursor:pointer}
@media (pointer:coarse){.ag-prompt.ag-skip kbd{display:none}}

/* ---- the card before the race */
/* (its words wait until the light the race opens in has fallen) */
.ag-intro.on{transition:opacity .5s ease .4s}
.ag-intro.bare>*{display:none}
.in-card{position:absolute;left:var(--pl);bottom:var(--pb);width:min(calc(100% - var(--pl) - var(--pr)),42rem);display:flex;flex-direction:column;align-items:flex-start;gap:1rem;text-shadow:0 1px 3px rgba(0,0,0,.55)}
.in-facts{align-self:stretch;display:flex;flex-wrap:wrap;gap:.9rem 2.6rem;padding:1.1rem 0;border-block:1px solid var(--hair)}
.in-cond{display:flex;align-items:center;gap:1rem}
.ag-dial{flex:none;width:3.4rem;height:1.7rem;overflow:visible}
.ag-dial .arc{fill:none;stroke:rgba(var(--i),.4);stroke-width:1;stroke-dasharray:2 3;vector-effect:non-scaling-stroke}
.ag-dial .hz{stroke:var(--glow);stroke-width:1;vector-effect:non-scaling-stroke}
.in-map{position:absolute;right:var(--pr);bottom:var(--pb);height:26rem;display:none}
.in-map svg{display:block;height:100%;max-width:44vw}
.in-map .ap-outline{stroke-width:7}
.in-map text{font-size:20px;font-weight:600;font-stretch:78%;letter-spacing:.06em;text-anchor:middle;text-transform:uppercase;fill:var(--ink);paint-order:stroke;stroke:rgba(var(--n),.7);stroke-width:5px}
@media (min-width:1100px) and (min-height:640px){.in-map{display:block}}

/* ---- results */
.rs-wrap{height:100%;display:grid;grid-template-columns:minmax(0,21rem) minmax(0,1fr);gap:4.5rem;align-items:center}
.rs-side{display:flex;flex-direction:column;gap:1.1rem;min-height:0;max-height:100%}
.rs-place{display:flex;align-items:baseline;font-stretch:78%;font-weight:800;line-height:.82}
.rs-place .p{font-size:3rem;font-weight:600;color:var(--ink-dim)}
.rs-place .n{font-size:8.4rem;color:var(--glow-hot)}
.rs-place .of{margin-left:.5em;font-size:1.5rem;font-weight:500;color:var(--ink-dim)}
.rs-side .ag-mhead{margin:1.3rem 0 0}
.rs-stats{display:grid;grid-template-columns:1fr 1fr;gap:1rem 1.4rem;padding:1.1rem 0;border-block:1px solid var(--hair)}
.rs-table{align-self:stretch;min-height:0;display:flex;flex-direction:column;justify-content:center;pointer-events:auto}
.rs-scroll{min-height:0;overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-color:rgba(var(--i),.25) transparent}
.rs-row{display:grid;grid-template-columns:2em 2.2em .3em 3em minmax(0,1.2fr) minmax(0,1fr) 5.4em 6em;align-items:center;column-gap:.7em;min-height:1.95rem;padding:0 .7em;
  border-bottom:1px solid rgba(var(--i),.08);font-size:1rem;font-stretch:88%;font-weight:500}
.rs-row.hd>*{font-size:.72rem}      /* (not the row's: its columns are in em) */
.rs-row.hd{border-bottom-color:var(--glow);font-stretch:100%;font-weight:600;letter-spacing:.14em;text-transform:uppercase;color:var(--ink-dim)}
.rs-row .pl{text-align:right;font-weight:700}
.rs-row .mv{font-stretch:80%;font-weight:700}
.rs-row .mv:is(.up,.dn)::before{content:"▲";margin-right:.25em;font-size:.7em}
.rs-row .mv.dn::before{content:"▼"}
.rs-row .up{color:var(--green)}
.rs-row .dn{color:#ff8a84}
.rs-row .cd{font-weight:700;letter-spacing:.07em}
.rs-row :is(.nm,.tm){overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rs-row :is(.bl,.tt){text-align:right;font-stretch:80%;font-weight:600}
.rs-row :is(.tm,.bl){color:var(--ink-dim)}
.rs-row .bl.best{color:var(--purple)}
.rs-row.me{background:linear-gradient(90deg,rgba(255,134,85,.3),rgba(255,134,85,.08));box-shadow:inset 2px 0 0 var(--glow)}
.rs-row.me :is(.cd,.nm){color:var(--glow-hot)}
.rs-row.prov :is(.pl,.tt){color:var(--ink-dim)}

/* ---- upright and narrow screens: the picture above, the page at its foot */
@media (max-width:960px),(max-aspect-ratio:3/2){.ag-title:not(:has([data-page="main"])) .ap-course{display:none}}
@media (max-aspect-ratio:6/5){
  .ag-title{--v:4.6vh;background:linear-gradient(rgba(var(--n),.85),rgba(var(--n),.67) calc(var(--pt) + 2rem),transparent 29%)}
  .ag-title::before{background:rgba(var(--n),.75)}
  .ap-content{padding-top:2rem}
  .ap-content:has([data-page="main"]){align-self:end;max-height:100%;width:100%;position:relative;padding-bottom:3vh}
  .ap-content:has([data-page="main"])::before{content:"";position:absolute;inset:-19vh calc(-1 * var(--pr)) -9rem calc(-1 * var(--pl));z-index:-1;
    background:linear-gradient(transparent,rgba(var(--n),.74) 19vh,rgba(var(--n),.94))}
  .ag-title:has([data-page="main"]){grid-template-rows:1.76rem minmax(0,1fr) 5.6rem}
  [data-page="main"] .ag-row:not(.quick){font-size:min(3.75rem,10.4vw,5.35vh)}
  .ap-course{right:auto;left:var(--pl);flex-direction:row-reverse;text-align:left}
  .ag-title:has([data-page="main"]) .ag-help{display:none}
}
@media (max-aspect-ratio:6/5),(max-width:760px){
  .bt-course{grid-template-columns:1fr;align-content:center;gap:5vh}
  .bt-course .ap-plan{height:min(51vw,31vh)}
  .rs-wrap{grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr);gap:1.4rem}
  .rs-table{justify-content:flex-start}
  .rs-top{display:flex;align-items:flex-end;justify-content:space-between;gap:1em}
  .rs-place .n{font-size:5.4rem}
  .rs-place .p{font-size:2.2rem}
  .rs-side .ag-mhead{margin:0;text-align:right}
  .rs-stats{grid-template-columns:repeat(auto-fit,minmax(7.4rem,1fr))}
  .rs-row{grid-template-columns:1.7em .3em 2.8em minmax(0,1fr) 5.2em;padding:0 .4em}
  .rs-row :is(.mv,.tm,.bl){display:none}
  .rs-side .ag-menu{flex-flow:row wrap;gap:.8rem}
  .rs-side .ag-row{flex:1 0 auto}
}
@media (max-width:480px){
  .ag-row{padding:0 .44em;gap:.3em}
  .ag-row .step{min-width:9.4rem}
  .ag-row .val{font-stretch:84%}
  .ag-row.sub .lab{flex-direction:column;gap:.1em}
  .ag-row.sub .sum:empty{display:none}
  .ag-row .ro{white-space:normal;text-align:right}
  .ag-row .sl{display:none}
  .ag-menu[data-page="main"]{column-gap:3.2vw}
  [data-page="main"] .ag-row.quick{font-size:min(1.2rem,3.4vw);gap:.34em}
  .ag-help span:first-child{display:none}
}
@media (max-height:530px) and (min-aspect-ratio:6/5){
  .ap-content{padding:1rem 0 0;gap:.5rem}
  .ag-title .ap-content:has([data-page="main"]){gap:.5rem}
  [data-page="main"] .ag-row:not(.quick){font-size:min(2.7rem,8vh)}
  [data-page="main"] .ag-row.quick{margin-top:.6rem}
  .ag-pause .ag-hint{display:none}
}
@media (max-width:580px) and (min-aspect-ratio:6/5){.ag-title .ap-course{display:none}}
@media (max-height:320px) and (min-aspect-ratio:6/5){.ag-title .ap-course,.ag-title .ag-hint{display:none}}
@media (pointer:coarse){.ag-help{display:none}}

${HUD_CSS}
${BROWSE_CSS}
@media (prefers-reduced-motion:reduce){
  .ag *,.ag *::before,.ag *::after{animation:none!important;transition:none!important}
}
`;

export { UI_CSS };
