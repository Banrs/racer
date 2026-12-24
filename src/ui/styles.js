// Alpenglow UI stylesheet (injected once by ui.js). Everything is scoped under .ag and sized from --u,
// a fluid unit derived from the viewport, so one layout serves phones through 4K. --ub is the base unit (menus,
// touch pads); the HUD runs on a larger --u of its own where the screen has room for it (see .ag-hud).
import { FRONT_CSS } from './frontStyles.js';
import { BROWSE_CSS } from './browseStyles.js';

// the timing tower's header where the tower itself is left out: on touch screens and in small windows
const COMPACT_HEADER = '--twg:0px;--head:calc(var(--u)*1.95);--ses:calc(var(--u)*.95);--dial:calc(var(--u)*1.9);--lap:calc(var(--u)*1.16);--clock:var(--fs-s);--gap:calc(var(--u)*.35);--edge:calc(var(--u)*.7)';

const UI_CSS = /* css */`
.ag,.ag *,.ag *::before,.ag *::after{box-sizing:border-box}
.ag{position:absolute;inset:0;overflow:hidden;pointer-events:none;user-select:none;-webkit-user-select:none;-webkit-tap-highlight-color:transparent;
  --ub:clamp(10px,1.6vmin + 2px,30px);--u:var(--ub);
  --pl:max(16px,env(safe-area-inset-left,0px));--pr:max(16px,env(safe-area-inset-right,0px));
  --pt:max(16px,env(safe-area-inset-top,0px));--pb:max(16px,env(safe-area-inset-bottom,0px));
  --n:7,10,18;--green:#62e6a0;--purple:#c792ff;--amber:#ffc45c;--red:#ff5a52;--hair:rgba(243,239,232,.14);
  --fs-xs:max(9px,calc(var(--u)*.66));--fs-s:max(10px,calc(var(--u)*.8));--fs-m:max(12px,calc(var(--u)*.95));
  --accent:#ff8655;--paper:#f9f8f5;--sub:#c2c9d4;--note:clamp(13px,1.8vmin,27px);--key:clamp(11px,1.55vmin,23px);
  font-family:var(--font-text);font-size:var(--fs-m);line-height:1.25;color:var(--ink);
  font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.ag [hidden]{display:none!important}
.ag b,.ag em,.ag i{font-weight:inherit;font-style:normal}
.ag-cap{font-size:var(--fs-xs);font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:var(--ink-dim)}
/* a key cap, or a gamepad's button */
.ag kbd{display:inline-flex;align-items:center;justify-content:center;min-width:1.9em;height:1.85em;padding:0 .42em;margin-right:.28em;border:1px solid rgba(243,239,232,.34);border-bottom-width:2px;border-radius:.34em;
  background:rgba(243,239,232,.06);font:inherit;font-size:.88em;font-weight:600;font-stretch:88%;letter-spacing:0;color:var(--ink)}
.ag kbd.pad{border-radius:1em;border-color:rgba(159,216,255,.5);border-bottom-width:1px;color:var(--ice)}
/* a prompt holds both, the key first, and shows the one for the device in use */
:is(.ap-help,.in-skip,.hud-reset) .pad,.ag[data-pad] kbd:not(.pad):has(+.pad){display:none}
.ag[data-pad] kbd+.pad{display:inline-flex}

/* the last banner's text, for screen readers only */
.ag-live{position:absolute;width:1px;height:1px;margin:0;overflow:hidden;clip-path:inset(50%)}

/* ---- screens and backdrops */
.ag-sec{position:absolute;inset:0;padding:var(--pt) var(--pr) var(--pb) var(--pl);opacity:0;visibility:hidden;transition:opacity .35s ease,visibility 0s linear .35s}
.ag-sec.on{opacity:1;visibility:visible;transition:opacity .35s ease}
.ag-scrim{position:absolute;inset:0;width:100%;height:100%;opacity:0;transition:opacity .45s ease}
.ag[data-screen="boot"] .ag-scrim,.ag[data-screen="error"] .ag-scrim{opacity:1;background:var(--night)}
.ag-cover{position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .9s ease}
.ag-cover[data-kind]{opacity:1;transition:opacity .26s ease-in}
.ag-film{pointer-events:auto;cursor:pointer}
@media (pointer:coarse){.in-skip kbd{display:none!important}}
.ag-film::before,.ag-film::after{content:"";position:absolute;left:0;right:0;height:max(0px,calc((100vh - 100vw/2.39)/2));max-height:11vh;background:#000}
.ag-film::before{top:0;transform:translateY(-101%)}.ag-film::after{bottom:0;transform:translateY(101%)}
.ag-film::before,.ag-film::after{transition:transform .5s ease-in-out}
.ag-film.on:not(.out)::before,.ag-film.on:not(.out)::after{transform:none}
.ag-film.out::before,.ag-film.out::after{transition-duration:.28s}
.ag-film .fm-foot{transition:opacity .2s ease}.ag-film.out .fm-foot{opacity:0}
/* (its words wait until the light the race opens in has fallen) */
.ag-intro.on{transition:opacity .5s ease .6s}
.fm-foot{position:absolute;z-index:1;left:var(--pl);right:var(--pr);bottom:var(--pb);display:flex;align-items:center;justify-content:flex-end;gap:1em;min-height:3em;text-shadow:0 1px 3px #000}
.fm-load{display:flex;align-items:center;gap:1em;margin-right:auto;font-size:var(--fs-s);transition:opacity .5s ease}
.fm-load.done{opacity:0}
.fm-load b{display:block;font-size:1.25em;font-weight:680;margin-bottom:.2em}
.fm-load span{color:var(--ink-dim)}
.fm-plan{width:clamp(48px,8vmin,120px);height:clamp(48px,8vmin,120px)!important}
.fm-plan .ap-outline{stroke-width:16!important}.fm-plan .bt-trace{stroke-width:20!important}.fm-plan .bt-split{display:none}
.ag[data-screen="intro"] .ag-scrim{opacity:1;transition:opacity .6s ease .6s;background:linear-gradient(0deg,rgba(var(--n),.9) 0%,rgba(var(--n),.5) 30%,rgba(var(--n),0) 58%)}
.ag[data-screen="pause"] .ag-scrim{opacity:1;background:rgba(var(--n),.7);-webkit-backdrop-filter:blur(8px) saturate(.8);backdrop-filter:blur(8px) saturate(.8)}
.ag[data-screen="results"] .ag-scrim{opacity:1;background:rgba(var(--n),.82);-webkit-backdrop-filter:blur(10px) saturate(.8);backdrop-filter:blur(10px) saturate(.8)}
/* ---- error */
.er-in{grid-row:3;max-width:calc(var(--u)*38);pointer-events:auto;user-select:text;-webkit-user-select:text}
.er-in h1{margin:0 0 calc(var(--u)*.6);font-size:max(18px,calc(var(--u)*1.5));font-stretch:110%;font-weight:700;letter-spacing:.03em;color:var(--amber)}
.er-in p{margin:0;color:var(--sub);line-height:1.55;font-size:max(13px,var(--u));white-space:pre-wrap}

/* ---- menus */
.ag-menu{display:flex;flex-direction:column;min-height:0;padding-right:2px;overflow:hidden auto;overscroll-behavior:contain;touch-action:pan-y;pointer-events:auto;scrollbar-width:thin;scrollbar-color:rgba(224,228,234,.47) transparent}
.ag-mhead{flex:none;margin:0 0 .5em;font-size:clamp(26px,4.5vmin,80px);font-style:italic;font-stretch:102%;font-weight:830;letter-spacing:-.03em;line-height:1;text-transform:uppercase;color:var(--paper)}
.ag-row{position:relative;flex:none;display:flex;align-items:center;justify-content:space-between;gap:.68em;min-height:clamp(41px,6.35vh,112px);padding:0 .85em;border-bottom:1px solid #edf3ff28;
  font-size:clamp(15px,2.12vmin,36px);font-weight:550;color:var(--paper);cursor:pointer;outline:none;transition:background-color .12s,color .12s}
.ag-row.primary{font-size:clamp(16px,2.42vmin,42px);font-style:italic;font-stretch:108%;font-weight:810;letter-spacing:.03em;text-transform:uppercase;color:var(--accent);border-color:var(--accent)}
.ag-row.back{color:var(--sub);border:none}
.ag-row.focus{background:var(--accent);color:#100e0d;border-color:transparent}
.ag-row .lab{min-width:0;overflow:hidden;text-overflow:ellipsis;overflow-wrap:anywhere}
.ag-row.sub .lab{display:flex;flex:1;align-items:baseline;justify-content:space-between;gap:1em;padding:.5em 0}
.ag-row .go{font-size:1.45em;line-height:1;transition:transform .14s ease-out}
.ag-row.primary .go{font-size:1.15em}
.ag-row.focus .go{transform:translateX(.25em)}
.ag-row .val{display:flex;align-items:center;gap:calc(var(--u)*.2);min-width:0;font-stretch:96%;font-weight:620;letter-spacing:.005em;white-space:nowrap}
.ag-row .val em{flex:1;min-width:calc(var(--u)*4.6);text-align:center}
.ag-row .step{display:flex;align-items:center;justify-content:space-between;min-width:clamp(175px,24vmin,390px)}
.ag-row .sum,.ag-row .val.ro{font-size:.9em;font-weight:470;letter-spacing:0;color:var(--sub)}
.ag-row .sum{overflow:hidden;text-overflow:ellipsis}
.ag-row.focus :is(.val.ro,.sum){color:inherit}
.ag-row .arr{padding:.46em .58em;font-size:1.23em;line-height:1;opacity:.8}
.ag-row .arr.off{opacity:.27}
.ag-row .arr:hover{background:#080f1b1c}
.ag-row .sl{position:relative;width:min(11vw,calc(var(--u)*5));height:3px;margin-right:calc(var(--u)*.7);background:var(--hair);overflow:hidden}
.ag-row .sl i{position:absolute;inset:0;background:var(--ink);transform-origin:left center}
.ag-row.focus .sl{background:#0003}
.ag-row.focus .sl i{background:currentColor}
:is(.ag-keys,.ag-card,.ag-model-credits,.ag-lobby){font-size:var(--note);line-height:1.4}
.ag-field{cursor:text}
.ag-field input{flex:1;min-width:0;max-width:calc(var(--u)*14);padding:.35em .5em;border:1px solid var(--hair);border-radius:3px;background:rgba(7,10,18,.5);color:var(--ink);font:inherit;text-align:right}
.ag-field input:focus{outline:none;border-color:var(--glow)}
.ag-lobby{flex:none;padding:0 calc(var(--u)*.9) calc(var(--u)*.6)}
.ag-lobby .st{margin:0 0 calc(var(--u)*.5);color:var(--ink-dim)}
.ag-lobby .pl{display:flex;justify-content:space-between;gap:1em;padding:.3em 0;border-bottom:1px solid var(--hair)}
.ag-lobby .pl.me{color:var(--glow-hot)}
.ag-lobby .st.ok{color:var(--ink)}
.ag-lobby .st.ok::before{content:"";display:inline-block;width:.55em;height:.55em;margin-right:.5em;border-radius:50%;background:#5fd38d;box-shadow:0 0 6px rgba(95,211,141,.7)}
.ag-lobby ol{margin:0 0 calc(var(--u)*.6);padding-left:1.3em;color:var(--ink-dim);line-height:1.45}
.ag-lobby ol li{margin-bottom:.35em}
.ag-lobby ol b{color:var(--ink);font-weight:600}
.ag-lobby .cmd{display:block;margin:.4em 0 .2em;padding:.55em .7em;border:1px solid var(--hair);border-radius:3px;background:rgba(7,10,18,.6);font:11px/1.45 ui-monospace,Consolas,monospace;color:var(--ink);word-break:break-all;user-select:all;pointer-events:auto}
/* a card of text, a table or a progress bar under a menu's rows (ui/career.js) */
.ag-card{flex:none;padding:calc(var(--u)*.3) calc(var(--u)*.9) calc(var(--u)*.7);color:var(--ink-dim)}
.ag-card p{margin:0 0 calc(var(--u)*.5)}
.ag-card b{color:var(--ink);font-weight:650}
.ag-card h3{margin:calc(var(--u)*.7) 0 calc(var(--u)*.2);font-size:var(--fs-xs);font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:var(--glow-hot)}
.ag-card .tb{display:grid;grid-template-columns:1.6em minmax(0,1fr) auto;column-gap:.7em;padding:.28em 0;border-bottom:1px solid var(--hair);font-stretch:88%}
.ag-card .tb span:first-child{text-align:right;font-weight:700}
.ag-card .tb span:nth-child(2){overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.ag-card .tb span:last-child{font-weight:600}
.ag-card .tb.me{color:var(--glow-hot)}
.ag-card .tb.dim{opacity:.6}
.ag-card .bar{height:3px;margin:0 0 calc(var(--u)*.7);background:var(--hair);overflow:hidden}
.ag-card .bar i{display:block;height:100%;background:var(--glow-hot)}
.ag-card .gr{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:calc(var(--u)*.6) calc(var(--u)*.8)}
.ag-card .gr div{display:flex;flex-direction:column;gap:.2em;min-width:0}
.ag-card .gr b{font-size:calc(var(--u)*1.15);font-stretch:80%;font-weight:700;line-height:1;white-space:nowrap}
.hud-net{position:absolute;right:16px;top:50%;margin:0;padding:.6em .8em;border-radius:4px;background:rgba(7,10,18,.72);font:11px/1.5 ui-monospace,Consolas,monospace;color:var(--ink);pointer-events:auto;cursor:copy}
.ag-hint{flex:none;display:grid;grid-template-columns:minmax(0,1fr);align-items:start;margin:0;min-height:2.64em;font-size:var(--note);font-weight:460;letter-spacing:.012em;line-height:1.32;overflow-wrap:anywhere;color:var(--sub);text-shadow:0 1px 5px #03070e}
.ag-hint>span{grid-area:1/1}
.ag-hint>span:not(.current){visibility:hidden}
.ag-model-credits{flex:none;display:grid;gap:.8em;padding:.7em 1em 1em;user-select:text;-webkit-user-select:text;overflow-wrap:anywhere}
.ag-model-credits h3{margin:.75em 0 0;color:var(--glow-hot);font-size:.87em}
.ag-model-credits a:is(:focus-visible,:hover){color:var(--glow-hot)}
.credit-model{display:grid;gap:.15em}
.credit-model a{color:inherit;text-underline-offset:.22em}
.credit-model>a{justify-self:start;font-weight:650}
.credit-model span{font-size:.95em;opacity:.9;color:var(--sub)}
.ag-menu:has(.ag-model-credits,.ag-keys) .ag-row.back{margin-bottom:.4em}

/* controls legend: actions down the side, keyboard and gamepad as key caps */
.ag-keys{display:grid;grid-template-columns:auto auto auto;justify-content:space-between;align-items:center;gap:calc(var(--u)*.4) calc(var(--u)*1.1);padding:calc(var(--u)*.6) calc(var(--u)*.9) calc(var(--u)*1);cursor:default}
.ag-keys .h{font-size:var(--fs-xs);font-weight:700;letter-spacing:.2em;text-transform:uppercase;color:var(--glow-hot);padding-bottom:calc(var(--u)*.25)}
.ag-keys .a{color:rgba(243,239,232,.8);letter-spacing:.05em}
.ag-keys .or{margin-right:.3em;color:var(--ink-dim);opacity:.6}

/* ---- pre-race intro */
.in-card{position:absolute;left:var(--pl);bottom:calc(var(--pb) + var(--u)*1.2);width:min(calc(100% - var(--pl) - var(--pr)),calc(var(--u)*40));text-shadow:0 1px 3px rgba(0,0,0,.55)}
.in-kick{color:var(--glow-hot);letter-spacing:.3em}
.in-card h1{margin:calc(var(--u)*.5) 0 calc(var(--u)*1.1);font-family:var(--font-display);font-stretch:112%;font-weight:750;font-size:calc(var(--u)*2.5);line-height:1.04;letter-spacing:.03em;text-wrap:balance}
.in-facts{display:flex;flex-wrap:wrap;gap:calc(var(--u)*.9) calc(var(--u)*2.4);padding:calc(var(--u)*.9) 0;border-block:1px solid var(--hair)}
.in-facts div{display:flex;flex-direction:column;gap:.2em}
.in-facts b{font-size:calc(var(--u)*1.55);font-stretch:80%;font-weight:700;line-height:1}
.in-facts b.me{color:var(--glow-hot)}
.in-cond{margin-top:calc(var(--u)*.9);display:flex;align-items:center;gap:calc(var(--u)*.7);font-size:var(--fs-s);letter-spacing:.14em;text-transform:uppercase;color:var(--ink)}
.in-cond svg{width:calc(var(--u)*3.4);height:calc(var(--u)*1.7);overflow:visible;flex:none}
.in-skip{margin-top:calc(var(--u)*1.2);pointer-events:auto;cursor:pointer;display:inline-flex;align-items:center;padding:.5em 0}
:is(.in-skip,.hud-reset) kbd{margin-right:.5em}
.in-map{position:absolute;right:var(--pr);bottom:calc(var(--pb) + var(--u)*1.2);width:calc(var(--u)*36);display:none}
.in-map svg{display:block;width:100%;height:auto;overflow:visible}
.in-map text{font-size:9px;font-weight:600;font-stretch:78%;letter-spacing:.09em;fill:rgba(243,239,232,.82);text-transform:uppercase;paint-order:stroke;stroke:rgba(7,10,18,.7);stroke-width:2.4px}
@media (min-width:1100px) and (min-height:640px){.in-map{display:block}}

/* ---- HUD */
/* One material and one rhythm for every panel: dark night glass (--pan, with a lighter second tone --pan2), strips
   of one height (--row), one small corner radius (--rad), hairline separators (--line), coral as the only accent.
   The HUD is a fifth larger than the menus so it reads at a glance at speed (small screens keep the base unit).
   Layout, as racing games have settled on: the timing tower against the left edge under its session header, the
   lap timing panel top right, the map bottom left, telemetry bottom right, the drive cluster bottom centre under
   the car. The top centre stays clear for the road (banners appear there). The three tables (tower, timing,
   telemetry) are panels; the two instruments (map, drive cluster) carry no panel and float on a soft scrim, so
   they blend into the scene. */
.ag-hud{--u:calc(var(--ub)*1.2);--fs-xs:max(9px,calc(var(--u)*.66));--fs-s:max(10px,calc(var(--u)*.8));--fs-m:max(12px,calc(var(--u)*.95));font-size:var(--fs-m);
  --pan:rgba(var(--n),.76);--pan2:rgba(var(--n),.54);--line:rgba(243,239,232,.09);--rad:calc(var(--u)*.34);--row:calc(var(--u)*1.78);
  text-shadow:0 1px 2px rgba(0,0,0,.7)}
.ag-hud .ag-cap{color:rgba(243,239,232,.66)}
.hud-pos,.hud-time,.hud-map,.hud-car,.hud-drive{position:absolute;isolation:isolate}
.tw-row.me,.hud-sectors,.hy{text-shadow:none}

/* timing tower, top left: a tall session block (with the evening dial), then the lap strip (with the
   race clock), over the rows. A row is the position in its own cell, the team colour, the driver code, and
   the gap to the player in a lighter cell beside; the player's row is one solid bar that reaches past the rest. */
.hud-pos{left:var(--pl);top:var(--pt);--twn:calc(var(--u)*7.4);--twg:calc(var(--u)*4.3);
  --head:calc(var(--u)*2.8);--ses:calc(var(--u)*1.55);--dial:calc(var(--u)*2.7);--lap:calc(var(--u)*1.32);--clock:var(--fs-m);--gap:calc(var(--u)*.6);--edge:calc(var(--u)*.85)}
.tw-top{width:calc(var(--twn) + var(--twg));border-radius:var(--rad) var(--rad) 0 0;background:rgba(var(--n),.9);box-shadow:inset 0 2px 0 var(--glow);overflow:hidden}
.tw-band{display:flex;align-items:center;justify-content:space-between;gap:var(--gap);height:calc(var(--u)*1.95);padding:0 var(--edge) 0 calc(var(--u)*.75)}
.tw-band.tw-ses{height:var(--head);padding-top:2px}
.tw-band+.tw-band{background:rgba(243,239,232,.06);box-shadow:inset 0 1px 0 var(--line)}
.tw-band .ses{font-family:var(--font-display);font-size:var(--ses);font-stretch:96%;font-weight:800;letter-spacing:.14em;line-height:1;text-transform:uppercase}
.tw-band svg{width:var(--dial);height:calc(var(--dial)/2);overflow:visible;flex:none}
.ag svg .arc{fill:none;stroke:rgba(243,239,232,.4);stroke-width:1;stroke-dasharray:2 3;vector-effect:non-scaling-stroke}
.ag svg .hz{stroke:var(--glow);stroke-width:1;vector-effect:non-scaling-stroke}
.hud-lap{display:flex;align-items:baseline;gap:.4em;font-size:var(--lap);font-stretch:84%;font-weight:750;line-height:1;white-space:nowrap}
.hud-lap span:last-child{color:rgba(243,239,232,.6);font-weight:500;margin-left:-.25em}
.tw-band .rt{font-size:var(--clock);font-stretch:84%;font-weight:600;color:rgba(243,239,232,.78)}
.hud-gaps{display:none;width:var(--twn);padding:calc(var(--u)*.35) calc(var(--u)*.7) calc(var(--u)*.4) calc(var(--u)*.75);border-radius:0 0 var(--rad) var(--rad);background:var(--pan2);box-shadow:inset 0 1px 0 var(--line);
  font-size:var(--fs-s);font-stretch:84%;font-weight:600;line-height:1.5}
.hud-gaps i{display:inline-block;width:1.2em;font-size:.72em;color:var(--ink-dim)}
.hud-gaps div:first-child i{color:var(--ice)}
.hud-tower{width:calc(var(--twn) + var(--twg));border-radius:0 0 var(--rad) var(--rad);font-size:calc(var(--u)*.95)}
.tw-row{position:relative;display:grid;grid-template-columns:calc(var(--u)*1.85) calc(var(--u)*.95) 1fr var(--twg);align-items:center;height:var(--row);
  background:linear-gradient(90deg,var(--pan) 0,var(--pan) var(--twn),var(--pan2) var(--twn));box-shadow:inset 0 1px 0 var(--line);font-stretch:84%;font-weight:700;line-height:1}
.tw-row.none{visibility:hidden}
.tw-row:last-child{border-radius:0 0 var(--rad) var(--rad);overflow:hidden}
.tw-row .pl{position:relative;align-self:stretch;display:grid;place-items:center;background:rgba(243,239,232,.075);font-weight:650;color:rgba(243,239,232,.82);transition:background-color .2s ease,color .2s ease}
.tw-row .cb{justify-self:center;width:calc(var(--u)*.22);height:1.05em;border-radius:1em;background:var(--c,#8a8f9c)}
.tw-row .cd{letter-spacing:.06em}
.tw-row .gp{padding-right:calc(var(--u)*.65);text-align:right;font-size:.94em;font-stretch:82%;font-weight:500;color:rgba(243,239,232,.92)}
.tw-row .near{align-self:stretch;line-height:var(--row);background:var(--pan2);font-weight:750;color:var(--glow)}      /* (on its own dark: coral needs it over a cloud) */
.tw-row .pl::after{content:"";position:absolute;left:50%;top:50%;width:.86em;height:.72em;margin:-.36em 0 0 -.43em;opacity:0;background:#0b0d14;clip-path:polygon(50% 0,100% 100%,0 100%);transition:opacity .2s ease}
.tw-row.gain .pl{background:var(--green);color:transparent;text-shadow:none}
.tw-row.loss .pl{background:var(--red);color:transparent;text-shadow:none}
.tw-row:is(.gain,.loss) .pl::after{opacity:1}
.tw-row.loss .pl::after{clip-path:polygon(0 0,100% 0,50% 100%)}
.tw-row.sep{box-shadow:inset 0 1px 0 var(--line),inset 0 -2px 0 rgba(243,239,232,.3)}
.tw-row.me{z-index:1;width:calc(var(--twn) + var(--twg) + var(--u)*.6);border-radius:0 var(--rad) var(--rad) 0;overflow:hidden;background:linear-gradient(90deg,#ff8a5b,#ffa880);
  box-shadow:0 2px 10px rgba(0,0,0,.4);color:#0b0d14;font-weight:800}
.tw-row.me .pl{background:rgba(11,13,20,.16);color:#0b0d14}
.tw-row.me .cb{background:#0b0d14}
.tw-row.me:is(.gain,.loss) .pl{color:transparent;text-shadow:none}
.tw-row.me.gain .pl{background:var(--green)}
.tw-row.me.loss .pl{background:var(--red)}

/* lap timing, top right: the sector strip, then position in the field and the running lap, then the last
   and best laps and, as the card's last row, the delta to the best lap (tinted green ahead, amber behind). */
.hud-time{right:var(--pr);top:var(--pt);width:calc(var(--u)*10.8);display:flex;flex-direction:column;gap:calc(var(--u)*.22)}
.tm-rate{display:flex;align-items:baseline;justify-content:space-between;white-space:nowrap;
  padding:calc(var(--u)*.2) calc(var(--u)*.55);border-radius:var(--rad);background:rgba(var(--n),.7);
  color:rgba(243,239,232,.78);font-size:var(--fs-xs);font-weight:650;font-stretch:87%}
.tm-rate b{color:var(--ink);font-size:var(--fs-s);font-weight:750}
.tm-card{border-radius:var(--rad);background:var(--pan);overflow:hidden}
.hud-sectors{display:flex;gap:2px}
.hud-sectors .sc{position:relative;z-index:0;flex:1 1 0;height:calc(var(--u)*.9);display:grid;place-items:center;font-size:var(--fs-xs);font-stretch:86%;font-weight:750;letter-spacing:.06em;color:rgba(243,239,232,.75)}
.hud-sectors .sc i{position:absolute;inset:0;z-index:-1;background:rgba(243,239,232,.08)}
.sc.cur{color:var(--ink)}
.sc.cur i{background:rgba(243,239,232,.08);box-shadow:inset 0 -2px 0 var(--ink);animation:agpulse 1.1s ease-in-out infinite}
.sc.slower i{background:var(--amber)}.sc.pb i{background:var(--green)}.sc.best i{background:var(--purple)}
.sc.slower,.sc.pb,.sc.best{color:#0b0d14}
.tm-main{display:flex;align-items:center;justify-content:space-between;gap:calc(var(--u)*.7);height:calc(var(--u)*2.25);padding:0 calc(var(--u)*.65)}
.hud-place{display:flex;align-items:baseline;font-stretch:80%;font-weight:800;line-height:1}
.hud-place .n{display:inline-block;font-size:calc(var(--u)*1.52);min-width:.55em}
.hud-place .of{font-size:calc(var(--u)*.95);font-weight:600;color:rgba(243,239,232,.66);margin-left:.1em}
.hud-place .n.up{animation:agup 1.3s ease-out}
.hud-place .n.dn{animation:agdn 1.3s ease-out}
.hud-clock{font-size:calc(var(--u)*1.52);font-stretch:80%;font-weight:700;line-height:1;text-align:right;white-space:nowrap}
.hud-clock.pb{color:var(--green)}
.tm-row{position:relative;display:flex;align-items:center;justify-content:space-between;height:calc(var(--u)*1.36);padding:0 calc(var(--u)*.65);box-shadow:inset 0 1px 0 var(--line);white-space:nowrap}
.tm-row b{font-size:calc(var(--u)*.92);font-stretch:82%;font-weight:700}
.tm-row b.nil{font-weight:500;color:rgba(243,239,232,.6)}
.tm-delta b{font-size:calc(var(--u)*1)}
.tm-delta:not(.neg):not(.pos) b{font-weight:500;color:rgba(243,239,232,.6)}
.tm-delta.neg{color:var(--green)}
.tm-delta.pos{color:var(--amber)}
.tm-delta:is(.neg,.pos){box-shadow:inset 0 1px 0 var(--line),inset 0 -2px 0 currentColor}
.tm-delta:is(.neg,.pos)::before{content:"";position:absolute;inset:0;z-index:-1;background:currentColor;opacity:.13}

/* map, bottom left: the road ahead (or the whole circuit: the Track map setting) drawn straight onto the scene,
   held by its own dark casing; the corner being approached is named above it */
.hud-map{left:var(--pl);bottom:var(--pb);width:calc(var(--u)*11)}
.hud-map canvas{display:block;width:calc(var(--u)*11);height:calc(var(--u)*11)}
.hud-corner{height:1.3em;margin-bottom:calc(var(--u)*.3);font-size:var(--fs-s);font-weight:750;font-stretch:96%;letter-spacing:.16em;text-align:center;text-transform:uppercase;white-space:nowrap;color:var(--glow-hot);opacity:0;transition:opacity .35s ease}
.hud-corner.on{opacity:1}

/* telemetry, bottom right, in the lighter tone: the active aero mode and the aid lamps (TC, ABS: the same
   lamps as the rev row, amber while they work) over the pedal trace (throttle green, brake red) */
.hud-car{right:var(--pr);bottom:var(--pb);width:calc(var(--u)*14.7);border-radius:var(--rad);background:var(--pan2);box-shadow:inset 0 0 0 1px rgba(243,239,232,.16);overflow:hidden}
.car-row{display:flex;align-items:center;justify-content:space-between;gap:calc(var(--u)*.6);height:calc(var(--u)*1.4);padding:0 calc(var(--u)*.7);
  font-size:calc(var(--u)*.68);font-stretch:92%;font-weight:800;letter-spacing:.06em;line-height:1;text-transform:uppercase;white-space:nowrap}
.car-aero{display:flex;align-items:center;gap:.4em;min-width:0;color:rgba(243,239,232,.88);transition:color .2s linear}
.car-aero svg{flex:none;width:1.6em;height:1.6em;margin:-.2em 0;fill:none;stroke:currentColor;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round;overflow:visible}
.car-aero .fl{transform-origin:13px 12.6px;transform:rotate(-24deg);transition:transform .3s cubic-bezier(.3,.9,.3,1)}      /* the flap: set for downforce, flat for low drag, upright as an air brake */
.car-aero[data-m="low"] .fl{transform:rotate(-2deg)}
.car-aero[data-m="brake"] .fl{transform:rotate(-68deg)}
.car-aero[data-m="low"]{color:var(--ice)}
.car-aero[data-m="brake"]{color:var(--amber)}
.car-aids{flex:none;display:flex;gap:calc(var(--u)*.55)}
.car-aids i{display:flex;align-items:center;gap:.5em;font-style:normal;color:rgba(243,239,232,.66);transition:color .1s linear}
.car-aids i::before{content:"";flex:none;width:calc(var(--u)*.5);height:calc(var(--u)*.5);border-radius:50%;background:rgba(243,239,232,.2);box-shadow:inset 0 0 0 1px rgba(var(--n),.45),0 1px 2px rgba(0,0,0,.45)}
.car-aids i.on{color:var(--amber)}
.car-aids i.on::before{background:var(--amber);box-shadow:0 0 .7em rgba(255,190,90,.85)}
.car-ty{height:calc(var(--u)*1.7);padding-bottom:calc(var(--u)*.25)}
.ty-name{display:flex;align-items:center;gap:.6em;min-width:0;color:rgba(243,239,232,.88)}
.ty-name b{flex:none;display:grid;place-items:center;width:1.55em;height:1.55em;border-radius:50%;border:.16em solid var(--tc,#f3efe8);font-size:.9em;font-weight:800;line-height:1;color:var(--tc,#f3efe8)}
[data-t="S"]{--tc:#ff5a5f}[data-t="M"]{--tc:#ffd23a}[data-t="H"]{--tc:#f3f5fc}[data-t="I"]{--tc:#3fd070}[data-t="W"]{--tc:#4d9dff}
.tw-row .cd[data-t]::after,.rs-row .nm[data-t]::after{content:attr(data-t);margin-left:.6em;font-size:.72em;font-weight:800;letter-spacing:0;color:var(--tc)}
.ty-set{flex:none;display:grid;grid-template-columns:repeat(2,calc(var(--u)*.5));grid-auto-rows:calc(var(--u)*.6);gap:calc(var(--u)*.14) calc(var(--u)*.7)}
.ty-set i{position:relative;overflow:hidden;border-radius:calc(var(--u)*.12);background:rgba(243,239,232,.16);box-shadow:inset 0 0 0 1px rgba(var(--n),.45)}
.ty-set i::before{content:"";position:absolute;left:0;right:0;bottom:0;height:var(--t,100%);background:var(--green);transition:height .4s linear,background-color .4s linear}
.ty-set i.cold::before{background:var(--ice)}
.ty-set i.hot::before{background:var(--amber)}
.ty-set i.low{box-shadow:inset 0 0 0 1px var(--red)}
.hud-car canvas{display:block;box-sizing:border-box;width:calc(100% - var(--u)*1.2);height:calc(var(--u)*2.9);margin:0 calc(var(--u)*.6) calc(var(--u)*.6);border:1px solid rgba(243,239,232,.3);border-radius:calc(var(--u)*.22);background:rgba(var(--n),.28)}

/* drive cluster, bottom centre, packaged the way the genre does it and floating on the road under the car (no
   plate). A straight row of rev lamps as on a steering wheel (green, red, blue; all blue and flashing at the shift
   point). Beneath them one band: the brake (red, growing outwards to the left), the hybrid charge in the middle
   (a tab that fills behind its figure), the throttle (green, growing outwards to the right). Then revs, the boxed
   gear and speed. */
.hud-drive{left:50%;bottom:var(--pb);width:calc(var(--u)*14);transform:translateX(-50%)}
.hud-drive::before{content:"";position:absolute;z-index:-1;pointer-events:none;left:-32%;right:-32%;top:calc(var(--u)*-2.2);bottom:calc(var(--pb)*-1);
  background:radial-gradient(50% 100% at 50% 100%,rgba(var(--n),.5),rgba(var(--n),.24) 52%,rgba(var(--n),0) 100%)}
.hud-drive[data-layout="wheel"]{display:none}
.ag .ag-hud .hud-drive[data-layout="halo"]{
  --halo-width:clamp(128px,var(--halo-span),min(42vw,36vh,calc(var(--ub)*17)));
  --u:calc(var(--halo-width)/14);--fs-xs:max(8px,calc(var(--u)*.64));
  left:clamp(calc(var(--pl) + var(--halo-width)/2),var(--halo-x),calc(100% - var(--pr) - var(--halo-width)/2));
  top:clamp(var(--pt),calc(var(--halo-y) + var(--u)*.5),calc(100% - var(--pb) - var(--u)*5.6));
  bottom:auto;width:var(--halo-width);animation:none}
.ag .ag-hud .hud-drive[data-layout="halo"]::before{inset:calc(var(--u)*-.38) calc(var(--u)*-.3);border-radius:calc(var(--u)*.55);
  background:linear-gradient(180deg,rgba(var(--n),.74),rgba(var(--n),.5));box-shadow:inset 0 1px rgba(243,239,232,.18)}
.hud-drive[data-layout="halo"] .dr-band{justify-content:center}
.hud-drive[data-layout="halo"] .dbar{display:none}
.hud-drive[data-layout="halo"] .dr-main{height:calc(var(--u)*2.65);align-items:center}
.hud-drive[data-layout="halo"] .gear{font-size:calc(var(--u)*2.65)}
.hud-drive[data-layout="halo"] .spd b{font-size:calc(var(--u)*2.25)}
.rev{display:flex;justify-content:center;gap:.34em;font-size:var(--u)}
.rev i{flex:none;width:.5em;height:.5em;border-radius:50%;background:rgba(243,239,232,.2);box-shadow:inset 0 0 0 1px rgba(var(--n),.45),0 1px 2px rgba(0,0,0,.45);transition:background-color 50ms linear,box-shadow 50ms linear}
.rev i.on:nth-child(-n+5){background:#5df29a;box-shadow:0 0 .55em rgba(93,242,154,.8)}
.rev i.on:nth-child(n+6):nth-child(-n+10){background:#ff5148;box-shadow:0 0 .55em rgba(255,81,72,.85)}
.rev i.on:nth-child(n+11){background:#6ab8ff;box-shadow:0 0 .6em rgba(106,184,255,.9)}
.hud-drive.shift .rev i{background:#9ad0ff;box-shadow:0 0 .75em rgba(140,203,255,.95);animation:agblink .12s steps(2,end) infinite}
.dr-band{display:flex;align-items:center;gap:calc(var(--u)*.3);margin-top:calc(var(--u)*.42);filter:drop-shadow(0 1px 2px rgba(0,0,0,.5))}
.dbar{position:relative;flex:1 1 0;height:calc(var(--u)*.5);background:rgba(243,239,232,.26);overflow:hidden;
  -webkit-mask:repeating-linear-gradient(90deg,#000 0 calc(var(--u)*.3),transparent calc(var(--u)*.3) calc(var(--u)*.39));mask:repeating-linear-gradient(90deg,#000 0 calc(var(--u)*.3),transparent calc(var(--u)*.3) calc(var(--u)*.39))}
.dbar.br{transform:skewX(24deg)}
.dbar.th{transform:skewX(-24deg)}
.dbar i{position:absolute;inset:0;transform:scaleX(0);transform-origin:left center;background:var(--green)}
.dbar.br i{transform-origin:right center;background:var(--red)}
.hy{position:relative;flex:none;display:flex;align-items:center;justify-content:center;width:calc(var(--u)*6);height:calc(var(--u)*1.02);
  clip-path:polygon(0 0,100% 0,calc(100% - var(--u)*.45) 100%,calc(var(--u)*.45) 100%);background:rgba(var(--n),.55);
  font-size:calc(var(--u)*.68);font-stretch:88%;font-weight:800;letter-spacing:.04em;line-height:1;color:var(--ice)}
.hy i{position:absolute;inset:0;z-index:-1;transform-origin:left center;background:currentColor;opacity:.3}      /* the charge fills the tab behind its figure */
.hud-drive.dep .hy{color:#fff}
.hud-drive.dep .hy i{animation:agblink .5s ease-in-out infinite}
.hud-drive.gen .hy{color:var(--green)}
.hud-drive.ot .hy{color:var(--purple)}
.hud-drive.low .hy{color:var(--amber)}
.dr-main{display:grid;grid-template-columns:1fr calc(var(--u)*3.6) 1fr;align-items:end;column-gap:calc(var(--u)*.5);height:calc(var(--u)*3.2);margin-top:calc(var(--u)*.34)}
.rpm,.spd{min-width:0;display:flex;flex-direction:column;line-height:.84;white-space:nowrap}
.rpm{align-items:flex-end;text-align:right}
.rpm b{font-size:calc(var(--u)*1.5);font-stretch:78%;font-weight:600;color:rgba(243,239,232,.88)}
.spd b{font-size:calc(var(--u)*2.6);font-stretch:76%;font-weight:700}
.rpm .ag-cap,.spd .ag-cap{margin-top:calc(var(--u)*.36);line-height:1;color:rgba(243,239,232,.8)}
.gearbox{align-self:stretch;display:grid;place-items:center;border-radius:calc(var(--u)*.3);background:rgba(var(--n),.46);box-shadow:inset 0 0 0 1px rgba(243,239,232,.18),inset 0 2px 0 var(--glow)}
.gear{display:inline-block;font-size:calc(var(--u)*3.2);font-stretch:84%;font-weight:800;line-height:1;transition:color .08s linear}
.gear.pop{animation:aggear .26s cubic-bezier(.2,.9,.3,1)}
.hud-drive.shift .gear{color:#9ad0ff;text-shadow:0 0 .35em rgba(106,184,255,.75),0 1px 2px rgba(0,0,0,.7)}

/* the panels are frosted glass over the scene (pointer devices; phones keep the plain, darker fill) */
@supports ((backdrop-filter:blur(1px)) or (-webkit-backdrop-filter:blur(1px))){
  .ag:not(.touch) .ag-hud{--pan:rgba(var(--n),.72);--pan2:rgba(var(--n),.6)}
  .ag:not(.touch) :is(.tw-top,.hud-tower,.hud-gaps,.tm-card,.hud-car){-webkit-backdrop-filter:blur(8px) saturate(1.2);backdrop-filter:blur(8px) saturate(1.2)}
  .ag:not(.touch) .tw-top{background:rgba(var(--n),.88)}      /* the header is the one solid anchor; everything else lets the scene through */
  .ag:not(.touch) .hud-warn{-webkit-backdrop-filter:blur(8px) saturate(1.25);backdrop-filter:blur(8px) saturate(1.25)}
}
/* panels slide in from their edges when the HUD comes up */
@media (prefers-reduced-motion:no-preference){
  .ag-hud.on .hud-pos{animation:aghinL .7s cubic-bezier(.2,.8,.2,1) both}
  .ag-hud.on .hud-map{animation:aghinL .7s .1s cubic-bezier(.2,.8,.2,1) both}
  .ag-hud.on .hud-time{animation:aghinR .7s .05s cubic-bezier(.2,.8,.2,1) both}
  .ag-hud.on .hud-car{animation:aghinR .7s .15s cubic-bezier(.2,.8,.2,1) both}
  .ag-hud.on .hud-drive{animation:aghinB .7s .15s cubic-bezier(.2,.8,.2,1) both}
}

.hud-mid{position:absolute;left:0;right:0;top:calc(var(--pt) + var(--u)*1.4);display:flex;flex-direction:column;align-items:center;gap:calc(var(--u)*.6);pointer-events:none}
/* the same banner over the menus (the title, intro, results), where the HUD is hidden */
.ag-toast{position:absolute;left:0;right:0;top:calc(var(--pt) + var(--ub)*1.4);display:flex;justify-content:center;pointer-events:none;
  --u:calc(var(--ub)*1.2);text-shadow:0 1px 2px rgba(0,0,0,.7)}
.hud-msg{display:flex;align-items:center;gap:calc(var(--u)*1);max-width:calc(100% - var(--pl) - var(--pr));padding:calc(var(--u)*.5) calc(var(--u)*2.2);opacity:0;text-align:center;text-wrap:balance;
  background:linear-gradient(90deg,rgba(var(--n),0),rgba(var(--n),.7) 14%,rgba(var(--n),.7) 86%,rgba(var(--n),0));
  font-size:calc(var(--u)*1.05);font-stretch:114%;font-weight:700;letter-spacing:.26em;text-transform:uppercase}
.hud-msg::before,.hud-msg::after{content:"";flex:none;width:calc(var(--u)*2.2);height:1px;background:currentColor;opacity:.75}
.hud-msg i{flex:none;display:flex;margin-right:calc(var(--u)*-.4)}
.hud-msg i:empty{display:none}
.hud-msg span{min-width:0;overflow-wrap:anywhere}
.hud-msg svg{width:calc(var(--u)*1.4);height:calc(var(--u)*1.4);fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round;filter:drop-shadow(0 1px 2px rgba(0,0,0,.6))}
/* Leave both timing panels clear. Spoken instructions can be a full
   sentence, so keep natural casing and wrap inside the centre lane. */
.hud-mid .hud-msg[data-icon="radio"]{font-size:max(12px,calc(var(--u)*.91));font-stretch:100%;font-weight:630;letter-spacing:.026em;line-height:1.34;text-transform:none}
@media(min-width:721px){
  .hud-mid .hud-msg{max-width:calc(100% - var(--pl) - var(--pr) - var(--u)*25);padding-inline:calc(var(--u)*1.2);gap:calc(var(--u)*.7)}
}
@media(min-width:721px) and (max-aspect-ratio:5/4){
  /* The central rev strip and the right status panel need 21.7 units
     on the right half, plus a little separation at tablet widths. */
  .ag-hud{--u:min(calc(var(--ub)*1.2),calc((100vw - var(--pr)*2)/45))}
  .hud-mid .hud-msg{padding-inline:calc(var(--u)*.6);letter-spacing:.08em}
  .hud-mid .hud-msg::before,.hud-mid .hud-msg::after{display:none}
}
.hud-msg[data-kind="good"]{color:var(--green)}
.hud-msg[data-kind="best"]{color:var(--purple)}
.hud-msg[data-kind="warn"]{color:var(--amber)}
.hud-msg[data-kind="flag"]::before,.hud-msg[data-kind="flag"]::after{width:calc(var(--u)*2.4);height:calc(var(--u)*.6);opacity:.9;background:repeating-conic-gradient(var(--ink) 0 25%,transparent 0 50%) 0 0/calc(var(--u)*.6) calc(var(--u)*.6)}
.hud-warn{display:none;padding:calc(var(--u)*.35) calc(var(--u)*1.2);background:rgba(var(--n),.6);border-block:1px solid var(--amber);color:var(--amber);font-size:calc(var(--u)*1.1);font-stretch:114%;font-weight:750;letter-spacing:.3em;animation:agblink .8s ease-in-out infinite}
.hud-warn.on{display:block}
.hud-reset{display:none;pointer-events:auto;cursor:pointer;padding:.5em 1em;border-radius:var(--rad);background:rgba(var(--n),.7);font-size:var(--fs-s);letter-spacing:.16em;text-transform:uppercase;color:var(--ink)}
.hud-reset.on{display:block}
.hud-form{text-align:center;opacity:0;transition:opacity .4s ease}
.hud-form.on{opacity:1}
.hud-form .t{font-stretch:120%;font-weight:750;font-size:calc(var(--u)*1.3);letter-spacing:.34em;text-transform:uppercase;margin-right:-.34em}
.hud-form .s{margin-top:calc(var(--u)*.5);color:var(--ink)}
.hud-form .c{margin-top:calc(var(--u)*.7);font-size:calc(var(--u)*1.2);font-stretch:80%;font-weight:650;color:var(--glow-hot)}
.hud-form .k{display:none;margin:calc(var(--u)*.9) auto 0;width:max-content;min-height:40px;box-sizing:border-box;padding:.85em 1.4em;border:1px solid rgba(243,239,232,.4);border-radius:calc(var(--u)*.5);
  background:rgba(var(--n),.45);font-size:var(--fs-s);font-weight:700;letter-spacing:.16em;text-transform:uppercase;pointer-events:auto;cursor:pointer}
.ag.touch .hud-form.on .k{display:block}
.hud-form .c.big{font-size:calc(var(--u)*5);font-weight:800;line-height:1;color:var(--ink)}
.hud-green{position:absolute;left:0;right:0;top:25%;height:calc(var(--u)*5.2);display:grid;place-items:center;opacity:0;
  background:linear-gradient(90deg,rgba(98,230,160,0),rgba(98,230,160,.3) 28%,rgba(98,230,160,.3) 72%,rgba(98,230,160,0))}
.hud-green::before,.hud-green::after{content:"";position:absolute;left:0;right:0;height:1px;background:linear-gradient(90deg,rgba(98,230,160,0),rgba(98,230,160,.9) 30%,rgba(98,230,160,.9) 70%,rgba(98,230,160,0))}
.hud-green::before{top:0}.hud-green::after{bottom:0}
.hud-green b{font-stretch:125%;font-weight:800;font-size:calc(var(--u)*2.5);letter-spacing:.5em;margin-right:-.5em;color:#eafff3;text-shadow:0 0 calc(var(--u)*1.2) rgba(98,230,160,.9),0 1px 2px rgba(0,0,0,.5)}
.hud-start{position:absolute;top:calc(var(--pt) + var(--u)*5.2);left:50%;transform:translateX(-50%);display:none;gap:calc(var(--u)*.8);
  padding:calc(var(--u)*.8);background:rgba(13,19,28,.88);border:1px solid rgba(216,226,245,.24);border-radius:calc(var(--u)*.6)}
.hud-start.on{display:flex}
.hud-start i{width:calc(var(--u)*2.3);height:calc(var(--u)*2.3);border-radius:100%;background:#351c25;border:1px solid #873147}
.hud-start i.lit{background:#ff353f;border-color:#ff7f84;box-shadow:0 0 calc(var(--u)*1.25) #ff4148}

/* ---- results */
.rs-wrap{height:100%;max-width:calc(var(--u)*74);margin:0 auto;display:grid;grid-template-columns:minmax(0,calc(var(--u)*21)) minmax(0,1fr);gap:calc(var(--u)*3.2);align-items:center}
.rs-side{display:flex;flex-direction:column;gap:calc(var(--u)*1.1);min-height:0;max-height:100%}
.rs-place{display:flex;align-items:baseline;font-stretch:78%;font-weight:800;line-height:.82}
.rs-place .p{font-size:calc(var(--u)*3);font-weight:600;color:var(--ink-dim)}
.rs-place .n{font-size:calc(var(--u)*8.4);color:var(--glow-hot)}
.rs-place .of{font-size:calc(var(--u)*1.5);font-weight:500;color:var(--ink-dim);margin-left:.5em}
.rs-side .ag-mhead{margin:calc(var(--u)*1.1) 0 0}
.rs-side .ag-menu{padding:0}
.rs-stats{display:grid;grid-template-columns:1fr 1fr;gap:calc(var(--u)*.9) calc(var(--u)*1.4);padding:calc(var(--u)*1) 0;border-block:1px solid var(--hair)}
.rs-stats div{display:flex;flex-direction:column;gap:.25em;min-width:0}
.rs-stats b.me{color:var(--glow-hot)}
.rs-note{margin:0;font-size:var(--fs-s);line-height:1.5;color:var(--ink-dim)}
.rs-stats b{font-size:calc(var(--u)*1.5);font-stretch:80%;font-weight:700;line-height:1;white-space:nowrap}
.rs-stats b.best{color:var(--purple)}
.rs-stats b.worn{color:var(--amber)}
.rs-stats b small{font-size:.55em;font-weight:600;letter-spacing:.1em;color:var(--ink-dim);margin-left:.3em}
.rs-table{align-self:stretch;min-height:0;display:flex;flex-direction:column;justify-content:center;pointer-events:auto}
.rs-scroll{min-height:0;overflow-y:auto;overscroll-behavior:contain;scrollbar-width:thin;scrollbar-color:rgba(243,239,232,.25) transparent}
.rs-row{display:grid;grid-template-columns:2em 2.2em .3em 3em minmax(0,1.2fr) minmax(0,1fr) 5.4em 6em;align-items:center;column-gap:.7em;min-height:max(22px,calc(var(--u)*1.95));padding:0 .7em;
  border-bottom:1px solid rgba(243,239,232,.08);font-size:max(11px,calc(var(--u)*.92));font-stretch:86%;font-weight:500}
.rs-row.hd>*{font-size:var(--fs-xs)}      /* (not the row's: its columns are in em) */
.rs-row.hd{border-bottom-color:rgba(255,138,91,.5);font-stretch:100%;font-weight:600;letter-spacing:.16em;text-transform:uppercase;color:var(--ink-dim)}
.rs-row .pl{text-align:right;font-weight:700}
.rs-row .mv{font-stretch:80%;font-weight:700}
.rs-row .mv:is(.up,.dn)::before{content:"▲";margin-right:.25em;font-size:.7em}
.rs-row .mv.dn::before{content:"▼"}
.rs-row .up{color:var(--green)}
.rs-row .dn{color:var(--red)}
.rs-row.me .dn{color:#ff9a94}
.rs-row .cb{height:1.05em;border-radius:1px;background:var(--c,#8a8f9c)}
.rs-row .cd{font-weight:700;letter-spacing:.07em}
.rs-row .nm,.rs-row .tm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rs-row .tm{color:var(--ink-dim)}
.rs-row .bl,.rs-row .tt{text-align:right;font-stretch:80%;font-weight:600}
.rs-row .bl{color:var(--ink-dim)}
.rs-row .bl.best{color:var(--purple)}
.rs-row.me{background:linear-gradient(90deg,rgba(255,138,91,.3),rgba(255,138,91,.08));box-shadow:inset 2px 0 0 var(--glow)}
.rs-row.me .cd,.rs-row.me .nm{color:var(--glow-hot)}
.rs-row.prov .pl,.rs-row.prov .tt{color:var(--ink-dim)}
@media (max-width:760px),(max-aspect-ratio:1/1){
  .rs-wrap{grid-template-columns:minmax(0,1fr);grid-template-rows:auto minmax(0,1fr);gap:calc(var(--u)*1.4);align-items:stretch}
  .rs-table{justify-content:flex-start}
  .rs-side{gap:calc(var(--u)*.8)}
  .rs-place .n{font-size:calc(var(--u)*5.4)}.rs-place .p{font-size:calc(var(--u)*2.2)}
  .rs-top{display:flex;align-items:flex-end;justify-content:space-between;gap:1em}
  .rs-side .ag-mhead{flex:0 1 auto;margin:0;text-align:right}
  .rs-place{flex:none}
  .rs-stats{grid-template-columns:repeat(4,auto);justify-content:space-between;padding:calc(var(--u)*.7) 0}
  .rs-stats b{font-size:max(13px,calc(var(--u)*1.2))}
  .rs-row{grid-template-columns:1.7em .3em 2.8em minmax(0,1fr) 5.2em;column-gap:.55em;padding:0 .4em}
  .rs-row :is(.mv,.tm,.bl){display:none}
  .rs-side .ag-menu{flex-flow:row wrap;gap:calc(var(--u)*.8)}
  .rs-side .ag-row{flex:1 0 auto;min-height:44px}
}
@media (max-width:480px){.rs-stats{grid-template-columns:1fr 1fr}}

/* ---- touch controls */
.ag-touch{position:absolute;inset:0;display:none}
.ag.touch[data-screen="hud"] .ag-touch{display:block}
.tc-pad{position:absolute;bottom:var(--pb);display:grid;place-items:center;pointer-events:auto;touch-action:none;border:1px solid rgba(243,239,232,.3);border-radius:calc(var(--u)*.8);background:rgba(var(--n),.3);
  color:rgba(243,239,232,.75);font-size:max(11px,calc(var(--u)*.9));font-weight:700;letter-spacing:.16em}
.tc-pad.on{background:rgba(243,239,232,.2)}
.tc-steer{left:var(--pl);width:min(44vw,calc(var(--u)*21));height:calc(var(--u)*7.5)}
.tc-steer i{position:absolute;left:50%;top:14%;bottom:14%;width:2px;margin-left:-1px;background:var(--glow)}
.tc-gas{right:var(--pr);width:calc(var(--u)*7);height:calc(var(--u)*10.5)}
.tc-brk{right:calc(var(--pr) + var(--u)*7.7);width:calc(var(--u)*7);height:calc(var(--u)*7.5)}
.tc-bst{right:var(--pr);bottom:calc(var(--pb) + var(--u)*11.2);width:calc(var(--u)*7);height:calc(var(--u)*3.2);border-color:rgba(159,216,255,.55);color:var(--ice)}
.tc-pause{bottom:auto;top:calc(var(--pt) + var(--u)*11.2);right:var(--pr);width:calc(var(--u)*3.4);height:calc(var(--u)*3.4)}
.ag.touch .hud-map{bottom:auto;top:calc(var(--pt) + var(--u)*9.8)}
.ag.touch .hud-tower{display:none}
.ag.touch .hud-gaps{display:block}
.ag.touch .hud-pos{${COMPACT_HEADER}}
.ag.touch .hud-car{display:none}                                /* the pedals are there */
/* the drive cluster sits between the steering pad and the pedals where there is room, above them where there is not */
@media (max-aspect-ratio:5/4){
  .ag.touch .hud-drive{bottom:calc(var(--pb) + var(--ub)*15.2)}
  .ag.touch .hud-drive::before{top:calc(var(--u)*-2.2);bottom:calc(var(--u)*-2.2);background:radial-gradient(50% 50% at 50% 50%,rgba(var(--n),.62),rgba(var(--n),.3) 55%,rgba(var(--n),0) 100%)}
}

/* ---- small and short viewports */
@media (max-width:720px),(max-height:480px){
  .ag-hud,.ag-toast{--u:var(--ub)}
  .hud-tower{display:none}.hud-gaps{display:block}
  .hud-pos{${COMPACT_HEADER}}
}
@media (max-width:720px){
  .hud-car,.tm-row{display:none}
  .tm-delta:is(.neg,.pos){display:flex}
  .hud-time{width:calc(var(--u)*10.6)}
  .hud-drive{width:calc(var(--u)*13.4)}
  .hud-mid{top:calc(var(--pt) + var(--u)*7.6)}
  .hud-start{top:calc(var(--pt) + var(--u)*11.6)}
  .hud-map,.hud-map canvas{width:calc(var(--u)*9.5)}
  .hud-map canvas{height:calc(var(--u)*9.5)}
  .hud-msg{letter-spacing:.16em;padding-inline:calc(var(--u)*1.2)}
  .ag.touch .hud-mid{top:calc(var(--pt) + var(--u)*19.8)}     /* below the minimap, which moves up for the touch pads */
  .hud-msg::before,.hud-msg::after{width:calc(var(--u)*1.2)}
  .hud-green b{font-size:calc(var(--u)*1.9);letter-spacing:.34em;margin-right:-.34em}
}
@media (max-height:480px){
  .ag-pause .ag-hint{display:none}
  .in-card h1{font-size:calc(var(--u)*2)}
}

@keyframes agblink{50%{opacity:.35}}
@keyframes aggear{0%{transform:scale(1.2);text-shadow:0 0 .4em rgba(243,239,232,.7)}100%{transform:none}}
@keyframes aghinL{from{opacity:0;translate:calc(var(--u)*-1.6) 0}to{opacity:1;translate:0 0}}
@keyframes aghinR{from{opacity:0;translate:calc(var(--u)*1.6) 0}to{opacity:1;translate:0 0}}
@keyframes aghinB{from{opacity:0;translate:0 calc(var(--u)*1.4)}to{opacity:1;translate:0 0}}
@keyframes agpulse{50%{opacity:.4}}
@keyframes agup{0%{color:var(--green);opacity:0;transform:translateY(55%)}24%{opacity:1;transform:none}75%{color:var(--green)}}
@keyframes agdn{0%{color:var(--amber);opacity:0;transform:translateY(-55%)}24%{opacity:1;transform:none}75%{color:var(--amber)}}
${FRONT_CSS}
${BROWSE_CSS}
@media (prefers-reduced-motion:reduce){
  .ag *,.ag *::before,.ag *::after{animation:none!important;transition:none!important}
}
`;

export { UI_CSS };
