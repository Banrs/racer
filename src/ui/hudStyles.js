// The HUD (hud.js), the banner and the touch pads. One material for its panels, dark enough for the scene behind to need no
// blur, strips of one height, hairlines between them, coral as the only accent. The tables stand in the corners, the top
// centre stays clear for the road and for what is said; the map and the drive cluster carry no panel. Sizes are in em of
// the HUD's own unit, a fifth larger than the menus' so that it reads at a glance.

// the tower without its rows, where there is no room for them
const slim = (screen) => `
${screen} .hud-tower{display:none}
${screen} .hud-gaps{display:block}
${screen} .hud-pos{width:7.6em}
${screen} .tw-ses{height:1.95em}
${screen} .tw-ses b{font-size:.95em}
${screen} .tw-ses .ag-dial{width:1.9em;height:.95em}
${screen} .tw-lap b,${screen} .tw-lap .of{font-size:1.16em}
${screen} .tw-lap .rt{font-size:.8em}`;

const HUD_CSS = /* css */`
.ag-hud,.ag-over{--u:1.2rem;--edge:2.2vmin;--v:max(12px,2.2vmin);font-size:var(--u);text-shadow:0 1px 2px rgba(0,0,0,.7)}
.ag-hud{--pan:rgba(var(--n),.82);--pan2:rgba(var(--n),.68);--cell:rgba(var(--i),.08);--soft:rgba(var(--i),.8);--faint:rgba(var(--i),.62);--rad:.34rem}
.ag-hud .ag-cap{font-size:max(9px,.66em);color:var(--faint)}
.hud-pos,.hud-time,.hud-map,.hud-car,.hud-drive{position:absolute;isolation:isolate;contain:layout}
[data-t="S"]{--tc:#ff5a5f}[data-t="M"]{--tc:#ffd23a}[data-t="H"]{--tc:#f3f5fc}[data-t="I"]{--tc:#3fd070}[data-t="W"]{--tc:#4d9dff}
:is(.tw-row,.rs-row) .cb{height:1.05em;border-radius:1em;background:var(--c);box-shadow:0 0 0 1px rgba(var(--i),.28)}
:is(.tw-row .cd,.rs-row .nm)::after{content:attr(data-t);margin-left:.6em;font-size:.72em;font-weight:800;letter-spacing:0;color:var(--tc)}

/* the timing tower, top left: the session with the evening's sun, the lap with the race clock, then a row a driver, the
   gap to the player in a lighter cell. The player's row is one solid bar that reaches past the rest. */
.hud-pos{left:var(--pl);top:var(--pt);width:11.7em}
.tw-ses,.tw-lap{display:flex;align-items:center;padding:0 .85em 0 .75em;background:rgba(var(--n),.9);line-height:1;white-space:nowrap}
.tw-ses{justify-content:space-between;height:2.8em;border-top:2px solid var(--glow);border-radius:var(--rad) var(--rad) 0 0}
.tw-ses b{font-size:1.55em;font-weight:800;letter-spacing:.14em;text-transform:uppercase}
.tw-ses .ag-dial{width:2.7em;height:1.35em}
.tw-lap{gap:.5em;height:1.95em;box-shadow:inset 0 1px 0 var(--cell),inset 0 0 0 9em var(--cell);font-stretch:84%}
.tw-lap b{font-size:1.32em;font-weight:750}
.tw-lap .of{margin-left:-.35em;font-size:1.32em;font-weight:500;color:var(--faint)}
.tw-lap .rt{margin-left:auto;font-weight:600;color:var(--soft)}
.hud-gaps{display:none;padding:.35em .75em .4em;background:var(--pan2);border-radius:0 0 var(--rad) var(--rad);font-size:max(10px,.8em);font-stretch:84%;font-weight:600;line-height:1.5}
.hud-gaps i{display:inline-block;width:1.7em;font-size:.72em;color:var(--ice)}
.tw-row{position:relative;display:grid;grid-template-columns:1.85em .95em minmax(0,1fr) 4.3em;align-items:center;height:1.78em;background:linear-gradient(90deg,var(--pan) 7.4em,var(--pan2) 7.4em);box-shadow:inset 0 1px 0 var(--cell);
  font-stretch:84%;font-weight:700;line-height:1}
.tw-row.none{visibility:hidden}
.tw-row.sep{box-shadow:inset 0 1px 0 var(--cell),inset 0 -2px 0 rgba(var(--i),.3)}
.tw-row:last-child{border-radius:0 0 var(--rad) var(--rad)}
.tw-row .pl{align-self:stretch;display:grid;place-items:center;background:var(--cell);font-weight:650;color:var(--soft);transition:background-color .2s}
.tw-row .cb{justify-self:center;width:.22em}
.tw-row .cd{letter-spacing:.06em}
.tw-row .gp{align-self:stretch;padding-right:.65em;text-align:right;line-height:1.9;font-size:.94em;font-weight:500}
.tw-row .near{background:var(--pan2);font-weight:750;color:var(--glow)}      /* (on its own dark: coral needs it over a cloud) */
.tw-row.me{z-index:1;width:12.3em;border-radius:0 var(--rad) var(--rad) 0;background:linear-gradient(90deg,var(--glow),#ffa880);box-shadow:0 2px 10px rgba(0,0,0,.4);text-shadow:none;color:var(--night);font-weight:800}
.tw-row.me .pl{background:rgba(var(--n),.16);color:inherit}
.tw-row.me .cb{background:var(--night)}
.tw-row.me .cd::after{color:inherit;opacity:.7}
.tw-row.gain .pl{background:var(--green)}
.tw-row.loss .pl{background:var(--red)}
.tw-row:is(.gain,.loss) .pl{text-shadow:none;color:var(--night)}

/* the lap, top right: its sectors, the place and the running time, the last and best laps, and the difference to the best */
.hud-time{right:var(--pr);top:var(--pt);width:10.8em}
.tm-card{border-radius:var(--rad);background:var(--pan);overflow:hidden}
.tm-sectors{display:flex;gap:2px;font-size:max(9px,.66em);font-stretch:86%;font-weight:750;letter-spacing:.06em;line-height:2.1;text-align:center;color:var(--soft)}
.tm-sectors span{flex:1 1 0;background:var(--cell)}
.tm-sectors .cur{color:var(--ink);box-shadow:inset 0 -2px 0 var(--ink)}
.tm-sectors :is(.slower,.pb,.best){color:var(--night);text-shadow:none;background:var(--amber)}
.tm-sectors .pb{background:var(--green)}
.tm-sectors .best{background:var(--purple)}
.tm-main{display:flex;align-items:center;height:2.25em;padding:0 .65em;font-stretch:80%;line-height:1;white-space:nowrap}
.tm-main b{font-size:1.52em;font-weight:800}
.tm-main .of{padding:.32em 0 0 .1em;font-weight:600;color:var(--faint)}
.tm-clock{contain:strict;margin-left:auto;width:5.4em;height:1em;font-size:1.52em;font-weight:700;text-align:right}      /* (it runs every frame: its layout is its own) */
.tm-clock.pb{color:var(--green)}
.tm-row{position:relative;display:flex;align-items:center;justify-content:space-between;height:1.36em;padding:0 .65em;box-shadow:inset 0 1px 0 var(--cell);white-space:nowrap}
.tm-row b{font-stretch:82%;font-weight:700}
.tm-row.tm-delta{height:1.55em;padding-bottom:2px}
.tm-delta:is(.neg,.pos){color:var(--amber);box-shadow:inset 0 -2px 0 currentColor}
.tm-delta.neg{color:var(--green)}
.tm-delta:is(.neg,.pos)::before{content:"";position:absolute;inset:0;background:currentColor;opacity:.13}
.tm-rate{display:flex;flex-wrap:wrap;justify-content:space-between;margin-top:.22em;padding:.2em .65em;border-radius:var(--rad);background:var(--pan);font-size:max(9px,.7em);font-stretch:87%;font-weight:650;white-space:nowrap;color:var(--soft)}
.tm-rate i{flex-basis:100%;font-style:normal;opacity:.6}

/* the map, bottom left, drawn straight onto the scene, with the corner's name over it */
.hud-map{left:var(--pl);bottom:var(--pb);width:11em}
.hud-map canvas{display:block;width:100%;aspect-ratio:1}
.hud-corner{height:1.3em;margin-bottom:.3em;font-size:max(10px,.8em);font-weight:750;letter-spacing:.16em;text-align:center;text-transform:uppercase;white-space:nowrap;color:var(--glow-hot);opacity:0;transition:opacity .35s ease}
.hud-corner.on{opacity:1}

/* the car, bottom right: its wings and driving aids, its tyres, the pedals over the last seconds */
.hud-car{right:var(--pr);bottom:var(--pb);width:14.7em;padding:.35em .6em .6em;border-radius:var(--rad);background:var(--pan)}
.car-row{display:flex;align-items:center;justify-content:space-between;height:2em;padding:0 .15em;font-size:.7em;font-stretch:92%;font-weight:750;letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;color:var(--soft)}
.car-aero,.ty-name{display:flex;align-items:center;gap:.5em}
.car-aero[data-m="low"]{color:var(--ice)}
.car-aero[data-m="brake"]{color:var(--amber)}
.car-aero svg{width:1.6em;fill:none;stroke:currentColor;stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round;overflow:visible}
.car-aero .fl{transform-origin:13px 12.6px;transform:rotate(-24deg);transition:transform .3s ease-out}      /* the flap: set for downforce, flat for low drag, upright as an air brake */
.car-aero[data-m="low"] .fl{transform:rotate(-2deg)}
.car-aero[data-m="brake"] .fl{transform:rotate(-68deg)}
.car-aids{display:flex;gap:.8em}
.car-aids i{display:flex;align-items:center;gap:.5em;color:var(--faint)}
:is(.car-aids i::before,.rev i){content:"";width:.7em;height:.7em;border-radius:50%;background:rgba(var(--i),.22);box-shadow:inset 0 0 0 1px rgba(var(--n),.45)}
.car-aids i.on{color:var(--amber)}
.car-aids i.on::before{background:var(--amber);box-shadow:0 0 .8em var(--amber)}
.ty-name b{display:grid;place-items:center;width:1.7em;height:1.7em;border-radius:50%;border:.16em solid var(--tc);font-size:.85em;font-weight:800;letter-spacing:0;line-height:1;color:var(--tc)}
.ty-set{display:grid;grid-template-columns:.75em .75em;grid-auto-rows:.8em;gap:.2em 1em}
.ty-set i{overflow:hidden;border-radius:.16em;background:rgba(var(--i),.16)}
.ty-set i::before{content:"";display:block;height:100%;transform-origin:bottom;transform:scaleY(var(--t,1));background:var(--green)}
.ty-set .cold::before{background:var(--ice)}
.ty-set .hot::before{background:var(--amber)}
.ty-set .low{outline:1px solid var(--red)}
.hud-car canvas{display:block;width:100%;height:2.9em;margin-top:.2em;border:1px solid rgba(var(--i),.24);border-radius:.2em}

/* the drive cluster, bottom centre: the rev lamps as on a steering wheel, the pedals growing outwards from the charge, then
   the revs, the gear and the speed. It stands on a soft shade, on the road under the car. */
.hud-drive{left:50%;bottom:var(--pb);width:14em;transform:translateX(-50%)}
.hud-drive::before{content:"";position:absolute;z-index:-1;inset:-2.2em -32% calc(var(--pb)*-1);background:radial-gradient(50% 100% at 50% 100%,rgba(var(--n),.5),rgba(var(--n),.24) 52%,transparent)}
.hud-drive[data-layout="wheel"]{display:none}
.hud-drive[data-layout="halo"]{--w:clamp(128px,var(--halo-span),min(42vw,36vh,17rem));font-size:calc(var(--w)/14);
  left:clamp(var(--pl) + var(--w)/2,var(--halo-x),100% - var(--pr) - var(--w)/2);top:clamp(var(--pt),calc(var(--halo-y) + .5em),100% - var(--pb) - 5.6em);bottom:auto}
.hud-drive[data-layout="halo"]::before{inset:-.4em -.3em;border-radius:.55em;background:var(--pan2)}
.hud-drive[data-layout="halo"] .dbar{visibility:hidden}
.rev{display:flex;justify-content:center;gap:.34em}
.rev i{width:.5em;height:.5em}
.rev i.on{background:#6ab8ff;box-shadow:0 0 .6em #6ab8ff}
.rev i.on:nth-child(-n+10){background:#ff5148;box-shadow:0 0 .6em #ff5148}
.rev i.on:nth-child(-n+5){background:#5df29a;box-shadow:0 0 .6em #5df29a}
.shift .rev i.on{background:#9ad0ff;box-shadow:0 0 .75em #9ad0ff}
.shift .rev{animation:agblink .12s steps(2,end) infinite}
.dr-band{display:flex;align-items:center;gap:.3em;margin-top:.42em}
.dbar{position:relative;flex:1 1 0;height:.5em;overflow:hidden;background:rgba(var(--i),.24);transform:skewX(-24deg)}
.dbar.br{transform:skewX(24deg)}
.dbar i{position:absolute;inset:0;transform:scaleX(0);transform-origin:left;background:var(--green)}
.dbar.br i{transform-origin:right;background:var(--red)}
.dbar::after{content:"";position:absolute;inset:0;background:repeating-linear-gradient(90deg,transparent 0 .3em,rgba(var(--n),.8) .3em .39em)}
.hy{position:relative;display:grid;place-items:center;width:6em;height:1.02em;clip-path:polygon(0 0,100% 0,calc(100% - .45em) 100%,.45em 100%);background:rgba(var(--n),.6);line-height:1;text-shadow:none;color:var(--ice)}
.hy b{position:relative;font-size:.68em;font-stretch:88%;font-weight:800;letter-spacing:.04em}
.hy i{position:absolute;inset:0;transform-origin:left;background:currentColor;opacity:.3}
.hy[data-does="spend"]{color:#fff}
.hy[data-does="charge"]{color:var(--green)}
.hy[data-does="armed"]{color:var(--purple)}
.hy[data-does="low"]{color:var(--amber)}
.dr-main{display:grid;grid-template-columns:1fr 3.6em 1fr;align-items:end;column-gap:.5em;height:3.2em;margin-top:.34em}
.rpm,.spd{display:flex;flex-direction:column;min-width:0;line-height:.84;white-space:nowrap}
.rpm{align-items:flex-end}
.rpm b{font-size:1.5em;font-stretch:78%;font-weight:600;color:var(--soft)}
.spd b{font-size:2.6em;font-stretch:76%;font-weight:700}
.dr-main .ag-cap{margin-top:.55em;line-height:1;color:var(--soft)}
.gearbox{align-self:stretch;display:grid;place-items:center;border-radius:.3em;background:rgba(var(--n),.5);box-shadow:inset 0 0 0 1px rgba(var(--i),.18),inset 0 2px 0 var(--glow)}
.gearbox b{font-size:3.2em;font-stretch:84%;font-weight:800;line-height:1}
.shift .gearbox b{color:#9ad0ff}

/* what is said, in the middle: the banner, over every screen, and below it on the HUD the warnings and the way to the start.
   One plate and one voice; an engineer's sentence keeps its own case and stays between the two tables. */
.hud-msg,.hud-mid{position:absolute;left:50%;transform:translateX(-50%);width:max-content;max-width:calc(100% - var(--pl) - var(--pr))}
.hud-msg{top:calc(var(--pt) + var(--mid,1.2em));opacity:0;display:flex;align-items:center;justify-content:center;gap:1em}
.hud-mid{top:calc(var(--pt) + var(--mid,1.2em) + 3.4em);display:flex;flex-direction:column;align-items:center;gap:.6em}
:is(.hud-msg,.hud-warn,.hud-form){padding:.5em 2.2em;text-align:center;text-wrap:balance;background:linear-gradient(90deg,transparent,rgba(var(--n),.76) 14%,rgba(var(--n),.76) 86%,transparent)}
:is(.hud-msg,.hud-warn,.hud-form>b){font-size:1.05em;font-stretch:114%;font-weight:700;letter-spacing:.22em;text-transform:uppercase}
.hud-msg::before,.hud-msg::after{content:"";flex:none;width:2.2em;height:1px;background:currentColor;opacity:.75}
.hud-msg svg{display:block;width:1.4em;fill:none;stroke:currentColor;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.hud-msg i:empty{display:none}
.hud-msg span{min-width:0;overflow-wrap:anywhere}
.hud-msg[data-kind="good"]{color:var(--green)}
.hud-msg[data-kind="best"]{color:var(--purple)}
.hud-msg[data-kind="warn"],.hud-warn{color:var(--amber)}
.hud-msg[data-kind="flag"]::before,.hud-msg[data-kind="flag"]::after{height:.6em;opacity:.9;background:repeating-conic-gradient(var(--ink) 0 25%,transparent 0 50%) 0 0/.6em .6em}
.hud-msg[data-icon="radio"]{font-size:max(12px,.91em);font-stretch:100%;font-weight:630;letter-spacing:.026em;line-height:1.34;text-transform:none}
.hud-warn{display:none}
.hud-warn.on{display:block;animation:agblink .8s ease-in-out infinite}
.hud-reset{display:none;padding:.5em 1em;border-radius:var(--rad);background:var(--pan);font-size:max(10px,.8em);letter-spacing:.14em;text-transform:uppercase;pointer-events:auto;cursor:pointer}
.hud-reset.on{display:block}
.hud-form,.hud-start{display:none}
[data-phase="formation"] .hud-form{display:flex;flex-direction:column;align-items:center;gap:.4em}
.hud-form .ag-cap{color:var(--ink)}
.hud-form .c{font-size:1.2em;font-stretch:80%;font-weight:650;color:var(--glow-hot)}
.hud-form .c.big{font-size:5em;font-weight:800;line-height:1;color:var(--ink)}
.hud-form .k{display:none;margin-top:.4em;padding:.85em 1.4em;border:1px solid rgba(var(--i),.4);border-radius:.6em;background:var(--pan2);font-size:max(10px,.8em);font-weight:700;letter-spacing:.14em;text-transform:uppercase;pointer-events:auto;cursor:pointer}
[data-phase="grid"] .hud-start{position:absolute;top:calc(var(--pt) + var(--mid,1.2em) + 4em);left:50%;transform:translateX(-50%);display:flex;gap:.8em;padding:.8em;border-radius:.6em;background:var(--pan)}
.hud-start i{width:2.3em;height:2.3em;border-radius:50%;background:#3a1c24}
.hud-start i.on{background:#ff353f;box-shadow:0 0 1.25em #ff4148}
.hud-net{position:absolute;left:50%;bottom:calc(var(--pb) + 7em);transform:translateX(-50%);margin:0;padding:.4em .7em;border-radius:var(--rad);background:var(--pan);font:max(10px,.6em)/1.4 ui-monospace,Consolas,monospace;white-space:pre-wrap;pointer-events:auto;cursor:pointer}
@keyframes agblink{50%{opacity:.35}}

/* the panels come in from their edges with the HUD */
.ag-hud.on :is(.hud-pos,.hud-map){animation:hud-in .7s cubic-bezier(.2,.8,.2,1) backwards;--from:-1.6em 0}
.ag-hud.on :is(.hud-time,.hud-car){animation:hud-in .7s .05s cubic-bezier(.2,.8,.2,1) backwards;--from:1.6em 0}
.ag-hud.on .hud-drive{animation:hud-in .7s .1s cubic-bezier(.2,.8,.2,1) backwards;--from:0 1.4em}
@keyframes hud-in{from{opacity:0;translate:var(--from)}}

/* ---- the touch pads: steering at the left, the pedals at the right, in place of the car's panel and the tower's rows */
.ag:not(.touch[data-screen="hud"]) .ag-touch{display:none}
.tc-pad{position:absolute;bottom:var(--pb);display:grid;place-items:center;border:1px solid rgba(var(--i),.3);border-radius:.7em;background:rgba(var(--n),.4);
  font-size:1rem;font-weight:700;letter-spacing:.14em;color:var(--soft);pointer-events:auto;touch-action:none}
.tc-pad.on{background:rgba(var(--i),.2)}
.tc-steer{left:var(--pl);width:min(44vw,21em);height:7.5em}
.tc-steer i{width:2px;height:72%;background:var(--glow)}
.tc-gas{right:var(--pr);width:7em;height:10.5em}
.tc-brk{right:calc(var(--pr) + 7.7em);width:7em;height:7.5em}
.tc-bst{right:var(--pr);bottom:calc(var(--pb) + 11.2em);width:7em;height:3.2em;border-color:rgba(159,216,255,.55);color:var(--ice)}
.tc-pause{bottom:auto;top:calc(var(--pt) + 11.2em);right:var(--pr);width:44px;height:44px}
.ag.touch .hud-map{bottom:auto;top:calc(var(--pt) + 9.8em)}
.ag.touch .hud-car{display:none}
.ag.touch .hud-form .k{display:block}

/* ---- less room: the HUD in the menus' unit, or as large as leaves a lane between its tables; upright, the middle stands
   below them, and on a touch screen below the map, which the pads have sent up */
${slim('.ag.touch')}
@media (min-width:721px){
  .ag[data-screen="hud"] :is(.hud-msg,.hud-mid){max-width:calc(100% - var(--pl) - var(--pr) - var(--u)*25)}
}
@media (min-width:721px) and (max-aspect-ratio:5/4){
  .ag-hud,.ag-over{--u:min(1.2rem,calc((100vw - 2*max(16px,2.2vmin))/45))}
  .hud-msg{padding-inline:.6em;letter-spacing:.08em}
  .hud-msg::before,.hud-msg::after{display:none}
}
@media (max-width:720px),(max-height:480px){
  .ag-hud,.ag-over{--u:1rem}
  ${slim('.ag')}
}
@media (max-width:720px){
  .hud-car,.tm-row:not(.neg,.pos){display:none}
  .hud-map{width:9.5em}
  .hud-drive{width:13.4em}
  .hud-msg,.hud-warn{letter-spacing:.14em;padding-inline:1.2em}
  .hud-msg::before,.hud-msg::after{width:1.2em}
  .ag[data-screen="hud"]{--mid:7.6em}
  .ag.touch[data-screen="hud"]{--mid:20.6em}
}
@media (max-aspect-ratio:5/4){
  .ag.touch .hud-drive{bottom:calc(var(--pb) + 15.2rem)}
  .ag.touch .hud-drive::before{inset:-2.2em -32%;background:radial-gradient(50% 50% at 50% 50%,rgba(var(--n),.62),rgba(var(--n),.3) 55%,transparent)}
}
`;

export { HUD_CSS };
