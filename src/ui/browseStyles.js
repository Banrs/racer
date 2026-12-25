// The garage and the track selector (browse.js): the picture fills the screen, the words stand at its left and the
// strip of choices along its foot; upright, the picture takes the top and everything else stands under it.
const BROWSE_CSS = /* css */`
.ag-browse{display:grid;overflow:hidden;isolation:isolate;grid-template:auto minmax(0,1fr) auto auto/minmax(0,max(270px,27vw)) minmax(0,1fr);column-gap:3vw}
.ag[data-screen="browse"] .ag-scrim{opacity:1;background:
  linear-gradient(90deg,rgba(var(--n),.8),rgba(var(--n),.68) 14%,rgba(var(--n),.42) 28%,rgba(var(--n),.16) 40%,transparent 54%),
  linear-gradient(0deg,rgba(var(--n),.84),rgba(var(--n),.56) 14%,rgba(var(--n),.18) 26%,transparent 38%)}
.ag[data-screen="browse"]:has([data-page="tracks"]) .ag-scrim{background:linear-gradient(90deg,rgba(var(--n),.9),rgba(var(--n),.78) 30%,rgba(var(--n),.66)),linear-gradient(0deg,rgba(var(--n),.7),transparent 40%)}
.br-stage,.br-relief,.br-wipe{position:absolute;inset:0;z-index:-1;width:100%;height:100%}
.ag-browse.on .br-stage.hand{pointer-events:auto;touch-action:none;cursor:grab}
.br-stage.hand.held{cursor:grabbing}
.br-wipe{left:-15%;width:130%;background:linear-gradient(90deg,transparent,#020306 22%,#020306 78%,transparent)}
.br-top,.br-info,.br-foot,.br-help{min-width:0;transition:opacity .3s ease}
.ag-browse.gone :is(.br-top,.br-info,.br-foot,.br-help){opacity:0}
.ag-browse :is(button,.br-set):focus-visible{box-shadow:0 0 0 2px var(--glow)}

.br-top{grid-area:1/1/2/3;display:flex;align-items:center;gap:1.1em}
.br-back{display:flex;align-items:center;gap:.4em;min-height:44px;padding-right:.9em;font-size:1.2rem;font-weight:600}
.br-back i{font-size:1.5em;line-height:.8;margin-top:-.12em}
.br-info{grid-area:2/1/3/2;align-self:center;display:flex;flex-direction:column;gap:2.4vh;max-height:100%;padding:3px;overflow:hidden auto;scrollbar-width:none}
.br-head .ag-name{margin-top:.2em}
[data-page="garage"] .ag-name{font-size:min(3.4rem,3.5vw)}
[data-page="tracks"] .ag-name{font-size:min(2.85rem,2.9vw)}
.br-facts{display:grid;grid-template-columns:1fr 1fr;gap:1.9vh 1.4rem}
.br-facts dt{margin-bottom:.25em;font-size:.87rem;font-weight:550;color:var(--ink-dim)}
.br-facts dd{font-size:1.62rem;font-stretch:90%;font-weight:720;line-height:1.05;letter-spacing:-.01em}
.br-facts small{font-size:.56em;font-weight:600;letter-spacing:0;color:var(--ink-dim)}
.br-facts .br-more{margin-top:.4em;font-size:.87rem;font-weight:450;font-stretch:96%;letter-spacing:0;line-height:1.3;color:var(--ink-dim);text-wrap:balance}
.br-note{font-size:.8rem}
.br-note:empty,.br-rows:empty{display:none}
.br-note a{color:inherit;text-underline-offset:.2em;pointer-events:auto}
.br-rows{border-top:1px solid var(--hair)}
.br-set{display:grid;grid-template-columns:minmax(0,1fr) 34px minmax(6.4em,auto) 34px;align-items:center;min-height:max(42px,2.9rem);border-bottom:1px solid var(--hair);font-size:1.1rem;font-weight:550;pointer-events:auto;outline:none}
.br-set b{text-align:center;font-weight:680;white-space:nowrap}
.br-set .arr{height:100%;display:grid;place-items:center;font-size:1.35em;cursor:pointer}
.br-set .arr.off{opacity:.25}
.br-set.fixed .arr{visibility:hidden}
.br-free{grid-area:2/2/3/3}

.br-foot{grid-area:3/1/4/3;display:flex;align-items:flex-end;gap:2vw;padding-top:1.6vh}
.br-strip{flex:1;min-width:0;display:flex;align-items:flex-end;gap:2vw;padding:3px;overflow:auto hidden;scrollbar-width:none;overscroll-behavior:contain;pointer-events:auto}
.br-group{flex:none}
.br-cls{display:block;padding:0 0 .55em .1em;font-size:.87rem;font-weight:600;letter-spacing:.06em;color:var(--ink-dim)}
.br-line{display:flex;gap:4px}
.br-item{display:flex;flex-direction:column;align-items:flex-start;justify-content:flex-end;gap:.5em;min-height:max(44px,3.1rem);padding:.6em 1em;border-top:2px solid rgba(var(--i),.25);background:rgba(var(--n),.56);
  font-size:1.1rem;font-weight:600;white-space:nowrap;transition:background-color .14s,color .14s,border-color .14s}
.br-item:hover{background:rgba(var(--i),.16)}
.br-item[aria-checked="true"]{border-color:var(--glow);background:var(--ink);color:var(--night)}
.br-mark{width:4.1rem;height:2.6rem}
.br-mark .ap-outline{stroke-width:22}
.br-mark .ap-start{display:none}
.br-go{flex:none;min-width:max(130px,13vw);min-height:max(48px,3.4rem);margin-bottom:3px;padding:0 1.6em;background:var(--glow);color:var(--night);font-size:1.28rem;font-style:italic;font-stretch:106%;font-weight:800;letter-spacing:.02em;text-transform:uppercase}
.br-go.now{background:rgba(var(--i),.16);color:var(--ink)}
.br-go:disabled{background:rgba(var(--i),.1);color:var(--ink-dim);cursor:default}
.br-help{grid-area:4/1/5/3;padding-top:1rem}
@media (max-aspect-ratio:6/5){
  .ag-browse{--v:3vh;grid-template:auto minmax(0,1fr) auto auto auto/minmax(0,1fr)}
  .ag[data-screen="browse"] .ag-scrim{background:linear-gradient(0deg,rgba(var(--n),.95) 30%,rgba(var(--n),.55) 52%,transparent 66%)}
  .ag[data-screen="browse"]:has([data-page="tracks"]) .ag-scrim{background:linear-gradient(0deg,rgba(var(--n),.96) 40%,rgba(var(--n),.72))}
  .br-top{grid-area:1/1}
  .br-free{grid-area:2/1}
  .br-info{grid-area:3/1;gap:1.8vh;max-height:none}
  .br-foot{grid-area:4/1;flex-direction:column;align-items:stretch;gap:1.6vh}
  .br-help{grid-area:5/1}
  .br-strip{flex:none;margin:0 calc(-1*var(--pr)) 0 calc(-1*var(--pl));padding-inline:var(--pl) var(--pr)}
  .br-head .ag-name{font-size:min(3.4rem,8.4vw)}
  .br-facts{grid-template-columns:repeat(3,1fr);gap:1.5vh 1em}
  .br-facts .br-more{display:none}
}
@media (max-width:480px){.br-help{display:none}}
@media (max-height:700px) and (min-aspect-ratio:6/5){.br-facts .br-more{display:none} .br-set{min-height:2.6rem}}
@media (max-height:530px) and (min-aspect-ratio:6/5){
  .ag-browse{--v:3vh}
  .br-help,.br-mark{display:none}
  .br-info{gap:.7rem}
  .br-head .ag-name{font-size:2.1rem}
  .br-facts{grid-template-columns:repeat(3,auto);gap:.5rem 1em}
  .br-facts dd{font-size:1.38rem}
  .br-set{min-height:2.6rem;grid-template-columns:minmax(0,1fr) 28px minmax(5.6em,auto) 28px}
}
`;

export { BROWSE_CSS };
