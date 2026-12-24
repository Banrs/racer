// The garage and the track selector (browse.js): the picture fills the screen, the words stand at its left and the
// strip of choices along its foot; upright, the picture takes the top and everything else stands under it.
const BROWSE_CSS = /* css */`
.ag-browse{--edge:5vw;--v:5vh;display:grid;color:var(--paper);overflow:hidden;isolation:isolate;
  grid-template:auto minmax(0,1fr) auto auto/minmax(0,clamp(270px,27vw,620px)) minmax(0,1fr);column-gap:3vw;
  padding:max(var(--pt),var(--v)) max(var(--pr),var(--edge)) max(var(--pb),calc(var(--v)*.7)) max(var(--pl),var(--edge))}
.ag[data-screen="browse"] .ag-scrim{opacity:1;background:
  linear-gradient(90deg,rgba(4,8,14,.8),rgba(4,8,14,.68) 14%,rgba(4,8,14,.42) 28%,rgba(4,8,14,.16) 40%,transparent 54%),
  linear-gradient(0deg,rgba(4,8,14,.84),rgba(4,8,14,.56) 14%,rgba(4,8,14,.18) 26%,transparent 38%)}
.br-wipe{position:absolute;inset:0 -15%;z-index:-1;pointer-events:none;background:linear-gradient(90deg,transparent,#020306 22%,#020306 78%,transparent)}
.br-relief{position:absolute;inset:0;width:100%;height:100%}
.ag[data-screen="browse"]:has([data-page="tracks"]) .ag-scrim{background:linear-gradient(90deg,rgba(4,8,14,.9),rgba(4,8,14,.78) 30%,rgba(4,8,14,.66)),linear-gradient(0deg,rgba(4,8,14,.7),transparent 40%)}
.br-top,.br-info,.br-foot,.br-help{transition:opacity .3s ease}
.ag-browse.gone :is(.br-top,.br-info,.br-foot,.br-help){opacity:0}
.br-rows{display:flex;flex-direction:column;border-top:1px solid #edf3ff28}
.br-set{display:grid;grid-template-columns:minmax(0,1fr) 34px minmax(6.4em,auto) 34px;align-items:center;min-height:max(42px,5.2vh);border-bottom:1px solid #edf3ff28;pointer-events:auto;outline:none;
  font-size:clamp(14px,1.95vmin,32px);font-weight:560}
.br-set b{text-align:center;font-weight:680;white-space:nowrap}
.br-set .arr{height:100%;display:grid;place-items:center;font-size:1.35em;cursor:pointer}
.br-set .arr.off{opacity:.25}
.br-set.fixed .arr{visibility:hidden}
.br-mark{display:block;width:clamp(44px,7.4vmin,104px);height:clamp(28px,4.6vmin,66px)}
.br-mark svg{display:block;width:100%;height:100%;overflow:visible}
.br-mark .ap-outline{stroke:currentColor;stroke-width:22}
.br-mark .ap-start{display:none}
.br-stage{position:absolute;inset:0;z-index:-1}
.ag-browse.on .br-stage.hand{pointer-events:auto;touch-action:none;cursor:grab}
.br-stage.held{cursor:grabbing!important}
.br-top,.br-info,.br-foot{pointer-events:none;min-width:0}
.br-top{grid-area:1/1/2/3;display:flex;align-items:center;gap:1.1em}
.br-top h1{margin:0;font-size:var(--note);font-weight:600;letter-spacing:.2em;text-transform:uppercase;color:var(--sub)}
.ag-browse button{font:inherit;color:inherit;background:none;border:0;margin:0;padding:0;cursor:pointer;pointer-events:auto;outline:none;touch-action:manipulation}
.ag-browse :is(button,.br-set):focus-visible{box-shadow:0 0 0 2px var(--accent)}
.br-back{display:flex;align-items:center;gap:.4em;min-height:44px;padding:0 .9em 0 .2em!important;font-size:clamp(15px,2.1vmin,34px)!important;font-weight:600!important}
.br-back i{font-size:1.5em;line-height:.8;margin-top:-.12em}
.br-info{grid-area:2/1/3/2;align-self:center;display:flex;flex-direction:column;gap:clamp(12px,2.6vh,44px);max-height:100%;overflow:hidden auto;scrollbar-width:none;padding:3px}
.br-kick{margin:0 0 .5em;font-size:var(--key);font-weight:650;letter-spacing:.2em;text-transform:uppercase;color:var(--accent)}
.br-head h2{margin:0;font-size:clamp(28px,min(3.5vw,6.6vh),92px);font-style:italic;font-stretch:88%;font-weight:840;letter-spacing:-.03em;line-height:.98;text-transform:uppercase;text-wrap:balance}
[data-page="tracks"] .br-head h2{font-size:clamp(25px,min(2.9vw,5.6vh),78px)}
.br-facts{margin:0;display:grid;grid-template-columns:1fr 1fr;gap:clamp(10px,2.1vh,34px) 1.4em}
.br-facts dt{font-size:var(--key);font-weight:550;color:var(--sub);margin-bottom:.25em}
.br-facts dd{margin:0;font-size:clamp(20px,2.9vmin,50px);font-stretch:90%;font-weight:720;line-height:1.05;letter-spacing:-.01em}
.br-facts small{font-size:.56em;font-weight:600;letter-spacing:0;color:var(--sub)}
.br-facts .br-more{margin-top:.4em;font-size:var(--key);font-weight:450;font-stretch:96%;letter-spacing:0;line-height:1.3;color:var(--sub);text-wrap:balance}
.br-note{margin:0;font-size:max(11px,calc(var(--key)*.9));line-height:1.45;color:var(--sub);opacity:.85}
.br-note:empty,.br-rows:empty{display:none}
.br-note a{color:inherit;text-underline-offset:.2em;pointer-events:auto}
.br-free{grid-area:2/2/3/3;pointer-events:none}
.br-foot{grid-area:3/1/4/3;display:flex;align-items:flex-end;gap:2vw;padding-top:1.6vh}
.br-strip{flex:1;min-width:0;display:flex;align-items:flex-end;gap:clamp(16px,2vw,46px);overflow:auto hidden;scrollbar-width:none;pointer-events:auto;overscroll-behavior:contain;padding:3px}
.br-group{flex:none}
.br-cls{display:block;padding:0 0 .55em .1em;font-size:var(--key);font-weight:600;letter-spacing:.06em;color:var(--sub)}
.br-line{display:flex;gap:4px}
.ag-browse .br-item{display:flex;flex-direction:column;align-items:flex-start;justify-content:flex-end;gap:.5em;min-height:max(44px,5.6vh);padding:.6em 1em;border-top:2px solid #edf3ff40;background:rgba(12,18,28,.5);
  font-size:clamp(14px,1.95vmin,32px);font-weight:600;white-space:nowrap;color:#dfe4ea;transition:background-color .14s,color .14s,border-color .14s}
.ag-browse .br-item:hover{background:rgba(40,50,66,.66)}
.ag-browse .br-item[aria-checked="true"]{border-color:var(--accent);background:rgba(243,239,232,.95);color:#100e0d}
.ag-browse .br-go{flex:none;min-width:clamp(130px,13vw,300px);min-height:max(48px,6.2vh);padding:0 1.6em;background:var(--accent);color:#100e0d;
  font-size:clamp(16px,2.3vmin,40px);font-style:italic;font-stretch:106%;font-weight:800;letter-spacing:.02em;text-transform:uppercase;margin-bottom:3px}
.ag-browse .br-go.now{background:rgba(243,239,232,.16);color:var(--paper)}
.ag-browse .br-go:disabled{background:rgba(243,239,232,.1);color:var(--sub);cursor:default}
.br-help{grid-area:4/1/5/3;padding-top:1.8vh}
@media (max-aspect-ratio:6/5){
  .ag-browse{--v:3vh;grid-template:auto minmax(0,1fr) auto auto auto/minmax(0,1fr);row-gap:0}
  .ag[data-screen="browse"] .ag-scrim{background:linear-gradient(0deg,rgba(4,8,14,.95) 30%,rgba(4,8,14,.55) 52%,transparent 66%)}
  .br-top{grid-area:1/1}
  .br-free{grid-area:2/1}
  .br-info{grid-area:3/1;gap:clamp(10px,1.8vh,30px);max-height:none}
  .br-foot{grid-area:4/1;flex-direction:column;align-items:stretch;gap:1.6vh}
  .br-strip{flex:none;margin:0 calc(-1*max(var(--pr),var(--edge))) 0 calc(-1*max(var(--pl),var(--edge)));padding-inline:max(var(--pl),var(--edge)) max(var(--pr),var(--edge))}
  .br-facts{grid-template-columns:repeat(3,1fr);gap:1.5vh 1em}
  .br-facts .br-more{display:none}
  .ag[data-screen="browse"]:has([data-page="tracks"]) .ag-scrim{background:linear-gradient(0deg,rgba(4,8,14,.96) 40%,rgba(4,8,14,.72))}
  .br-head h2{font-size:clamp(26px,min(8.4vw,5vh),72px)}
  .br-help{grid-area:5/1}
}
@media (max-width:480px){.br-help{display:none}}
@media (max-height:700px) and (min-aspect-ratio:6/5){
  [data-page="tracks"] .br-facts .br-more{display:none}
}
@media (max-height:600px) and (min-aspect-ratio:6/5){
  .br-facts .br-more{display:none}
}
@media (max-height:530px) and (min-aspect-ratio:6/5){
  .ag-browse{--v:3vh;--edge:4vw}
  .br-help{display:none}
  .br-info{gap:8px}
  .br-facts{gap:6px 1em;grid-template-columns:repeat(3,auto)}
  .br-facts dd{font-size:16px}
  .br-facts dt{font-size:10px;margin-bottom:.1em}
  .br-note{font-size:10px}
  .br-head h2{font-size:24px}
  .br-foot{padding-top:6px}
  .br-set{min-height:30px;font-size:13px;grid-template-columns:minmax(0,1fr) 28px minmax(5.6em,auto) 28px}
  .ag-browse .br-item{padding:.6em .7em}
  .br-mark{display:none}
}
`;

export { BROWSE_CSS };
