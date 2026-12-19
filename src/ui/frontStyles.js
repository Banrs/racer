// The live demo stays visible behind the title. Geometry is shared by all
// focus states. Changing selection only paints text and the two timing slashes.
const FRONT_CSS = /* css */`
.ag-title,.ag-boot{
  --edge:5vw;--v:5.6vh;--accent:#ff8655;--paper:#f9f8f5;--sub:#c2c9d4;
  --note:clamp(13px,1.8vmin,27px);--key:clamp(11px,1.55vmin,23px);
  display:grid;grid-template-rows:auto minmax(0,1fr) auto;grid-template-columns:minmax(0,1fr);
  padding:max(var(--pt),var(--v)) max(var(--pr),var(--edge)) max(var(--pb),var(--v)) max(var(--pl),var(--edge));
  overflow:hidden;color:var(--paper);isolation:isolate}
.ag[data-screen="title"] .ag-scrim{opacity:1;background:
  linear-gradient(90deg,rgba(4,8,16,.9),rgba(4,9,16,.72) 23%,rgba(3,8,13,.25) 51%,transparent 74%),
  linear-gradient(0deg,rgba(4,8,15,.88),transparent 31%,transparent 76%,rgba(4,8,15,.38))}
.ag[data-screen="boot"] .ag-title{transition:none}
.ag-title:has(.ag-menu:not([data-page="main"]))::before{content:"";position:absolute;inset:0;z-index:-1;
  background:linear-gradient(90deg,rgba(4,9,16,.76),rgba(4,9,16,.62) 36%,transparent 69%)}
.ap-content{min-height:0;min-width:0;max-width:100%;width:clamp(435px,42vw,80vh);
  display:flex;flex-direction:column;justify-content:center;gap:clamp(10px,2.1vh,36px)}
.ap-content .ag-menu{padding-right:2px;scrollbar-color:rgba(224,228,234,.47) transparent;overflow-x:hidden;touch-action:pan-y}
.ap-content .ag-hint{font-size:var(--note);font-weight:460;line-height:1.32;min-height:2.64em;
  letter-spacing:.012em;color:var(--sub);text-shadow:0 1px 5px #03070e}
.ap-content .ag-row{transition:background-color .12s,color .12s;box-shadow:none;background:none;border-color:#edf3ff28;
  color:var(--paper);text-shadow:none;min-height:clamp(41px,6.35vh,112px);padding:0 .85em;gap:.68em;
  font-size:clamp(15px,2.12vmin,36px);font-weight:550;letter-spacing:0}
.ap-content .ag-row::before{display:none}
.ap-content .ag-row.primary{font-size:clamp(16px,2.42vmin,42px);font-weight:810;letter-spacing:.03em;
  font-style:italic;font-stretch:108%;color:var(--accent);border-color:var(--accent)}
.ap-content .ag-row.back{color:var(--sub);border:none}
.ap-content .ag-row .go{font-size:1.45em;color:inherit;line-height:1}
.ap-content .ag-row.primary .go{font-size:1.15em}
.ap-content .ag-row .sum,.ap-content .ag-row .val.ro{color:var(--sub);font-weight:470;font-size:.9em;letter-spacing:0}
.ap-content .ag-row.sub .lab{flex:1;flex-direction:row;align-items:baseline;justify-content:space-between;gap:1em}
.ap-content [data-page]:not([data-page="main"]) .ag-row .lab{white-space:normal;overflow-wrap:anywhere}
.ap-content .ag-row .sl{width:min(11vw,calc(var(--u)*5))}
.ap-content .ag-row .step{background:none;border:none;min-width:clamp(175px,24vmin,390px)}
.ap-content .ag-row .val{font-stretch:96%;font-weight:620;letter-spacing:.005em;min-width:0}
.ap-content .ag-row .arr{color:inherit;padding:.46em .58em;font-size:1.23em;opacity:.8}
.ap-content .ag-row .arr.off{opacity:.27}
.ap-content .ag-row .arr:hover{background:#080f1b1c}
.ap-content .ag-row.focus{background:var(--accent);color:#100e0d;border-color:transparent}
.ap-content .ag-row.focus :is(.go,.val.ro,.sum){color:inherit}
.ap-content .ag-row.focus .sl{background:#0003}
.ap-content .ag-row.focus .sl i{background:currentColor}
.ap-content .ag-mhead{font-size:clamp(26px,4.5vmin,80px);color:var(--paper);line-height:1;
  letter-spacing:-.03em;font-weight:830;font-stretch:102%;font-style:italic;margin:0 0 .5em}
.ap-content .ag-mhead::after{display:none}
.ap-content :is(.ag-keys,.ag-card,.ag-model-credits,.ag-lobby){font-size:var(--note);line-height:1.4}
.ag-model-credits{flex:none;user-select:text;-webkit-user-select:text;overflow-wrap:anywhere;line-height:1.5}
.ag-model-credits h3{margin:.75em 0 0;color:var(--glow-hot);font-size:.87em}
.ag-model-credits .credit-model span{font-size:.95em;opacity:.9;color:var(--sub,#c2c9d4)}
.ag-model-credits .credit-model a{justify-self:start;font-weight:650}
.ag-model-credits a:is(:focus-visible,:hover){color:var(--glow-hot)}
.ap-content .ag-menu:has(.ag-model-credits,.ag-keys) .ag-row.back{margin-bottom:.4em}

/* Race modes are type on the world. The second line of actions uses a smaller
   scale and shares a row. Keep every hit target still when switching modes. */
.ap-content:has([data-page="main"]){width:min(100%,77vh);gap:clamp(12px,2.65vh,42px)}
.ap-content [data-page="main"]{display:grid;grid-template-columns:max-content minmax(0,1fr);align-content:start;
  column-gap:clamp(20px,4.6vmin,94px);padding:0}
.ap-content [data-page="main"] .ag-row{border:none;color:#dadfe5;background:none;padding:0;justify-content:flex-start;
  min-height:0;text-shadow:0 2px 12px #01060e70;transition:color .12s}
.ap-content [data-page="main"] .ag-row:not(.quick){grid-column:1/-1;font-stretch:91%;font-weight:820;
  font-size:clamp(30px,min(6.7vh,5.2vw),120px);line-height:1.19;letter-spacing:-.035em;font-style:italic;text-transform:uppercase}
.ap-content [data-page="main"] .ag-row .lab{padding:.025em .16em .025em 0;display:block;line-height:inherit;flex:none}
.ap-content [data-page="main"] .ag-row :is(.sum,.go){display:none}
.ap-content [data-page="main"] .ag-row.focus{color:var(--accent)}
.ap-content [data-page="main"] .ag-row:not(.quick)::after{content:"";position:absolute;top:20%;bottom:20%;
  right:.18em;width:.54em;transform:skewX(-23deg);background:linear-gradient(90deg,currentColor 0 37%,transparent 37% 56%,currentColor 56%);
  opacity:0;transition:opacity .12s}
.ap-content [data-page="main"] .ag-row:not(.quick){width:max-content;max-width:100%;padding-right:1em}
.ap-content [data-page="main"] .ag-row.focus::after{opacity:1}
.ap-content [data-page="main"] .ag-row.quick{margin-top:clamp(13px,3.5vh,64px);gap:.54em;min-height:max(39px,4.8vh);
  font-size:clamp(16px,2.44vmin,44px);letter-spacing:.006em;font-weight:620;width:max-content}
.ap-content .quick svg{width:1.18em;fill:none;stroke:currentColor;stroke-width:1.72;stroke-linejoin:round;stroke-linecap:round}
.ap-content [data-page="main"] .ag-row.quick.focus .lab{text-decoration:underline;text-underline-offset:.3em;text-decoration-thickness:.1em}
.ap-help{display:flex;align-items:center;gap:1.75em;min-height:1.95em;font-size:var(--key);font-weight:550;color:#e4e8ee}
.ap-help span{display:flex;align-items:center}
.ap-help kbd{display:inline-flex;align-items:center;justify-content:center;min-width:1.85em;height:1.85em;
  padding:0 .45em;border:1px solid #dae7f57d;border-radius:.24em;color:#f6f8fc;font:inherit;margin-right:.25em}
.ap-help kbd:last-child{margin-right:.6em}
.ag-title:has([data-page="main"]) .ap-back,.ag-title:not(:has(.step)) .ap-adjust{display:none}
.ap-course{position:absolute;right:max(var(--edge),var(--pr));bottom:max(var(--v),var(--pb));display:flex;
  align-items:center;gap:2.3vmin;text-align:right;color:#e0e7ee;text-shadow:0 1px 6px #000}
.ap-course b{display:block;color:var(--paper);font-size:clamp(18px,2.8vmin,53px);font-stretch:105%;
  font-style:italic;font-weight:760;letter-spacing:-.02em;margin-bottom:.25em}
.ap-course span{display:block;font-size:var(--key);font-weight:510;letter-spacing:.04em;line-height:1.52;white-space:pre}
.ap-plan{width:clamp(72px,12.5vmin,220px);height:clamp(60px,10.7vmin,200px)}
.ap-plan svg,.bt-plan svg{width:100%;height:100%;display:block;overflow:visible;filter:drop-shadow(0 2px 6px #0006)}
.ap-outline{stroke:var(--paper);stroke-width:14}
.ap-start{fill:var(--accent);stroke:#110e12;stroke-width:6}

/* Progress along the course and in the lower rule is the same measured
   loading milestone. The only free-running motion is the small activity glint. */
.ag-boot{background:#080d18;transition:opacity .38s,visibility 0s .38s}
.ag-boot.on{transition:none}
.bt-sky{position:absolute;inset:0;z-index:-1;overflow:hidden;background:
  radial-gradient(ellipse 48% 32% at 58% 57%,#ffe9b6 0%,#fa8555 14%,#b14847 32%,transparent 80%),
  linear-gradient(#090e1a,#1d2d46 24%,#825067 52%,#0c1220 75%)}
.bt-sky::after{content:"";position:absolute;inset:0;background:
  linear-gradient(90deg,#040813a8,transparent 53%,#0e11224a),linear-gradient(0deg,#050914 0%,transparent 45%,transparent 70%,#08122240)}
.bt-sky canvas{position:absolute;inset:0;width:100%;height:100%}
.bt-course{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:5vw;align-items:center;min-height:0}
.bt-copy{display:flex;flex-direction:column;min-width:0;gap:clamp(10px,2.15vh,38px)}
.bt-label,.bt-stats,.bt-row{font-size:var(--note);font-weight:610;line-height:1.3;letter-spacing:.125em;text-transform:uppercase}
.bt-label{color:#ffb08a;display:flex;align-items:center;gap:1em;letter-spacing:.23em;font-size:var(--key)}
.bt-label::before{content:"";height:2px;width:3em;background:var(--accent)}
.bt-copy h1{font-size:clamp(25px,min(5.25vw,9.5vh),200px);font-style:italic;font-stretch:84%;font-weight:860;
  letter-spacing:-.035em;line-height:.97;text-transform:uppercase;margin:0;text-wrap:balance;color:var(--paper)}
.bt-stats{white-space:pre;min-height:1.3em;color:#fff2e7;font-size:var(--key)}
.bt-plan{height:min(51vh,38vw);min-width:0}
.bt-plan svg{filter:drop-shadow(0 2px 6px #03051380)}
.bt-plan .ap-outline{stroke-width:5;stroke:#fffcf3aa}
.bt-plan .ap-start{stroke:#fff8ee;stroke-width:3}
.bt-split{fill:#fff;stroke:#291b1c;stroke-width:2}
.bt-trace{stroke:#ff8556;stroke-width:7;stroke-linecap:round;stroke-dasharray:1;stroke-dashoffset:calc(1 - var(--loaded));transition:stroke-dashoffset .3s ease-out}
.bt-row{display:flex;justify-content:space-between;align-items:baseline;gap:.5em;letter-spacing:.04em;font-weight:500;text-transform:none}
.bt-row b{font-weight:720;font-size:1.45em;font-style:italic;letter-spacing:.005em}
.bt-bar{height:clamp(3px,.38vh,7px);background:#e8edff30;overflow:hidden;position:relative;margin-top:1em}
.bt-bar i{position:absolute;inset:0;background:var(--accent);transform-origin:left center;transform:scaleX(0);transition:transform .28s ease-out}
.ag-boot.on .bt-bar i::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent 70%,#ffe5b9,transparent);
  animation:apglint 1.6s ease-in-out infinite}
@keyframes apglint{from{transform:translateX(-100%)}to{transform:translateX(35%)}}
@media (max-width:960px){
  .ap-course{gap:1.5vmin}
  .ap-help{gap:1em}
  .ag-title:not(:has([data-page="main"])) .ap-plan{display:none}
}
@media (max-aspect-ratio:6/5),(max-width:760px){
  .ag-title{--v:4.6vh}
  .ag[data-screen="title"] .ag-scrim{background:linear-gradient(0deg,#030713f5,#050b17ac 48%,#050b173d 88%,#030713aa)}
  .ag-title:has(.ag-menu:not([data-page="main"]))::before{background:#030a15a8}
  .ap-content{width:100%;max-width:620px;justify-self:center}
  .ap-content:has([data-page="main"]){width:100%;justify-content:flex-end;padding-bottom:3vh}
  .ap-content [data-page="main"] .ag-row:not(.quick){font-size:clamp(25px,min(6.3vh,10.4vw),75px)}
  .ap-course{right:auto;left:max(var(--pl),var(--edge));gap:3vw;flex-direction:row-reverse;text-align:left}
  .ag-title:not(:has([data-page="main"])) .ap-course,.ag-title:has([data-page="main"]) .ap-help{display:none}
  .ag-title:has([data-page="main"]){grid-template-rows:auto minmax(0,1fr) max(65px,12vmin)}
  .ap-content .ag-row .step{min-width:0}
  .ap-content .ag-row .val em{min-width:4.1em}
  .ap-content .ag-row .sl{width:14vw}
  .ap-content .ag-row .arr{padding:.5em .58em}
  .ap-content .ag-keys{font-size:max(10px,1.45vmin);column-gap:.5em;padding-inline:0}
  .bt-course{grid-template-columns:1fr;align-content:center;justify-items:center;gap:5vh}
  .bt-copy{width:100%;gap:1.4vh}
  .bt-copy h1{font-size:clamp(23px,min(10.4vw,8.4vh),88px)}
  .bt-plan{width:94%;height:min(51vw,31vh)}
}
@media (max-width:480px){
  .ag-title,.ag-boot{--v:4vh}
  .ap-content .ag-row{padding:0 .44em;gap:.3em;font-size:14px;min-height:max(42px,6.1vh)}
  .ap-content .ag-row .val{font-stretch:84%}
  .ap-content .ag-row .arr{padding:.45em .53em}
  .ap-content .ag-row .lab{white-space:normal;overflow-wrap:anywhere}
  .ap-content .ag-row.sub .lab{flex-direction:column;gap:.1em}
  .ap-content .ag-row.sub .sum:empty{display:none}
  .ap-content .ag-row .sum{font-size:.88em}
  .ap-content .ag-row .val.ro{white-space:normal;text-align:right}
  .ap-content .ag-row .sl{width:9vw}
  .ap-content .ag-mhead{margin-bottom:.35em}
  .ap-content .ag-keys{grid-template-columns:1fr 1.35fr .78fr}
  .ap-plan{width:17vw;height:15vw}
  .ap-course b{font-size:4.7vw}
  .ap-course span{font-size:clamp(10px,2.65vw,13px);letter-spacing:.01em}
  .ap-help span:first-child{display:none}
  .ap-help{justify-content:space-between}
}
@media (max-height:530px) and (min-aspect-ratio:6/5){
  .ag-title,.ag-boot{--v:4vh;--edge:4vw;--note:12px}
  .ag-title:has(.ag-menu:not([data-page="main"])){grid-template-columns:minmax(0,1fr) minmax(0,54%);gap:2vw}
  .ag-title:not(:has([data-page="main"])) .ap-content{display:contents}
  .ag-title:not(:has([data-page="main"])) .ag-menu{grid-column:2;grid-row:1/-1;align-self:center;max-height:100%}
  .ag-title:not(:has([data-page="main"])) .ag-hint{grid-column:1;grid-row:2;align-self:end}
  .ag-title:not(:has([data-page="main"])) .ap-course,.ap-help span:first-child{display:none}
  .ag-title:has(.ag-menu:not([data-page="main"]))::before{background:#030815a6}
  .ap-help{flex-wrap:wrap;font-size:10px}
  .ap-content{gap:1.4vh}
  .ap-content .ag-row{min-height:36px;font-size:14px;padding-inline:.5em}
  .ap-content .ag-row .step{min-width:0}
  .ap-content .ag-row .val{font-stretch:85%}
  .ap-content .ag-row .arr{padding:.45em .5em}
  .ap-content .ag-mhead{font-size:22px;margin-bottom:.35em}
  .ap-content [data-page="main"] .ag-row:not(.quick){font-size:min(7.8vh,4.8vw)}
  .ap-content [data-page="main"] .ag-row.quick{margin-top:2vh}
  .ap-content:has([data-page="main"]){gap:1vh}
  .ap-course{right:max(var(--edge),var(--pr));left:auto;text-align:right;flex-direction:row}
  .ap-course .ap-plan{display:none}
  .ap-course b{font-size:16px}
  .ap-course span{font-size:10px}
  .bt-course{grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-content:center;justify-items:normal}
  .bt-plan{height:48vh}
  .bt-copy h1{font-size:min(5.25vw,9.5vh)}
}
@media (pointer:coarse){
  .ap-help{visibility:hidden;height:0;min-height:0}
}
`;

export { FRONT_CSS };
