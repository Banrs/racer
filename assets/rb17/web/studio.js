const $ = selector => document.querySelector(selector);
const stage = $('#stage');
const host = $('#orbit-host');
const photo = $('#photo');
const views = [...document.querySelectorAll('.view')];
const keys = views.map(button => button.dataset.view);
const labels = Object.fromEntries(views.map(button => [button.dataset.view, button.lastElementChild.textContent]));
let selected = 'hero';
let mode = 'studio';
let wireframe = false;
let cage = false;
let generation = 0;
let api;
let libraryPromise;
let messageTimer;
let pointerStart;
const motionReduced = matchMedia('(prefers-reduced-motion: reduce)').matches;

function notice(message, persistent = false) {
  clearTimeout(messageTimer);
  $('#status').hidden = !message;
  $('#status').textContent = message;
  if (message && !persistent) messageTimer = setTimeout(() => notice(''), 6000);
}
function updateMode() {
  const orbit = mode === 'orbit';
  for (const [button,active] of [[$('#studio-mode'),!orbit],[$('#orbit-mode'),orbit]]) {
    button.classList.toggle('current',active);
    button.setAttribute('aria-pressed',String(active));
  }
  $('#orbit-actions').hidden = !orbit;
  photo.hidden = orbit;
  if (mode !== 'loading') host.hidden = !orbit;
  $('#hint').textContent = orbit ? 'Drag to orbit · Scroll or pinch to zoom' : 'Drag the model to orbit';
  $('#caption').textContent = orbit ? (cage ? 'Coachwork control cage' : wireframe ? 'Wireframe inspection' : '3D orbit') : labels[selected];
  stage.setAttribute('aria-label',orbit ? 'Interactive RB17 model. Drag to orbit, scroll to zoom.' : 'RB17 studio render. Drag to enter 3D orbit. Left and right arrow keys switch views.');
  $('#cage').setAttribute('aria-pressed',String(cage));
  $('#cage').setAttribute('aria-label',cage ? 'Show the full car' : 'Inspect the coachwork control cage');
  $('#wire').setAttribute('aria-pressed', String(wireframe));
  $('#wire').setAttribute('aria-label',wireframe ? 'Restore surface shading' : 'Show wireframe');
}
function choose(key,bringIntoView = false) {
  if (!keys.includes(key)) return;
  selected = key;
  stage.dataset.view = key;
  photo.src = './assets/cameras/' + key + '.webp';
  photo.alt = '2026 Red Bull RB17 model in studio silver. ' + labels[key] + '.';
  for (const button of views) {
    const active = button.dataset.view === key;
    button.classList.toggle('chosen',active);
    button.setAttribute('aria-pressed',String(active));
    if (active && bringIntoView && innerWidth <= 720) button.scrollIntoView({inline:'nearest',block:'nearest',behavior:motionReduced?'instant':'smooth'});
  }
  if (mode === 'orbit') api.setView(key);
  updateMode();
}
function studioMode() {
  ++generation;
  api?.deactivate();
  mode = 'studio';
  wireframe = false;
  cage = false;
  api?.setCage(false);
  host.hidden = true;
  notice('');
  updateMode();
}
async function startOrbit() {
  if (mode === 'orbit' || mode === 'loading') return;
  const request = ++generation;
  mode = 'loading';
  host.hidden = false;
  notice('Loading the 3D model…',true);
  try {
    libraryPromise ??= import('./assets/orbit.js').catch(error => {libraryPromise=undefined;throw error;});
    await libraryPromise;
    if (request !== generation) return;
    api = window.RB17Orbit;
    const initial = selected;
    await api.activate(host,{view:initial,wireframe});
    if (request !== generation) return;
    if (initial !== selected) api.setView(selected);
    mode = 'orbit';
    notice('');
    updateMode();
    host.querySelector('canvas')?.focus({preventScroll:true});
  } catch (error) {
    if (request !== generation) return;
    studioMode();
    notice('3D could not start on this device. Studio views and model downloads are available.');
  }
}
const originalPhotos = {
  "hero": "https://www.topgear.com/sites/default/files/2025/12/003_0.jpg",
  "profile": "https://www.topgear.com/sites/default/files/2025/12/004_0.jpg",
  "rear": "https://www.topgear.com/sites/default/files/2025/12/006_0.jpg",
  "rearRight": "https://www.topgear.com/sites/default/files/2025/12/007_0.jpg",
  "top": "https://www.topgear.com/sites/default/files/2025/12/005_0.jpg",
  "detail": "https://www.topgear.com/sites/default/files/2025/12/011_0.jpg",
  "front": "https://www.topgear.com/sites/default/files/2025/12/001_0.jpg",
  "raised": "https://www.topgear.com/sites/default/files/2025/12/002_0.jpg",
  "tail": "https://www.topgear.com/sites/default/files/2025/12/009_0.jpg",
  "rearHigh": "https://www.topgear.com/sites/default/files/2025/12/008_0.jpg"
};
const inspector = $('#comparison');
const inspectionPanes = [...inspector.querySelectorAll('.inspection-pane')];
const scaleButtons = [...inspector.querySelectorAll('[data-scale]')];
const cameraInfo = fetch('./assets/camera-info.json').then(r => r.json()).catch(() => null);
const detailRegions = fetch('./assets/material-details/regions.json').then(r => r.json()).catch(() => null);
let scale = 1;
let cursor = [.5, .5];
let plateSize = [0, 0];
let detailRegion;
let pointer;
let shading = 'surface';
let requestedShading = 'shaded';
let materialFrame = 0;
let materialRevision = 0;

function fullPhotograph(key) {
  const directory = document.documentElement.dataset.referencePlates;
  return directory ? directory + key + '.jpg' : originalPhotos[key];
}

function setShading(value) {
  shading = value === 'trace' && !detailRegion ? 'surface' : value;
  ++materialRevision;
  cancelAnimationFrame(materialFrame);
  $('#material-crop').hidden = true;
  $('#material-status').hidden = true;
  const image = $('#compare-model');
  const traced = shading === 'trace';
  const source = $('#compare-source');
  const referenceDirectory = document.documentElement.dataset.referenceCrops || './assets/reference-crops/';
  const reference = traced ? referenceDirectory+selected+'.png' : fullPhotograph(selected);
  source.dataset.fullPlate = String(!traced);
  if (source.getAttribute('src') !== reference) {
    $('#compare-status').hidden = true;
    source.src = reference;
  }
  const folder = shading === 'shaded' ? 'shaded-plates' : 'inspection';
  const path = traced ? './assets/material-details/'+selected+'.png' : './assets/'+folder+'/'+selected+'.jpg';
  if (image.getAttribute('src') !== path) image.src = path;
  image.alt = labels[selected] + (traced ? ', path-traced material detail' : shading === 'shaded' ? ', source-sized shaded model' : ', reconstructed surface under neutral studio light');
  if (traced) {
    const [x,y,w,h] = detailRegion;
    cursor = [(x+w/2)/plateSize[0], (y+h/2)/plateSize[1]];
  }
  for (const mode of ['shaded','surface','trace','materials']) {
    $('#inspection-'+mode).setAttribute('aria-pressed', String(shading === mode));
  }
  inspectionLayout();
}
function materialCrop(x,y,w,h,factor,pane) {
  const canvas = $('#material-crop'), status = $('#material-status');
  const request = ++materialRevision, key = selected;
  const current = () => request === materialRevision && shading === 'materials' && inspector.open;
  cancelAnimationFrame(materialFrame);
  materialFrame = requestAnimationFrame(async () => {
    const left=Math.max(0,x),top=Math.max(0,y);
    const cw=Math.min(w,pane.clientWidth),ch=Math.min(h,pane.clientHeight);
    const dpr=window.devicePixelRatio || 1;
    if (!cw || !ch) return;
    if (canvas.hidden) { status.textContent='Loading model materials…';status.hidden=false; }
    try {
      libraryPromise ??= import('./assets/orbit.js').catch(error => {libraryPromise=undefined;throw error;});
      await libraryPromise;
      if (!current()) return;
      const pw=Math.max(1,Math.round(cw*dpr)),ph=Math.max(1,Math.round(ch*dpr));
      if(canvas.width!==pw) canvas.width=pw;
      if(canvas.height!==ph) canvas.height=ph;
      Object.assign(canvas.style,{left:left+'px',top:top+'px',width:cw+'px',height:ch+'px'});
      await window.RB17Orbit.drawMaterialCrop(canvas,key,{x:(left-x)/factor,y:(top-y)/factor,width:cw/factor,height:ch/factor},current);
      if (current()) { canvas.hidden=false;status.hidden=true; }
    } catch {
      if (!current()) return;
      setShading(detailRegion ? 'trace' : 'surface');
      status.textContent = detailRegion ? 'Showing the path-traced detail. Live materials could not start on this device.' : 'Live materials could not start on this device.';
      status.hidden=false;
    }
  });
}
for (const mode of ['shaded','surface','trace','materials']) {
  $('#inspection-'+mode).addEventListener('click', () => setShading(mode));
}

function inspectionLayout() {
  if (!inspector.open || !plateSize[0]) return;
  const traced = shading === 'trace';
  const [left,top,width,height] = traced ? detailRegion : [0,0,...plateSize];
  const dpr = window.devicePixelRatio || 1;
  const nativePixels = scale === 1 || scale === 2;
  // A common CSS and device pixel boundary also survives layout paint snapping
  // on high-density screens. Fractional display scales can span several CSS pixels.
  const commonStep = nativePixels && [1,2,3,4].find(step => Math.abs(step*dpr-Math.round(step*dpr)) < 1e-6);
  const placementStep = commonStep || 1/dpr;
  const factor = scale === 'fit'
    ? Math.min(...inspectionPanes.flatMap(p => [p.clientWidth / width, p.clientHeight / height]))
    : scale / dpr;
  const w = width * factor, h = height * factor;
  const cx = scale === 'fit' ? .5 : (cursor[0]*plateSize[0]-left)/width;
  const cy = scale === 'fit' ? .5 : (cursor[1]*plateSize[1]-top)/height;
  const offset = (screen,full,centre,origin) => {
    const pos = full <= screen ? (screen-full)/2 : Math.max(screen-full,Math.min(0,screen/2-centre*full));
    // Dialogs and grid columns can start between physical display pixels.
    return Math.round((origin+pos)/placementStep)*placementStep-origin;
  };
  inspectionPanes.forEach(p => {
    const image = p.firstElementChild;
    const original = traced && image.id === 'compare-source' && image.dataset.fullPlate === 'true';
    let bounds = p.getBoundingClientRect();
    const baseX = bounds.left-(parseFloat(p.style.left)||0);
    const baseY = bounds.top-(parseFloat(p.style.top)||0);
    p.style.left = (commonStep ? Math.round(baseX/commonStep)*commonStep-baseX : 0)+'px';
    p.style.top = (commonStep ? Math.round(baseY/commonStep)*commonStep-baseY : 0)+'px';
    bounds = p.getBoundingClientRect();
    const x = offset(p.clientWidth,w,cx,bounds.left+p.clientLeft);
    const y = offset(p.clientHeight,h,cy,bounds.top+p.clientTop);
    // Keep the intrinsic film gate integer-sized. Setting a fractional layout
    // height can displace a row on a Retina screen when a source has odd dimensions.
    image.style.width = (original ? plateSize[0] : width) + 'px';
    image.style.height = (original ? plateSize[1] : height) + 'px';
    // If the native photographic crop is unavailable, clip the full original.
    image.style.clipPath = original ? 'inset(' + [top,plateSize[0]-left-width,plateSize[1]-top-height,left].map(v => v+'px').join(' ') + ')' : '';
    image.style.left = (x-(original ? left*factor : 0))+'px';
    image.style.top = (y-(original ? top*factor : 0))+'px';
    image.style.transformOrigin = '0 0';
    image.style.transform = 'scale('+factor+')';
    if (p === inspectionPanes[0] && shading === 'materials') materialCrop(x,y,w,h,factor,p);
    p.classList.toggle('pannable', scale !== 'fit' && (w>p.clientWidth || h>p.clientHeight));
  });
  inspector.dataset.magnified = String(scale === 2);
  inspector.dataset.nativePixels = String(nativePixels);
  const pixels = size => size.map(n => n.toLocaleString('en-US')).join(' × ');
  $('#inspection-size').textContent = traced
    ? pixels([width,height]) + ' crop · ' + pixels(plateSize) + ' px source'
    : pixels(plateSize) + ' px';
  scaleButtons.forEach(b => b.setAttribute('aria-pressed', String(String(scale) === b.dataset.scale)));
}
function panInspection(dx,dy) {
  if (scale === 'fit' || !plateSize[0]) return;
  const factor = scale / (window.devicePixelRatio || 1);
  const [x,y,w,h] = shading === 'trace' ? detailRegion : [0,0,...plateSize];
  cursor = [Math.max(x, Math.min(x+w, cursor[0]*plateSize[0]-dx/factor))/plateSize[0],
            Math.max(y, Math.min(y+h, cursor[1]*plateSize[1]-dy/factor))/plateSize[1]];
  inspectionLayout();
}
$('#compare-camera').addEventListener('click', async () => {
  if (!inspector.open) inspector.showModal();
  const key = selected;
  const [cameras,details] = await Promise.all([cameraInfo,detailRegions]);
  const info = cameras?.views[key];
  if (key !== selected || !inspector.open) return;
  const model = $('#compare-model'), original = $('#compare-source');
  const modelURL = './assets/inspection/' + key + '.jpg';
  $('#surface-original').href = modelURL;
  $('#native-colour').href = './assets/material-details/' + key + '.png';
  $('#shaded-original').href = './assets/shaded-plates/' + key + '.jpg';
  $('#studio-original').href = './assets/cameras/' + key + '.webp';
  original.alt = labels[key] + ', photographed for Top Gear';
  $('#compare-status').hidden = true;
  $('#source-original').href = originalPhotos[key];
  $('#sidepod-daylight').hidden = key !== 'detail';
  plateSize = info?.originalPixels || [0,0];
  detailRegion = info && details?.regions?.[key];
  $('#inspection-trace').disabled = !detailRegion;
  cursor = [...(info?.inspectionCentre || [.5,.5])]; scale = 1;
  model.onload = () => {
    if (!plateSize[0] && model.naturalWidth) plateSize = [model.naturalWidth, model.naturalHeight];
    inspectionLayout();
  };
  setShading(requestedShading);
  requestedShading = 'shaded';
});
$('#compare-source').addEventListener('error', event => {
  const source = event.currentTarget;
  if (!inspector.open || !source.hasAttribute('src')) return;
  if (shading === 'trace' && source.dataset.fullPlate === 'false') {
    source.dataset.fullPlate = 'true';
    source.src = fullPhotograph(selected);
    inspectionLayout();
  } else if (source.getAttribute('src') !== originalPhotos[selected]) {
    source.src = originalPhotos[selected];
    inspectionLayout();
  } else {
    $('#compare-status').hidden = false;
  }
});
scaleButtons.forEach(b => b.addEventListener('click', () => {
  scale = b.dataset.scale === 'fit' ? 'fit' : Number(b.dataset.scale);
  inspectionLayout();
}));
inspectionPanes.forEach(p => {
  p.addEventListener('pointerdown', e => {
    if (scale === 'fit' || e.button !== 0) return;
    pointer = [e.pointerId,e.clientX,e.clientY];
    p.setPointerCapture(e.pointerId);
  });
  p.addEventListener('pointermove', e => {
    if (!pointer || pointer[0] !== e.pointerId) return;
    panInspection(e.clientX-pointer[1],e.clientY-pointer[2]);pointer = [e.pointerId,e.clientX,e.clientY];
  });
  p.addEventListener('lostpointercapture', () => {pointer=undefined;});
  p.addEventListener('keydown', e => {
    const movement = {ArrowLeft:[100,0],ArrowRight:[-100,0],ArrowUp:[0,100],ArrowDown:[0,-100]}[e.key];
    if (movement) {e.preventDefault();panInspection(...movement);}
  });
});
new ResizeObserver(inspectionLayout).observe(inspector);
inspector.addEventListener('close', () => {
  ++materialRevision;cancelAnimationFrame(materialFrame);
  $('#material-crop').hidden = true;
  pointer=undefined;
  for (const p of inspectionPanes) p.firstElementChild.removeAttribute('src');
});
views.forEach(button => button.addEventListener('click', () => choose(button.dataset.view)));
$('#studio-mode').addEventListener('click',studioMode);
$('#orbit-mode').addEventListener('click',startOrbit);
$('#wire').addEventListener('click', () => {
  cage=false;
  api?.setCage(false);
  wireframe=!wireframe;
  api?.setWireframe(wireframe);
  updateMode();
});
$('#cage').addEventListener('click', async () => {
  const request=generation;
  cage=!cage;
  wireframe=false;
  api?.setWireframe(false);
  updateMode();
  try {
    await api?.setCage(cage);
  } catch {
    if (request!==generation || !cage) return;
    cage=false;
    updateMode();
    notice('The control cage could not load. The full car is available.');
  }
});
$('#minus').addEventListener('click',()=>api?.zoom(1/1.2));
$('#plus').addEventListener('click',()=>api?.zoom(1.2));
$('#reset').addEventListener('click',()=>api?.reset());
stage.addEventListener('rb17-orbit-error',() => {
  if (mode === 'studio') return;
  studioMode();notice('The graphics context was interrupted. The studio view has been restored.');
});
photo.addEventListener('pointerdown', e => {
  if (e.button !== 0 || mode !== 'studio') return;
  pointerStart = [e.clientX,e.clientY,e.pointerId];
});
photo.addEventListener('pointermove',e => {
  if (!pointerStart || e.pointerId !== pointerStart[2] || mode !== 'studio') return;
  const dx=e.clientX-pointerStart[0],dy=e.clientY-pointerStart[1];
  if (Math.abs(dx)>12 && Math.abs(dx)>Math.abs(dy)) {pointerStart=undefined;startOrbit();}
});
window.addEventListener('pointerup',()=>{pointerStart=undefined;});
window.addEventListener('pointercancel',()=>{pointerStart=undefined;});
stage.addEventListener('keydown',e=>{
  if (mode !== 'studio' || e.target.closest('button')) return;
  const step=e.key==='ArrowLeft'?-1:e.key==='ArrowRight'?1:0;
  if (step) {e.preventDefault();choose(keys[(keys.indexOf(selected)+step+keys.length)%keys.length],true);}
  if (e.key==='Enter') {e.preventDefault();startOrbit();}
});

function updateExpand() {
  const full=Boolean(document.fullscreenElement)||stage.classList.contains('expanded');
  $('#fullscreen').setAttribute('aria-label',full?'Exit expanded viewer':'Expand viewer');
  $('#fullscreen').title=full?'Exit expanded viewer':'Expand viewer';
}
$('#fullscreen').addEventListener('click',async()=>{
  if (document.fullscreenElement) {
    await document.exitFullscreen();
  } else if (stage.classList.contains('expanded')) {
    stage.classList.remove('expanded');document.body.classList.remove('no-scroll');
  } else {
    try {
      if (!stage.requestFullscreen) throw Error();
      await stage.requestFullscreen();
    } catch {
      stage.classList.add('expanded');document.body.classList.add('no-scroll');
    }
  }
  updateExpand();
});
document.addEventListener('fullscreenchange',updateExpand);
document.addEventListener('keydown',e=>{
  if (e.key==='Escape' && stage.classList.contains('expanded')) {
    stage.classList.remove('expanded');document.body.classList.remove('no-scroll');updateExpand();
  }
});
for (const trigger of document.querySelectorAll('[data-dialog]')) {
  const dialog=document.getElementById(trigger.dataset.dialog);
  trigger.addEventListener('click',()=>{if(!dialog.open)dialog.showModal();});
  dialog.querySelector('.close').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',e=>{
    if(e.target!==dialog)return;
    const r=dialog.getBoundingClientRect();
    if(e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom)dialog.close();
  });
}
fetch('./assets/model-report.json').then(r=>r.ok?r.json():null).then(report=>{
  if(!report)return;
  const n=new Intl.NumberFormat('en-US');
  $('#triangles').textContent=n.format(report.triangles);
  $('#vertices').textContent=n.format(report.vertices);
}).catch(()=>{});
const requestedView = new URLSearchParams(location.search);
if (keys.includes(requestedView.get('view'))) choose(requestedView.get('view'));
else updateMode();
if (['1','shaded','detail'].includes(requestedView.get('inspect'))) {
  requestedShading = requestedView.get('inspect') === 'detail' ? 'trace' : requestedView.get('inspect') === '1' ? 'surface' : 'shaded';
  $('#compare-camera').click();
}
