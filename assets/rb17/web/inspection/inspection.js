import { RB17Orbit } from './native-orbit.js';

const get = id => document.getElementById(id);
const data = await fetch('review/frames.json').then(response => response.json());
const views = data.views, menu = get('view'), photo = get('photo'), model = get('model');
const photoContext = photo.getContext('2d', { alpha: false, willReadFrequently: true });
const params = new URLSearchParams(location.search);
let key = Object.hasOwn(views, params.get('view')) ? params.get('view') : 'hero';
let zoom = ['1','2','fit'].includes(params.get('scale')) ? params.get('scale') : 'fit';
let cursor, source, sequence = 0, request = 0, dragging, orbiting = false, scheduled;
const n = x => x.toLocaleString('en-US');
for (const [id, frame] of Object.entries(views)) menu.add(new Option(frame.name,id));
get('budget').textContent = n(data.triangles)+' triangles · '+n(data.vertices)+' uploaded vertices · 3.150 m wheelbase · 18-inch slick configuration';

function size(canvas) {
  const box = canvas.parentElement.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  const x = Math.round(box.left*d), y = Math.round(box.top*d);
  const w = Math.max(1,Math.round(box.right*d)-x), h = Math.max(1,Math.round(box.bottom*d)-y);
  Object.assign(canvas.style, {left:(x/d-box.left)+'px',top:(y/d-box.top)+'px',width:w/d+'px',height:h/d+'px'});
  if (canvas.width!==w) canvas.width=w;
  if (canvas.height!==h) canvas.height=h;
  return [w,h];
}
function windowOnFilm(canvas) {
  const [w,h] = size(canvas), [fw,fh] = views[key].pixels;
  const scale = zoom==='fit' ? Math.min(w/fw,h/fh) : Number(zoom);
  const width = w/scale, height = h/scale;
  function origin(centre, extent, film) {
    if (extent>=film) return (film-extent)/2;
    const left = Math.max(0,Math.min(film-extent,centre*film-extent/2));
    return zoom==='fit' ? left : Math.round(left);
  }
  return {x:origin(cursor[0],width,fw),y:origin(cursor[1],height,fh),width,height,scale};
}
function refresh() {
  const id = ++request;
  cancelAnimationFrame(scheduled);
  scheduled = requestAnimationFrame(async () => {
    if (!source) return;
    const r = windowOnFilm(photo);
    photoContext.fillStyle='#1c2429';
    photoContext.fillRect(0,0,photo.width,photo.height);
    photoContext.imageSmoothingEnabled=zoom==='fit';
    photoContext.imageSmoothingQuality='high';
    photoContext.drawImage(source,r.x,r.y,r.width,r.height,0,0,photo.width,photo.height);
    if (orbiting) return;
    const rect = windowOnFilm(model);
    try {
      await RB17Orbit.drawMaterialCrop(model,key,rect,()=>id===request && !orbiting);
      if (id===request) {
        if (zoom==='fit') {
          const ctx=model.getContext('2d'), [fw,fh]=views[key].pixels;
          const x=Math.round(-rect.x*rect.scale), y=Math.round(-rect.y*rect.scale);
          const right=Math.round((fw-rect.x)*rect.scale), bottom=Math.round((fh-rect.y)*rect.scale);
          ctx.fillStyle='#1c2429';
          if (x>0) {ctx.fillRect(0,0,x,model.height);ctx.fillRect(right,0,model.width-right,model.height);}
          if (y>0) {ctx.fillRect(0,0,model.width,y);ctx.fillRect(0,bottom,model.width,model.height-bottom);}
        }
        get('status').textContent='';
        model.dataset.frame=key;
        model.dataset.rendered=String(id);
      }
    } catch (error) {
      if (id===request) get('status').textContent='3D rendering is unavailable on this device.';
    }
  });
}
function setControls() {
  for (const b of document.querySelectorAll('[data-scale]')) b.setAttribute('aria-pressed',String(b.dataset.scale===zoom));
  get('orbit').setAttribute('aria-pressed',String(orbiting));
  get('model-kind').textContent=orbiting?'Free camera':'Shaded geometry';
  get('guidance').textContent=orbiting?'Drag the model to rotate.':zoom==='fit'?'Choose 100% to inspect the surface.':'Drag either view to pan.';
  const url=new URL(location.href);
  url.searchParams.set('view',key);url.searchParams.set('scale',zoom);history.replaceState(null,'',url);
}
async function chooseView() {
  const id=++sequence, f=views[key];
  request++; menu.value=key; cursor=f.focus.slice(); source=null;
  get('film').textContent=n(f.pixels[0])+' × '+n(f.pixels[1])+' px';
  get('original').href=f.source;
  get('status').textContent='Loading photograph and geometry…';
  setControls();
  if (orbiting) RB17Orbit.setView(key);
  const img=new Image();
  img.src=f.source;
  try {
    await img.decode();
    if (id!==sequence) return;
    if (img.naturalWidth!==f.pixels[0] || img.naturalHeight!==f.pixels[1]) throw new Error('Unexpected photograph size');
    source=img;refresh();
    if (orbiting) get('status').textContent='';
  } catch (error) { if(id===sequence)get('status').textContent='The original photograph could not be loaded.'; }
}
function closedOrbit() {
  if (orbiting) RB17Orbit.deactivate();
  orbiting=false;get('orbit-host').hidden=true;model.hidden=false;setControls();
}
menu.addEventListener('change',()=>{key=menu.value;chooseView();});
for(const b of document.querySelectorAll('[data-scale]')) b.addEventListener('click',()=>{
  zoom=b.dataset.scale;
  closedOrbit();setControls();refresh();
});
get('orbit').addEventListener('click',async()=>{
  if(orbiting){closedOrbit();refresh();return;}
  orbiting=true;request++;setControls();get('orbit-host').hidden=false;model.hidden=true;get('status').textContent='Opening 3D orbit…';
  try {await RB17Orbit.activate(get('orbit-host'),{view:key});if(orbiting)get('status').textContent='';}
  catch(error){if(error.name==='AbortError')return;closedOrbit();get('status').textContent='3D orbit is unavailable on this device.';refresh();}
});
function pan(dx,dy,frame) {
  if(zoom==='fit')return;
  const canvas=frame===get('photo-frame')?photo:model, r=windowOnFilm(canvas), d=window.devicePixelRatio||1;
  const [fw,fh]=views[key].pixels;
  for(const [j,delta,extent,film] of [[0,dx,r.width,fw],[1,dy,r.height,fh]]){
    const margin=Math.min(.5,extent/(2*film));
    cursor[j]=Math.max(margin,Math.min(1-margin,cursor[j]-delta*d/(r.scale*film)));
  }
  refresh();
}
for(const frame of [get('photo-frame'),get('model-frame')]){
  frame.addEventListener('pointerdown',e=>{
    if (zoom==='fit'||e.button!==0||(orbiting&&frame===get('model-frame')))return;
    dragging={id:e.pointerId,x:e.clientX,y:e.clientY};frame.setPointerCapture(e.pointerId);
  });
  frame.addEventListener('pointermove',e=>{
    if(!dragging||dragging.id!==e.pointerId)return;
    pan(e.clientX-dragging.x,e.clientY-dragging.y,frame);dragging.x=e.clientX;dragging.y=e.clientY;
  });
  frame.addEventListener('lostpointercapture',()=>{dragging=null;});
  frame.addEventListener('keydown',e=>{
    if(orbiting&&frame===get('model-frame'))return;
    const dir={ArrowLeft:[48,0],ArrowRight:[-48,0],ArrowUp:[0,48],ArrowDown:[0,-48]}[e.key];
    if(dir){e.preventDefault();pan(...dir,frame);}
  });
}
get('files').addEventListener('click',()=>get('downloads').showModal());
get('dismiss').addEventListener('click',()=>get('downloads').close());
new ResizeObserver(refresh).observe(get('photo-frame'));
new ResizeObserver(refresh).observe(get('model-frame'));
window.addEventListener('resize',refresh);
await chooseView();
