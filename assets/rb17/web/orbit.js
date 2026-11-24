import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import rigs from '../model/cameras.json';

// The GLB basis is (Blender X, Blender Z, -Blender Y).
const VIEWS = rigs.views;
const world = ([x, y, z]) => new THREE.Vector3(x, z, -y);
const MODEL_URL = './assets/rb17.glb';
const CAGE_URL = './assets/coachwork-cage.glb';
const FOV = 28;

function viewName(key) {
  return Object.prototype.hasOwnProperty.call(VIEWS, key) ? key : 'hero';
}

function applyFilmCrop(camera, preset, width, height, crop) {
  const [frameWidth,frameHeight] = rigs.frame;
  const [f,cx,cy] = preset.lens;
  const focal = f*width/frameWidth;
  camera.fov = THREE.MathUtils.radToDeg(2*Math.atan(height/(2*focal)));
  camera.setViewOffset(width,height,crop.x+width/2-cx*width/frameWidth,
    crop.y+height/2-cy*height/frameHeight,crop.width,crop.height);
}

async function studioReflection(renderer) {
  const map = await new RGBELoader().loadAsync(new URL('./assets/studio-lights.hdr', document.baseURI).href);
  map.mapping = THREE.EquirectangularReflectionMapping;
  const generator = new THREE.PMREMGenerator(renderer);
  try {
    return generator.fromEquirectangular(map);
  } finally {
    generator.dispose();
    map.dispose();
  }
}

function makeCyclorama() {
  // A swept floor avoids a hard horizon when the camera moves around the car.
  const points = [[0, -0.005], [4.5, -0.005], [25.0, -0.005]];
  for (let i = 1; i <= 14; i++) {
    const t = Math.PI * i / 28;
    points.push([25 + 4 * Math.sin(t), 4 * (1 - Math.cos(t)) - 0.005]);
  }
  points.push([29, 15], [29, 29]);
  const floor = new THREE.Mesh(
    new THREE.LatheGeometry(points.map(([r, h]) => new THREE.Vector2(r, h)), 96),
    new THREE.MeshStandardMaterial({
      color: 0x26303f, roughness: 0.29, metalness: 0.18, side: THREE.BackSide,
    }),
  );
  floor.receiveShadow = true;
  return floor;
}

function disposeObject(root) {
  if (!root) return;
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();
  root.traverse(object => {
    if (object.geometry) geometries.add(object.geometry);
    if (object.material) {
      const list = Array.isArray(object.material) ? object.material : [object.material];
      for (const material of list) materials.add(material);
    }
  });
  for (const m of materials) {
    for (const value of Object.values(m)) if (value?.isTexture) textures.add(value);
    m.dispose();
  }
  for (const g of geometries) g.dispose();
  for (const t of textures) {
    t.dispose();
    t.image?.close?.();
  }
}

class Turntable {
  constructor() {
    this.host = null;
    this.ready = false;
    this.disposed = false;
    this.active = false;
    this.view = 'hero';
    this.wireframe = false;
    this.cageVisible = false;
    this.width = this.height = 0;
    this.pendingFrame = 0;
    this.failure = null;
    this.center = new THREE.Vector3();
    this.corners = [];
    this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    this.resize = this.resize.bind(this);
    this.invalidate = this.invalidate.bind(this);
    this.tick = this.tick.bind(this);
    this.onVisibility = this.onVisibility.bind(this);
    this.onMotion = this.onMotion.bind(this);
    this.onKey = this.onKey.bind(this);
    this.onFocusPointer = () => this.canvas.focus({ preventScroll: true });
    this.onLost = event => {
      event.preventDefault();
      this.fail(new Error('The graphics device lost the 3D studio context.'));
    };
    this.renderer = new THREE.WebGLRenderer({
      antialias: true, alpha: false, powerPreference: 'high-performance',
    });
    this.canvas = this.renderer.domElement;
    this.canvas.tabIndex = 0;
    this.canvas.setAttribute('role', 'application');
    this.canvas.setAttribute('aria-label',
      'Interactive model of the 2026 Red Bull RB17. Drag or use the arrow keys to orbit. Scroll, pinch, or use plus and minus to zoom. Home resets the current view.');
    this.canvas.style.cssText = 'display:block;position:absolute;inset:0;width:100%;height:100%;touch-action:none;visibility:hidden;';
    this.canvas.addEventListener('webglcontextlost', this.onLost);
    this.canvas.addEventListener('keydown', this.onKey);
    this.canvas.addEventListener('pointerdown', this.onFocusPointer);

    const r = this.renderer;
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.AgXToneMapping;
    r.toneMappingExposure = 1.00;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFSoftShadowMap;
    r.shadowMap.autoUpdate = false;
    r.transmissionResolutionScale = 1.0;
    r.debug.onShaderError = () => {
      this.failure = new Error('The graphics device could not compile the model materials.');
    };

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x384452);
    this.scene.environmentIntensity = 0.90;
    this.perspective = new THREE.PerspectiveCamera(FOV, 1, 0.04, 120);
    this.orthographic = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.035, 120);
    this.camera = this.perspective;
    this.camera.position.set(-5, 1.9, 5.7);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enabled = false;
    this.controls.enableDamping = !this.reducedMotion.matches;
    this.controls.dampingFactor = 0.095;
    this.controls.rotateSpeed = 0.70;
    this.controls.panSpeed = 0.77;
    this.controls.zoomSpeed = 0.91;
    this.controls.minZoom = 0.35;
    this.controls.maxZoom = 12;
    this.controls.minPolarAngle = 0.0001;
    this.controls.addEventListener('change', this.invalidate);
    this.resizeObserver = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(this.resize) : null;
    document.addEventListener('visibilitychange', this.onVisibility);
    this.reducedMotion.addEventListener('change', this.onMotion);
  }

  onMotion() {
    this.controls.enableDamping = !this.reducedMotion.matches;
    this.invalidate();
  }

  onVisibility() {
    if (document.hidden) {
      cancelAnimationFrame(this.pendingFrame);
      this.pendingFrame = 0;
    } else {
      this.invalidate();
    }
  }

  async load() {
    const gltf = await new GLTFLoader().loadAsync(new URL(MODEL_URL, document.baseURI).href);
    if (this.disposed) {
      disposeObject(gltf.scene);
      throw new DOMException('The model viewer was closed.', 'AbortError');
    }
    this.assertDevice();
    this.car = gltf.scene;
    let meshes = 0;
    this.car.traverse(o => {
      if (!o.isMesh) return;
      meshes++;
      const materials = Array.isArray(o.material) ? o.material : [o.material];
      o.castShadow = materials.some(m => !m.transparent && !(m.transmission > 0));
      o.receiveShadow = true;
    });
    const bounds = new THREE.Box3().setFromObject(this.car, true);
    if (!meshes || bounds.isEmpty() || !Number.isFinite(bounds.min.lengthSq() + bounds.max.lengthSq())) {
      throw new Error('The downloaded RB17 has no renderable bounds.');
    }
    bounds.getCenter(this.center);
    const size = bounds.getSize(new THREE.Vector3());
    this.length = Math.max(size.x, size.y, size.z);
    this.controls.minDistance = this.length * 0.14;
    this.controls.maxDistance = this.length * 5;
    this.controls.maxTargetRadius = this.length * 0.59;
    this.controls.cursor.copy(this.center);
    for (const x of [bounds.min.x, bounds.max.x]) {
      for (const y of [bounds.min.y, bounds.max.y]) {
        for (const z of [bounds.min.z, bounds.max.z]) {
          this.corners.push(new THREE.Vector3(x, y, z));
        }
      }
    }
    this.scene.add(this.car);
    this.reflection = await studioReflection(this.renderer);
    const gl = this.renderer.getContext();
    this.renderer.setRenderTarget(this.reflection);
    const environmentReady = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    this.renderer.setRenderTarget(null);
    if (!environmentReady) throw new Error('The graphics device could not render the studio lighting.');
    this.scene.environment = this.reflection.texture;
    this.floor = makeCyclorama();
    this.floor.position.y = bounds.min.y;
    this.scene.add(this.floor);

    this.key = new THREE.DirectionalLight(0xe4edf9, 0.70);
    this.key.position.set(-3.2, 7.8, 3.9);
    this.key.target.position.copy(this.center);
    this.key.castShadow = true;
    const mapSize = Math.min(2048, this.renderer.capabilities.maxTextureSize);
    this.key.shadow.mapSize.set(mapSize, mapSize);
    const shadowCam = this.key.shadow.camera;
    Object.assign(shadowCam, { left: -3.8, right: 3.8, top: 3.15, bottom: -3.15, near: 0.3, far: 17 });
    shadowCam.updateProjectionMatrix();
    this.key.shadow.normalBias = 0.004;
    this.key.shadow.bias = -0.00013;
    this.scene.add(this.key, this.key.target);
    this.scene.add(new THREE.HemisphereLight(0xc2d6ef, 0x485566, 0.22));
    this.renderer.shadowMap.needsUpdate = true;

    // A depth-tested fill and a second line pass show the actual exported
    // triangles. The original glTF materials remain attached to the model.
    this.wireFill = new THREE.MeshBasicMaterial({ color: 0x192831, polygonOffset: true,
      polygonOffsetFactor: 1, polygonOffsetUnits: 1, side: THREE.DoubleSide, toneMapped: false });
    this.wireLines = new THREE.MeshBasicMaterial({ color: 0x86b5c2, wireframe: true,
      toneMapped: false, depthWrite: false, side: THREE.DoubleSide });
    this.ready = true;
  }

  attach(host) {
    if (this.host !== host) {
      this.detach();
      this.host = host;
      host.appendChild(this.canvas);
      if (this.resizeObserver) this.resizeObserver.observe(host);
      else window.addEventListener('resize', this.resize);
    }
    this.canvas.style.visibility = 'hidden';
    this.controls.enabled = false;
    this.active = false;
    this.resize();
  }

  detach() {
    this.active = false;
    this.controls.enabled = false;
    this.resizeObserver?.disconnect();
    window.removeEventListener('resize', this.resize);
    cancelAnimationFrame(this.pendingFrame);
    this.pendingFrame = 0;
    this.canvas?.remove();
    this.host = null;
  }

  resize() {
    if (!this.host) return;
    let element = this.host;
    let rect = element.getBoundingClientRect();
    while ((!rect.width || !rect.height) && element.parentElement) {
      element = element.parentElement;
      rect = element.getBoundingClientRect();
    }
    const w = Math.max(1, Math.round(rect.width || window.innerWidth));
    const h = Math.max(1, Math.round(rect.height || window.innerHeight));
    const dpr = Math.min(window.devicePixelRatio || 1, this.renderer.capabilities.maxTextureSize / Math.max(w,h));
    if (w === this.width && h === this.height && dpr === this.renderer.getPixelRatio()) return;
    this.width = w;
    this.height = h;
    this.renderer.setPixelRatio(dpr);
    this.renderer.setSize(w, h, false);
    this.setLens();
    this.invalidate();
  }

  setLens() {
    const [w, h] = rigs.frame;
    const style = getComputedStyle(document.getElementById('photo'));
    const selectScale = style.objectFit === 'cover' ? Math.max : Math.min;
    const scale = selectScale(this.width/w,this.height/h);
    const width = this.width/scale, height = this.height/scale;
    const [px,py] = style.objectPosition.split(' ').map(value =>
      value.endsWith('%') ? parseFloat(value)/100 : .5);
    applyFilmCrop(this.perspective,VIEWS[this.view],w,h,{
      x:(w-width)*(px ?? .5), y:(h-height)*(py ?? .5), width,height,
    });
  }

  clearInertia() {
    const wasDamped = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.controls.update();
    this.controls.enableDamping = wasDamped;
  }

  setView(key) {
    this.view = viewName(key);
    if (!this.ready || !this.host) return;
    this.clearInertia();
    const preset = VIEWS[this.view];
    const eye = world(preset.eye);
    const ray = world(preset.target).sub(eye).normalize();
    const subject = this.view === 'detail' ? new THREE.Vector3(.10, .48, .72) : this.center;
    const distance = Math.max(.1, subject.clone().sub(eye).dot(ray));
    this.camera = this.perspective;
    this.controls.object = this.camera;
    this.controls.maxDistance = Math.max(30, distance * 3);
    this.controls.target.copy(eye).addScaledVector(ray, distance);
    this.camera.position.copy(eye);
    this.camera.up.copy(world(preset.up)).normalize();
    this.camera.zoom = 1;
    this.setLens();
    this.controls.update();
    this.invalidate();
  }

  async loadCage() {
    const file = await new GLTFLoader().loadAsync(new URL(CAGE_URL, document.baseURI).href);
    if (this.disposed) {
      disposeObject(file.scene);
      throw new DOMException('The viewer was closed.', 'AbortError');
    }
    file.scene.traverse(item => {
      if (!item.material) return;
      item.material.toneMapped = false;
      if (item.isMesh) {
        item.material.polygonOffset = true;
        item.material.polygonOffsetFactor = 1;
        item.material.polygonOffsetUnits = 2;
      } else if (item.isLineSegments) {
        item.renderOrder = 2;
      }
    });
    this.cageModel = file.scene;
    this.cageModel.visible = false;
    this.scene.add(this.cageModel);
  }

  async setCage(enabled) {
    this.cageVisible = Boolean(enabled);
    if (this.cageVisible) {
      this.setWireframe(false);
      this.cageLoading ??= this.loadCage().catch(error => {
        this.cageLoading = undefined;
        this.cageVisible = false;
        throw error;
      });
      await this.cageLoading;
    }
    if (!this.disposed) this.updateInspection();
  }

  setWireframe(enabled) {
    this.wireframe = Boolean(enabled);
    if (this.wireframe) this.cageVisible = false;
    this.updateInspection();
  }

  updateInspection() {
    this.controls.maxPolarAngle = this.wireframe || this.cageVisible ? Math.PI - 0.001 : Math.PI / 2 - 0.006;
    this.controls.update();
    this.invalidate();
  }

  zoom(factor) {
    if (!this.active || !Number.isFinite(factor) || factor <= 0) return;
    this.clearInertia();
    if (this.camera.isPerspectiveCamera) {
      const offset = this.camera.position.clone().sub(this.controls.target);
      const distance = THREE.MathUtils.clamp(offset.length() / factor, this.controls.minDistance, this.controls.maxDistance);
      this.camera.position.copy(this.controls.target).add(offset.setLength(distance));
    } else {
      this.camera.zoom = THREE.MathUtils.clamp(this.camera.zoom * factor, this.controls.minZoom, this.controls.maxZoom);
      this.camera.updateProjectionMatrix();
    }
    this.controls.update();
    this.invalidate();
  }

  onKey(event) {
    if (!this.active || event.altKey || event.metaKey || event.ctrlKey) return;
    const key = event.key;
    if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(key)) {
      this.clearInertia();
      const s = new THREE.Spherical().setFromVector3(this.camera.position.clone().sub(this.controls.target));
      const step = THREE.MathUtils.degToRad(event.shiftKey ? 2 : 7);
      if (key === 'ArrowLeft') s.theta -= step;
      if (key === 'ArrowRight') s.theta += step;
      if (key === 'ArrowUp') s.phi -= step;
      if (key === 'ArrowDown') s.phi += step;
      s.phi = THREE.MathUtils.clamp(s.phi, this.controls.minPolarAngle, this.controls.maxPolarAngle);
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3().setFromSpherical(s));
      this.controls.update();
      this.invalidate();
    } else if (key === '+' || key === '=') {
      this.zoom(1.16);
    } else if (key === '-' || key === '_') {
      this.zoom(1 / 1.16);
    } else if (key === 'Home') {
      this.setView(this.view);
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  }

  assertDevice() {
    if (this.failure) throw this.failure;
    if (this.renderer.getContext().isContextLost()) throw new Error('The 3D graphics context is unavailable.');
  }

  draw() {
    this.assertDevice();
    const { renderer, scene } = this;
    const cage = Boolean(this.cageVisible && this.cageModel);
    this.car.visible = !cage;
    if (this.cageModel) this.cageModel.visible = cage;
    this.floor.visible = !this.wireframe && !cage;
    if (this.wireframe) {
      const background = scene.background;
      try {
        scene.overrideMaterial = this.wireFill;
        renderer.render(scene, this.camera);
        scene.overrideMaterial = this.wireLines;
        scene.background = null;
        renderer.autoClear = false;
        renderer.render(scene, this.camera);
      } finally {
        renderer.autoClear = true;
        scene.background = background;
        scene.overrideMaterial = null;
      }
    } else {
      renderer.render(scene, this.camera);
    }
    this.assertDevice();
  }

  invalidate() {
    if (!this.active || document.hidden || this.pendingFrame) return;
    this.pendingFrame = requestAnimationFrame(this.tick);
  }

  tick() {
    this.pendingFrame = 0;
    if (!this.active || document.hidden) return;
    try {
      this.controls.update();
      this.draw();
    } catch (error) {
      this.fail(error);
    }
  }

  fail(error) {
    this.failure = error;
    const host = this.host;
    const wasActive = this.active;
    this.detach();
    if (host && wasActive) {
      host.dispatchEvent(new CustomEvent('rb17-orbit-error', { bubbles: true, detail: { error } }));
    }
  }

  dispose() {
    this.disposed = true;
    this.detach();
    document.removeEventListener('visibilitychange', this.onVisibility);
    this.reducedMotion.removeEventListener('change', this.onMotion);
    this.controls.removeEventListener('change', this.invalidate);
    this.controls.dispose();
    this.canvas.removeEventListener('keydown', this.onKey);
    this.canvas.removeEventListener('pointerdown', this.onFocusPointer);
    this.canvas.removeEventListener('webglcontextlost', this.onLost);
    this.resizeObserver?.disconnect();
    this.reflection?.dispose();
    this.wireFill?.dispose();
    this.wireLines?.dispose();
    this.key?.shadow.dispose();
    disposeObject(this.car);
    disposeObject(this.cageModel);
    disposeObject(this.floor);
    this.renderer.dispose();
  }
}

let turntable = null;
let revision = 0;

function getTurntable() {
  if (turntable?.failure) {
    turntable.dispose();
    turntable = null;
  }
  if (!turntable) {
    turntable = new Turntable();
    turntable.loading = turntable.load();
  }
  return turntable;
}

async function activate(host, { view = 'hero', wireframe = false } = {}) {
  if (!host || typeof host.appendChild !== 'function') throw new TypeError('A viewport element is required.');
  const request = ++revision;
  const current = getTurntable();
  current.attach(host);
  current.view = viewName(view);
  current.wireframe = Boolean(wireframe);
  try {
    await current.loading;
    if (request !== revision) throw new DOMException('Model activation was superseded.', 'AbortError');
    current.assertDevice();
    current.cageVisible = false;
    current.setWireframe(current.wireframe);
    current.setView(current.view);
    // render() submits the complete model and its shadows synchronously here.
    // The existing photographic view can remain visible until this promise resolves.
    current.draw();
    current.canvas.style.visibility = 'visible';
    current.active = true;
    current.controls.enabled = true;
  } catch (error) {
    if (turntable === current && error.name !== 'AbortError') {
      current.dispose();
      turntable = null;
    }
    throw error;
  }
}

async function drawMaterialCrop(canvas, key, crop, currentRequest) {
  const table = getTurntable();
  try {
    await table.loading;
  } catch (error) {
    if (turntable === table) { table.dispose(); turntable = null; }
    throw error;
  }
  if (!currentRequest()) return;
  table.assertDevice();
  const preset = VIEWS[key];
  const [width,height] = preset.originalPixels;
  const camera = new THREE.PerspectiveCamera(FOV,width/height,.035,150);
  camera.up.copy(world(preset.up));
  camera.position.copy(world(preset.eye));
  camera.lookAt(world(preset.target));
  // Each canvas pixel gets a new camera ray into the source-size virtual film.
  applyFilmCrop(camera,preset,width,height,crop);
  const renderer = table.renderer;
  const old = renderer.getSize(new THREE.Vector2()), dpr = renderer.getPixelRatio();
  const visible = [table.car.visible,table.floor.visible,table.cageModel?.visible];
  const transmission = renderer.transmissionResolutionScale;
  const context = canvas.getContext('2d',{alpha:false});
  if (!context) throw new Error('Canvas inspection is unavailable.');
  try {
    table.car.visible = table.floor.visible = true;
    if (table.cageModel) table.cageModel.visible = false;
    renderer.transmissionResolutionScale = 1;
    renderer.setDrawingBufferSize(canvas.width,canvas.height,1);
    renderer.render(table.scene,camera);
    context.drawImage(renderer.domElement,0,0);
    table.assertDevice();
  } finally {
    table.car.visible = visible[0]; table.floor.visible = visible[1];
    if (table.cageModel) table.cageModel.visible = visible[2];
    renderer.transmissionResolutionScale = transmission;
    if (table.active || table.width > 0) {
      renderer.setDrawingBufferSize(old.x,old.y,dpr);
      table.invalidate();
    }
  }
}

export const RB17Orbit = {
  activate,
  drawMaterialCrop,
  setView(key) { turntable?.setView(key); },
  setWireframe(enabled) { turntable?.setWireframe(enabled); },
  setCage(enabled) { return turntable?.setCage(enabled); },
  zoom(factor) { turntable?.zoom(factor); },
  reset() { if (turntable) turntable.setView(turntable.view); },
  deactivate() { revision++; turntable?.detach(); },
};

window.RB17Orbit = RB17Orbit;
window.addEventListener('pagehide', event => {
  if (!event.persisted) {
    revision++;
    turntable?.dispose();
    turntable = null;
  }
});
