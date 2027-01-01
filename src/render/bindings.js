// A shader's resource list is ordered like the array passed to bindGroup.
// Names are WGSL identifiers (never integer keys). A null reserves a slot
// supplied by another shader fragment. Expand once, outside the frame loop.
const tex2d = 'texture_2d<f32>', tex3d = 'texture_3d<f32>', texCube = 'texture_cube<f32>';
const depth2d = 'texture_depth_2d', out16 = 'texture_storage_2d<rgba16float, write>';
const uniform = type => ['uniform', type];
const read = type => ['storage, read', type];
const readWrite = type => ['storage, read_write', type];

function bindings(slots, first = 0, group = 0) {
  return Object.entries(slots).map(([name, type], i) => {
    if (type === null) return '';
    const decl = Array.isArray(type) ? `var<${type[0]}> ${name}: ${type[1]}` : `var ${name}: ${type}`;
    return `@group(${group}) @binding(${first + i}) ${decl};`;
  }).join('\n');
}

const shadowSlots = { shadowU: uniform('ShadowU'), shadowTex: 'texture_depth_2d_array', shadowCmp: 'sampler_comparison' };
const lightSlots = { lightU: uniform('LightU'), staticLights: read('array<Light>'), lightCells: read('array<vec4u>') };

export { bindings, tex2d, tex3d, texCube, depth2d, out16, uniform, read, readWrite, shadowSlots, lightSlots };
