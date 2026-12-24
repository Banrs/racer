// Joint order in the MakeHuman driver skin and the GPU bone palette.
const BONE_NAMES = [
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'clavicleL', 'clavicleR', 'upperArmL', 'upperArmR', 'forearmL', 'forearmR', 'handL', 'handR',
  'thighL', 'thighR', 'shinL', 'shinR', 'footL', 'footR', 'toeL', 'toeR',
];
const BONE_COUNT = BONE_NAMES.length;
// The GPU palette carries one more matrix after the bones, the rigid helmet's, and then how far the joints that crease the
// overall are bent: shoulder, elbow, hip and knee of the left side, then of the right (0 standing .. 1 at the wheel).
const HELMET_SLOT = BONE_COUNT, FLEX_AT = (BONE_COUNT + 1) * 12, PALETTE_FLOATS = FLEX_AT + 12;
const BONE = Object.fromEntries(BONE_NAMES.map((n, i) => [n, i]));

export { BONE_COUNT, BONE, HELMET_SLOT, FLEX_AT, PALETTE_FLOATS };
