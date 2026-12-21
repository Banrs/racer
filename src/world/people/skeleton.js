// Joint order in the MakeHuman driver skin and the GPU bone palette.
const BONE_NAMES = [
  'hips', 'spine', 'chest', 'upperChest', 'neck', 'head',
  'clavicleL', 'clavicleR', 'upperArmL', 'upperArmR', 'forearmL', 'forearmR', 'handL', 'handR',
  'thighL', 'thighR', 'shinL', 'shinR', 'footL', 'footR', 'toeL', 'toeR',
];
const BONE_COUNT = BONE_NAMES.length;
// The GPU palette carries one more matrix after the bones: the rigid helmet's.
const HELMET_SLOT = BONE_COUNT, PALETTE_BONES = BONE_COUNT + 1;
const BONE = Object.fromEntries(BONE_NAMES.map((n, i) => [n, i]));

export { BONE_COUNT, BONE, HELMET_SLOT, PALETTE_BONES };
