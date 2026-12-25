// The driver's joints, in the order of the figure's skin and of the GPU's bone palette: the trunk, then the limbs in pairs
// (left, then right, so that a right joint is its left one + 1), then their twist joints, then the hands. A twist joint
// lies on its limb's own axis and takes a share of its turn, so that a sleeve turns along its length and not at one joint:
// `armRoll` and `thighRoll` none of the limb's roll, `foreWrist` all of the hand's, the others half. `ring0` and `pinky0`
// are the two metacarpals that move, and cup the palm.
const pair = (names) => names.flatMap((n) => [n + 'L', n + 'R']);
const DIGITS = ['thumb', 'index', 'middle', 'ring', 'pinky'];
const BONE_NAMES = [
  'hips', 'spine1', 'spine2', 'spine3', 'spine4', 'spine5', 'neck1', 'neck2', 'head',
  ...pair(['clavicle', 'upperArm', 'forearm', 'hand', 'thigh', 'shin', 'foot', 'toe']),
  ...pair(['armRoll', 'armMid', 'foreMid', 'foreWrist', 'thighRoll', 'thighMid', 'shinLow']),
  ...pair(['ring0', 'pinky0', ...DIGITS.flatMap((d) => [d + 1, d + 2, d + 3])]),
];
const BONE_COUNT = BONE_NAMES.length;
// The GPU palette carries one more matrix after the bones, the rigid helmet's, and then how far the joints that crease the
// overall are bent: shoulder, elbow, hip and knee of the left side, then of the right (0 standing .. 1 at the wheel).
const HELMET_SLOT = BONE_COUNT, FLEX_AT = (BONE_COUNT + 1) * 12, PALETTE_FLOATS = FLEX_AT + 12;
const BONE = Object.fromEntries(BONE_NAMES.map((n, i) => [n, i]));

export { BONE_COUNT, BONE_NAMES, BONE, DIGITS, HELMET_SLOT, FLEX_AT, PALETTE_FLOATS };
