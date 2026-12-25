// The shape is MattDoesBlender's model (tools/import_gt3.py), under CC BY-NC-SA 4.0, and so are this file and its asset.
// Everything seen on it is the game's own: the materials are the shader's, the paint is laid out in render/carlivery.js.
const CAR_FERRARI_296GT3 = {
  id: "ferrari_296gt3",
  name: "Ferrari 296 GT3",
  shortName: "296 GT3",
  primary: "#14286e",
  accent: "#d3121c",
  pattern: 0,
  author: "MattDoesBlender",
  licence: "CC BY-NC-SA 4.0",
  licenceUrl: "https://creativecommons.org/licenses/by-nc-sa/4.0/",
  source: "https://sketchfab.com/3d-models/ferrari-296-gt3-20-lives-nd-verstappencom-1fe4983aa1e648f39436d09e6af9ec23",
  changes: "Adapted for Alpenglow: textures, logos and sponsors removed, paint and materials redrawn in code, mesh repacked and rigged. Non-commercial use only",
  dims: {"length":4.72539,"width":2.36838,"height":1.17576,"wheelbase":2.66,"trackF":1.67812,"trackR":1.66778,"wheelRadius":0.33977,"wheelRadiusR":0.35151,"bodyworkWidth":2.05241,"useForPhysics":true},
  anchors: {"headlights":[[-0.79,0.54,-2.2],[0.79,0.54,-2.2]],"taillights":[[-0.68,0.73,2.02],[0.68,0.73,2.02]],"rainLight":[0,0.6,2.11],"exhausts":[[-0.256,0.58,2.13],[0.256,0.58,2.13]],"chase":[0,0.74,0],"bonnet":[0,0.97,-1.12],"tcam":[0,1.27,-0.42],"tcamPitch":-0.12,"driverEye":[-0.325,0.9,-0.01],"cockpitPitch":-0.07,"cockpitFov":60,"wheelDisplay":{"centre":[-0.32335,0.72008,-0.75895],"right":[0.07632,0.0,0.0],"up":[0.0,0.04515,-0.00776]},"shiftLights":[-0.35184,-0.29502],"shiftLamps":6,"nose":[0,0.56,-2.42]},
  articulations: [{"part":2,"channel":"steer","pivot":[-0.32316,0.63565,-0.44324],"axis":[0.00078,-0.22985,-0.97322],"angle":[0,8.2673491]},{"part":11,"channel":"steer","pivot":[-0.83906,0.34643,-1.32957],"axis":[0.0,1.0,0.0],"angle":[0,-1]},{"part":11,"channel":"compFL","offset":[0.0,1.0,0.0]},{"part":15,"channel":"steer","pivot":[0.83906,0.34485,-1.33043],"axis":[0.0,1.0,0.0],"angle":[0,-1]},{"part":15,"channel":"compFR","offset":[0.0,1.0,0.0]},{"part":19,"channel":"compRL","offset":[0.0,1.0,0.0]},{"part":24,"channel":"compRR","offset":[0.0,1.0,0.0]}],
  livery: {"regions":true,"colors":[[0.05,0.055,0.06],[0.045,0.115,0.4],[0.86,0.87,0.88],[0.8,0.06,0.09]]},
  class: "gt3",
  interiorCut: true,
  clearGlass: true,
  lampsModelled: true,
  asset: 'ferrari_296gt3.bin',
};
export { CAR_FERRARI_296GT3 };
