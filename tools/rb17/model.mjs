// The RB17's finished model for the tools here and the tests.
import fs from 'node:fs';
import { CAR_REDBULL_RB17 } from '../../src/world/cars/redbull_rb17.js';
import { joined, readGroups, readModelled } from '../bake/modelled.mjs';

const FILE = new URL('../cars/redbull_rb17.bin', import.meta.url);
const SECTIONS = ['body', 'forebody', 'greenhouse', 'wheels', 'suspension', 'cockpit', 'sidepod', 'rear'];

const readRB17 = () => readModelled(CAR_REDBULL_RB17, fs.readFileSync(FILE));
// The groups of each section of the car's body.
const readSections = () => {
  const { groups } = readGroups(fs.readFileSync(FILE));
  return Object.fromEntries(SECTIONS.map((name) => [name, groups.filter((g) => g.mesh === 'body' && g.name.split('/')[0] === name)]));
};

export { FILE, SECTIONS, joined, readRB17, readSections };
