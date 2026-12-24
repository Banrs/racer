// Suspension of the RB17: carbon blades between the body and the uprights, and the drive shafts.
// The tables hold the edges of each blade as measured in the studio views: 012, 005, 001 and 002 for the front, and
// 013, 008, 006, 009 and 005 for the rear. Right-hand side, millimetres. Sections and rows are explained in
// suspensionBlade.js. The outer ends sit inside the wheels, where no view shows them. They run on to the ball joints.
import { ZONE } from '../../carslot.js';
import { emitRod, linspace } from './cad.js';
import { PKG, SUSP_PTS } from './package.js';
import { MM, onBothSides } from './wheelLathe.js';
import { addLink, addWishbone } from './suspensionBlade.js';
import { addBayParts } from './suspensionBay.js';

const { front, rear } = SUSP_PTS, P = PKG.PART;

// In 012 the front edge of its sleeve runs almost straight into the wall, close under the skin of the bonnet.
const FRONT_UPPER = {
  half: 7.1, roots: [{ length: 74, flare: .1 }, { length: 66 }], under: 1, full: [5, 3],
  front: [[250, -1789.5, 579], [350, -1742.5, 570.4], [450, -1692.8, 562], [520, -1656.6, 556.6], [580, -1624.6, 551.6], [640, -1584, 542], [706, -1545, 530.5]],
  rear: [[330, -1370.5, 535.5], [420, -1402, 535.5], [501, -1435.3, 537.5], [577, -1463, 537], [640, -1482, 534], [706, -1493, 529.5]],
  fore: [
    [328, -1654.5, 575.5, 1, 1, 311.5], [380, -1628, 569.5, 1, 1, 372], [426, -1604.5, 563.9, 1, 1, 423], [482, -1578, 558, 1, 1, 480],
    [520, -1560, 554.9, 1, 1, 518], [549, -1545.6, 552.9, 1, 1, 545], [561, -1540, 551.3, 1.4, 1.2, 560], [568.5, -1536, 549.3, 2.8, 1.8, 568], [573.4, -1532.2, 546.5, 5.2, 3.4, 573.4],
  ],
  aft: [
    [336.5, -1441.3, 537.3, 7, 11, 342], [398, -1467.8, 536.3, 7, 11, 398], [448, -1487.3, 534.1, 7, 11, 448], [497, -1505.3, 532.2, 7, 11, 497],
    [535, -1518.1, 531.3, 7, 11, 535], [554, -1523.8, 531.3, 7, 10, 554], [570, -1527.6, 532, 7, 9, 571],
  ],
  throat: [575.6, -1527.3, 542.5, 8.4, 4.2, 578],
};

// A root whose upper side turns up into the body on a circle of `radius` mm while its underside stays straight: rows of its collar
// from `end` to `start`, in mm from the end of the root.
const turnedUp = (radius, end, start) => linspace(end, start, 7).map(d => [d, 0, radius - Math.sqrt(radius ** 2 - (start - d) ** 2)]);

// Its front leg runs further inboard than our body's wall: 001 follows it to a half width of about 195 and shows the bend.
// Of the rear leg 001 shows only that the underside is straight. Its bend is a guess.
const FRONT_LOWER = {
  half: 7.4, roots: [{ length: 54, collar: turnedUp(35, 22, 54) }, { length: 54, collar: turnedUp(50, 6, 48) }],
  front: [[230, -1776.2, 295.6], [343, -1739.7, 290.6], [477.5, -1695.7, 284], [561, -1672, 280], [650, -1645, 278.4], [720, -1623, 279.4]],
  rear: [[260, -1330, 272], [374, -1373, 272], [441, -1395, 271.6], [503, -1415, 271.2], [579, -1438, 271.6], [640, -1470, 273], [690, -1514, 275.6], [735, -1560, 279]],
  fore: [
    [236, -1621, 307, 1, 1, 222], [309, -1605, 304.5, 1, 1, 304], [400, -1588, 300.5, 1, 1, 400], [477, -1576, 297, 1, 1, 477],
    [520, -1568.5, 293, 1.4, 1.4, 518], [540, -1564, 288.5, 3.2, 1.8, 538], [551, -1561, 284, 6, 2.4, 550],
  ],
  aft: [
    [317, -1491, 271.3, 7.2, 9, 346], [382, -1511, 271, 7.2, 9, 398], [448, -1532, 271, 7.2, 9, 454], [503, -1548.4, 271.6, 7.2, 9, 503],
    [530, -1554, 273.6, 7.4, 8, 530], [549, -1555.4, 277.4, 7.8, 5, 549],
  ],
  throat: [557, -1558.4, 280, 8.6, 3, 557],
};

const TRACK_ROD = {
  half: 7.4, root: 74,
  front: [[260, -1800.8, 509.4], [310, -1794.8, 508.2], [405, -1779, 504.2], [480, -1769, 501.2], [578, -1757, 494.6], [602, -1746, 492], [630, -1722, 489], [662, -1700, 485.5], [700, -1690, 480.5], [745, -1684, 474.5]],
  rear: [[260, -1713, 511], [320, -1705, 509], [409, -1692, 505.7], [482, -1682.5, 502.2], [515, -1677.6, 500.2], [580, -1669.5, 495], [640, -1664, 488.5], [700, -1660.5, 480.5]],
  cuts: [[309.5, 321.5], [380, 388], [450, 454], [515, 517], [580, 580], [640, 640], [695, 695], [735, 735], [762, 762]],
};

// The front push rod is a thicker aerofoil. 001 sees its crest, a quarter of the chord behind the front edge.
const FRONT_PUSH_ROD = {
  half: 15.5, nose: 1.5, full: [.5, .5], root: 68,
  front: [[270, -1657, 564], [318, -1651, 536], [345, -1648, 520.2], [373, -1646.4, 503.6], [406, -1643.6, 484], [460, -1636.5, 454.5], [560, -1620, 402], [640, -1604, 360], [700, -1588, 330], [745, -1573, 310]],
  rear: [[270, -1560.5, 571], [318.5, -1556, 543.3], [350, -1552.9, 523.8], [397, -1550.4, 498.6], [442, -1547.2, 473.4], [488, -1542.6, 447.6], [560, -1537, 408], [640, -1536, 365], [700, -1538, 334], [745, -1541.6, 312]],
  cuts: [[316.5, 322.6], [380, 383], [450, 451], [520, 520], [590, 590], [655, 655], [710, 710], [746, 746], [764, 764]],
};

// 009 and 006 look along this wishbone and show how full it is: its legs are nearly 30 mm thick, the stem over 30 mm.
// At the wall the legs run into a collar: their thin rear edges turn aft in a bend of about 26 mm radius (007, 008, 013). The first 14 mm lie behind the wall.
const REAR_COLLAR = [[9, 14], [13, 9], [16.5, 5.6], [20.5, 3.1], [26, 1], [33, .1]];
const REAR_UPPER = {
  half: 8.4, roots: [{ length: 54, collar: REAR_COLLAR }, { length: 50, collar: REAR_COLLAR }], under: 0, full: [17, 5.5], screws: [[1605, 538.7], [1610, 602]], boss: { at: [1545, 614], radius: 34, height: 2.6 },
  front: [
    [300, 1208, 570.6], [363, 1269, 568.6], [403, 1308.5, 566.8], [446, 1349.8, 564.8], [480, 1381.8, 562.4], [514, 1412.6, 559.2], [543, 1439.3, 556.2], [560, 1454, 555],
    [577, 1467, 554], [594, 1478, 552.9], [622, 1494, 552], [655, 1516, 552], [690, 1548, 554],
  ],
  rear: [
    [235, 1692, 575], [281, 1683, 571], [326, 1674, 568], [371, 1664.5, 564.4], [402, 1656.5, 561.4], [434, 1649.4, 558.8], [486, 1640.7, 556], [532, 1637, 553.6], [609, 1635.6, 552.6],
    [650, 1635, 553], [690, 1627.5, 554.6],
  ],
  fore: [
    [335, 1362.5, 555.6, 1.3, 1, 360], [364, 1390.4, 555, 1.3, 1, 381], [394, 1421, 554.6, 1.3, 1, 402], [424, 1453, 554.2, 1.3, 1, 426],
    [447, 1478, 554.2, 1.3, 1, 448], [468.6, 1501.4, 554.8, 1.3, 1, 474],
  ],
  aft: [
    [291.4, 1581.5, 580, 7.8, 8.6, 277.6], [326.7, 1574, 578, 7.8, 8.6, 322], [358, 1567, 575.8, 7.8, 8.6, 356], [398, 1558, 572.4, 7.8, 8.6, 398],
    [430, 1551.2, 569.8, 7.9, 8, 430], [450.5, 1544.6, 567.6, 8, 7, 450], [463, 1536, 566, 8.2, 5.6, 461], [470.4, 1525.5, 564, 8.3, 4.2, 470], [474.8, 1514.5, 562.8, 8.4, 3, 476],
  ],
  throat: [477, 1504, 562, 8.4, 2.6, 482],
};

const REAR_LOWER = {
  half: 9, roots: [{ length: 70 }, { length: 54 }],
  front: [[270, 1091.4, 366.7], [330, 1150.5, 360.3], [408, 1227.4, 352], [453, 1272, 346.6], [498, 1317, 342], [543, 1365, 335], [580, 1407, 325], [620, 1452, 310], [665, 1498, 286], [710, 1538, 262]],
  rear: [[200, 1839, 368.5], [265, 1814, 361.6], [362, 1777, 351.6], [404, 1760.6, 347.2], [486, 1729.6, 338.8], [544, 1711.6, 331], [609, 1691, 316], [650, 1667, 296], [690, 1633, 272], [720, 1604, 256]],
  fore: [
    [292, 1204.6, 346.3, 1, 1, 296], [351, 1263, 340.5, 1, 1, 366], [397, 1308.6, 336, 1, 1, 412], [453, 1360, 330.5, 1, 1, 456], [502, 1411, 326, 1, 1, 502], [548, 1457.5, 318, 1, 1, 548],
    [582, 1482.5, 306.5, 1.4, 1.4, 582], [612, 1502, 297, 3.4, 2, 612], [632, 1518, 292, 7, 2.6, 632],
  ],
  aft: [
    [258, 1701, 356.8, 8.4, 9, 250], [362, 1669, 346.4, 8.4, 9, 362], [463, 1634, 335.4, 8.4, 9, 463], [541, 1609, 326.6, 8.4, 9, 541],
    [588, 1601, 315, 8.4, 9, 588], [618, 1595, 303.4, 8.6, 8, 618], [636, 1578, 295, 9, 5, 636],
  ],
  throat: [643, 1550, 291, 9.4, 3, 643],
};

// A fat aerofoil: 006 sees its rounded underside behind the rear edge.
const REAR_PUSH_ROD = {
  half: 8, full: [12, 11], root: 64,
  front: [[260, 1472.4, 564], [353, 1491, 493], [560, 1532.4, 334.6], [650, 1550.4, 265.8]],
  rear: [[260, 1547, 557.4], [313, 1556, 515], [385, 1567.3, 457.5], [411, 1571, 437], [461, 1577.6, 397], [560, 1592, 318], [650, 1605.5, 246.8]],
  cuts: [[313, 325], [380, 385], [450, 452], [520, 520], [590, 590], [650, 650], [690, 690], [716, 716]],
};

// Its outer end is a separate dark piece from 560 mm outwards.
const TOE_LINK = {
  half: 8.5, root: 54, fitting: 560,
  front: [[200, 1757.6, 418.4], [261, 1756, 413.4], [369, 1751.4, 404.6], [456, 1750, 397.6], [557, 1749, 389.4], [640, 1749, 385.4], [700, 1751.6, 389]],
  rear: [[200, 1848, 419], [268, 1844.6, 413.4], [409, 1838.6, 401.6], [489, 1835, 394.6], [560, 1832.6, 388.8], [625, 1819, 385], [690, 1789, 388.4]],
  cuts: [[261, 255], [350, 348], [456, 456], [557, 560], [610, 610], [655, 655], [695, 695], [722, 722]],
};

// The shaft rises towards the gearbox and leans aft. In 006, 007 and 013 it is a plain tube without a visible gaiter.
const SHAFT = { inner: [1626, 222, 408], outer: [1583.8, 752, 365], radius: 21.8 };

function addShaft(mesh) {
  const [a, b] = [SHAFT.inner, SHAFT.outer].map(p => p.map(x => x * MM));
  emitRod(mesh, a, b, [[0, SHAFT.radius * MM], [1, SHAFT.radius * MM]], { nSect: 20, zone: ZONE.TRIM, ao: .62, mirror: false, refUp: [0, 0, 1], capStart: false, capEnd: false });
}

function addSuspension(mesh) {
  onBothSides(mesh, P.SUSP_FR, P.SUSP_FL, () => addWishbone(mesh, FRONT_UPPER, front.upperOut));
  onBothSides(mesh, P.LOWER_FR, P.LOWER_FL, () => addWishbone(mesh, FRONT_LOWER, front.lowerOut));
  onBothSides(mesh, P.TRACK_ROD_FR, P.TRACK_ROD_FL, () => addLink(mesh, TRACK_ROD, front.trackRodOut));
  onBothSides(mesh, P.PUSH_ROD_FR, P.PUSH_ROD_FL, () => addLink(mesh, FRONT_PUSH_ROD, front.pushOut));
  onBothSides(mesh, P.SUSP_RR, P.SUSP_RL, () => addWishbone(mesh, REAR_UPPER, rear.upperOut));
  onBothSides(mesh, P.LOWER_RR, P.LOWER_RL, () => addWishbone(mesh, REAR_LOWER, rear.lowerOut));
  onBothSides(mesh, P.PUSH_ROD_RR, P.PUSH_ROD_RL, () => addLink(mesh, REAR_PUSH_ROD, rear.pushOut));
  onBothSides(mesh, P.TOE_RR, P.TOE_RL, () => addLink(mesh, TOE_LINK, rear.toeLinkOut));
  onBothSides(mesh, P.SHAFT_RR, P.SHAFT_RL, () => addShaft(mesh));
  addBayParts(mesh);
}

export { addSuspension };
