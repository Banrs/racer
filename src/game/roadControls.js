// Driver controls for the two-seat track car. Presentation state is separate
// from the vehicle solver and from the Le Mans boarding sequence.
class RoadControls {
  constructor() {
    this.door = this.passengerDoor = false;
    this.left = this.right = 0;
    this.wiperMode = this.lights = this.phase = 0;
  }

  handle(keys, speed) {
    const mode = ['Auto', 'On', 'Off'];
    if (keys.wipe) {
      this.wiperMode = (this.wiperMode + 1) % 3;
      return 'Wiper · ' + mode[this.wiperMode];
    }
    if (keys.lamps) {
      this.lights = (this.lights + 1) % 3;
      return 'Headlights · ' + mode[this.lights];
    }
    if (keys.door || keys.passengerDoor) {
      if (Math.abs(speed) > .5) return 'Stop to open the doors';
      if (keys.door) this.door = !this.door;
      if (keys.passengerDoor) this.passengerDoor = !this.passengerDoor;
    }
  }

  light(auto) {
    return this.lights === 0 ? auto : Number(this.lights === 1);
  }

  pose(rs, dt, speed, rain, boarding = false) {
    if (Math.abs(speed) > .5) this.door = this.passengerDoor = false;
    const swing = (t, open) => open ? Math.min(1, t + dt / 1.3) : Math.max(0, t - dt / .9);
    // The runner owns the driver's door through the latch. Preserve the
    // sampled hinge position and drop any queued manual open on handoff.
    if (boarding) {
      this.door = false;
      this.left = 0;
    } else {
      this.left = swing(this.left, this.door);
      rs.door = this.left ** 2 * (3 - 2 * this.left);
    }
    this.right = swing(this.right, this.passengerDoor);
    rs.passengerDoor = this.right ** 2 * (3 - 2 * this.right);

    // Finish the current half-stroke at the parked centre position.
    const run = this.wiperMode === 0 ? rain > 0 : this.wiperMode === 1;
    const next = this.phase + dt * 1.6;
    this.phase = !run && (!this.phase || Math.floor(this.phase) !== Math.floor(next)) ? 0 : next % 2;
    rs.wiper = this.phase ? -Math.sin(this.phase * Math.PI) : 0;
  }
}

export { RoadControls };
