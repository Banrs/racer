// Weather presets: one table for the simulation's grip, the renderer's look and the settings menu.
// wet: water on the track (0 dry .. 1 soaked); rain: falling rain (0..1); cover: cloud cover (above 1.1 the
// layer has no gaps); cirrus: high cloud; overcast: a closed deck lit from within; base/top: the layer's altitude
// (m); shade: how much of the sun the cloud shadow takes; mist: a multiple of the clear-day haze; expose: how
// much the camera opens up under the cloud.
const WEATHER = {
  clear: { label: 'Clear', grip: 1, wet: 0, rain: 0, cover: 0.6, cirrus: 0.55, overcast: 0, base: 2600, top: 5300, shade: 0.82, mist: 1, expose: 1 },
  drying: { label: 'Drying', grip: 0.93, wet: 0.55, rain: 0, cover: 0.76, cirrus: 0.8, overcast: 0, base: 2300, top: 5000, shade: 0.86, mist: 1.4, expose: 1.1 },
  rain: { label: 'Rain', grip: 0.78, wet: 0.85, rain: 1, cover: 1.2, cirrus: 0, overcast: 1, base: 1250, top: 4200, shade: 1, mist: 3.2, expose: 1.1 },
};
const WEATHER_GRIP = Object.fromEntries(Object.entries(WEATHER).map(([id, w]) => [id, w.grip]));
const WEATHER_OPTIONS = Object.entries(WEATHER).map(([id, w]) => [id, w.label]);

export { WEATHER, WEATHER_GRIP, WEATHER_OPTIONS };
