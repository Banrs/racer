# Alpenglow

`Alpenglow.html` is the whole game in one file: a WebGPU racing game with four circuits (Val d'Arvenne, Sarthe, Spa, Nürburgring). Open it in a browser with WebGPU, or serve the folder:

```sh
python3 -m http.server 8642 --bind 127.0.0.1   # then open http://localhost:8642/Alpenglow.html
```

Every car uses the placeholder model from `buildStandInCar()` in the `world/carslot.js` module. A real model replaces it with `setCarModel()` before the game boots.

`assets/rb17/` is the RB17 study (Python and Blender), which will supply that model. Its own `README.md` covers the build.
