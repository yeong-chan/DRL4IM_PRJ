# Vendored third-party files

The simulator runs offline, so its browser libraries and fonts are copied here from the npm packages
below (fetched with `npm pack`; only the files the UI loads were kept). Full licence texts are in `licenses/`.

| Package | Version | Licence | Files kept |
|---|---|---|---|
| preact | 10.29.8 | MIT | `preact/preact.module.js`, `preact/hooks.module.js` |
| htm | 3.1.1 | Apache-2.0 | `htm/htm.module.js` |
| three | 0.187.0 | MIT | `three/three.module.js`, `three/three.core.js`, `three/addons/` (OrbitControls, CSS2DRenderer, RoundedBoxGeometry, EffectComposer, RenderPass, ShaderPass, MaskPass, Pass, UnrealBloomPass, OutputPass, CopyShader, LuminosityHighPassShader, OutputShader) |
| echarts | 5.6.0 | Apache-2.0 | `echarts/echarts.esm.min.js` |
| @fontsource-variable/inter | 5.3.1 | OFL-1.1 | `fonts/inter-latin-wght-normal.woff2` |
| @fontsource-variable/jetbrains-mono | 5.3.1 | OFL-1.1 | `fonts/jetbrains-mono-latin-wght-normal.woff2` |
| pretendard | 1.3.9 | OFL-1.1 | `fonts/PretendardVariable.woff2` |

The source-map comments were removed from the two preact files (the maps are not shipped).
