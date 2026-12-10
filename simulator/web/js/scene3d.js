// The 3D factory floor: one production line per method, K component modules in series on each line.
// Everything shown is computed from the episode JSON at playback time t (player.js); events only add
// short real-time effects (shock pulses, ripples, replacement drop, cost labels).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject, CSS2DRenderer } from "three/addons/renderers/CSS2DRenderer.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { DECISION, costsUpTo, levelsAt, locate } from "./player.js";

const LANE_GAP = 3.2;
const MOD_GAP = 1.6;
const MOD_W = 0.95;
const MOD_H = 1.75;
const MOD_D = 0.95;
const BASE_H = 0.09;
const FILL_H = MOD_H - 0.2;
const FILL_IN = 0.15;
const PLAT_TOP = 0.32;
const CAM_DIR = new THREE.Vector3(-2.6, 10, 13).normalize();
// Screen area the floor may use (NDC): the question card covers the top, the player bar the bottom.
const SAFE = { x: 0.94, top: 0.5, bottom: -0.74 };
const FOV = 28;
// Lighting and materials per theme. On the light floor the dark theme's bloom and fog lay a white veil over
// everything, so the light theme drops bloom, keeps only a faint fog far behind the lines, uses matte metal (shiny
// metal with nothing to reflect renders near black), darker platforms, belts and glass edges, and dims the beacons
// that bloom no longer softens.
const LOOK = {
  dark: { hemi: 1.0, hemiSky: 0xdfe8ff, hemiGround: 0x1a2230, sun: 1.6, bloom: 0.6, fogNear: 1.15, fogFar: 3.2,
          metal: "#3B4554", metalness: 0.65, belt: "#0b0e13", chevron: "rgba(230,237,243,0.10)", shellOpacity: 0.07,
          shellRough: 0.1, edgeOpacity: 0.5, glow: 0.22, lamp: 1 },
  light: { hemi: 1.5, hemiSky: 0xffffff, hemiGround: 0xc4cbd5, sun: 1.8, bloom: 0, fogNear: 1.8, fogFar: 5,
           metal: "#8E98A6", metalness: 0.2, belt: "#A7B0BB", chevron: "rgba(255,255,255,0.45)", shellOpacity: 0.05,
           shellRough: 0.6, edgeOpacity: 0.7, glow: 0.05, lamp: 0.5, platform: "#D3D9E1", grid: 0.12 },
};

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function readPalette() {
  const theme = document.documentElement.dataset.theme === "light" ? "light" : "dark";
  return {
    theme,
    bg: cssVar("--bg"), panel: cssVar("--panel"), panel2: cssVar("--panel-2"), panel3: cssVar("--panel-3"),
    text: cssVar("--text"), text2: cssVar("--text-2"), text3: cssVar("--text-3"), grid: cssVar("--grid"),
    ok: cssVar("--ok"), warn: cssVar("--warn"), fail: cssVar("--fail"),
    lanes: [1, 2, 3, 4, 5, 6].map((i) => cssVar(`--lane-${i}`)),
  };
}

function el(cls, html) {
  const d = document.createElement("div");
  d.className = cls;
  if (html != null) d.innerHTML = html;
  return d;
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/** Soft round shadow texture, shared by every platform. */
function shadowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  const r = g.createRadialGradient(64, 64, 8, 64, 64, 64);
  r.addColorStop(0, "rgba(0,0,0,0.55)");
  r.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = r;
  g.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Conveyor belt texture: dark rubber with light chevrons, repeated along x. */
function beltTexture(pal) {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = LOOK[pal.theme].belt;
  g.fillRect(0, 0, 128, 64);
  g.strokeStyle = LOOK[pal.theme].chevron;
  g.lineWidth = 6;
  for (let x = -32; x < 160; x += 32) {
    g.beginPath();
    g.moveTo(x, 4);
    g.lineTo(x + 14, 32);
    g.lineTo(x, 60);
    g.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  return tex;
}

function rectLoop(w, d, dashed, color) {
  const pts = [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2], [-w / 2, -d / 2]]
    .map(([x, z]) => new THREE.Vector3(x, 0, z));
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 0.09, gapSize: 0.07, transparent: true, opacity: 0.9 })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 });
  const line = new THREE.Line(geo, mat);
  if (dashed) line.computeLineDistances();
  return line;
}

export function createFactory(host, { theme, safeArea } = {}) {
  let pal = readPalette();
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.appendChild(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.className = "label-layer";
  host.appendChild(labels.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 400);
  camera.position.copy(CAM_DIR).multiplyScalar(18);
  const controls = new OrbitControls(camera, labels.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minPolarAngle = 0.25;
  controls.maxPolarAngle = 1.3;
  controls.enablePan = true;
  controls.screenSpacePanning = true;

  const hemi = new THREE.HemisphereLight(0xffffff, 0x223040, 1.1);
  const sun = new THREE.DirectionalLight(0xffffff, 1.7);
  sun.position.set(6, 14, 9);
  const rim = new THREE.DirectionalLight(0x9fb8ff, 0.5);
  rim.position.set(-10, 6, -12);
  scene.add(hemi, sun, rim);

  const grid = new THREE.GridHelper(120, 120);
  grid.material.transparent = true;
  scene.add(grid);

  // The scene goes through the composer's own buffers, which skip the canvas antialiasing; multisample them
  // (4x MSAA) or every edge and line shows stair steps.
  const composer = new EffectComposer(renderer,
    new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.45, 0.82);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const shadowTex = shadowTexture();
  let beltTex = beltTexture(pal);
  const floor = new THREE.Group();
  scene.add(floor);

  // Inspection sweep: a thin light blade that crosses every line at each inspection.
  const sweep = new THREE.Mesh(
    new THREE.BoxGeometry(0.05, 2.2, 1),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, toneMapped: false }),
  );
  const sweepGlow = new THREE.Mesh(
    new THREE.PlaneGeometry(0.9, 2.2),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }),
  );
  sweepGlow.rotation.y = Math.PI / 2;
  scene.add(sweep, sweepGlow);

  let ep = null;
  let lanes = [];
  let bounds = { x0: 0, x1: 1, z0: 0, z1: 1, cx: 0, cz: 0 };
  let overview = { target: new THREE.Vector3(), pos: camera.position.clone() };
  let tween = null;
  let needsFit = false;
  let focused = null;
  let lastT = 0;
  let lastNow = performance.now();
  let sweepAnim = 1;
  const clickCbs = [];
  const raycaster = new THREE.Raycaster();
  const fillColor = new THREE.Color();
  const cOk = new THREE.Color();
  const cWarn = new THREE.Color();
  const cFail = new THREE.Color();

  function applyPalette() {
    const look = LOOK[pal.theme];
    scene.background = new THREE.Color(pal.bg);
    scene.fog = new THREE.Fog(pal.bg, 26, 70);
    hemi.color.set(look.hemiSky);
    hemi.groundColor.set(look.hemiGround);
    hemi.intensity = look.hemi;
    sun.intensity = look.sun;
    grid.material.color.set(pal.grid);
    grid.material.opacity = look.grid ?? 0.55;
    bloom.strength = look.bloom;
    bloom.enabled = look.bloom > 0;
    cOk.set(pal.ok);
    cWarn.set(pal.warn);
    cFail.set(pal.fail);
    sweep.material.color.set(pal.theme === "dark" ? 0xffffff : 0x3b4a60);
    sweepGlow.material.color.set(pal.theme === "dark" ? 0xcfe3ff : 0x7d8ca3);
  }
  applyPalette();

  /** Colour of a fill at level x (d / delta): ok -> warn at 0.6 -> fail at 1. */
  function ramp(x, out) {
    const v = Math.max(0, Math.min(1, x));
    if (v < 0.6) return out.copy(cOk).lerp(cWarn, v / 0.6);
    return out.copy(cWarn).lerp(cFail, (v - 0.6) / 0.4);
  }

  function disposeLanes() {
    for (const ln of lanes) {
      ln.group.traverse((o) => {
        if (o.isCSS2DObject && o.element.parentNode) o.element.parentNode.removeChild(o.element);
        if (o.geometry) o.geometry.dispose();
        if (o.material) [].concat(o.material).forEach((m) => m.dispose());
      });
      floor.remove(ln.group);
    }
    lanes = [];
  }

  function buildLane(i, info, K, n) {
    const color = new THREE.Color(pal.lanes[i % 6]);
    const width = Math.max(K * MOD_GAP + 2.4, 7.4);    // short lines get a longer conveyor, not wider gaps
    const x0 = -width / 2;
    const modX = (k) => (k - (K - 1) / 2) * MOD_GAP - 0.25;
    const look = LOOK[pal.theme];
    const metal = look.metal;
    const z = (i - (n - 1) / 2) * LANE_GAP;
    const group = new THREE.Group();
    group.position.set(0, 0, z);
    floor.add(group);

    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(width + 1.6, 3.4),
      new THREE.MeshBasicMaterial({ map: shadowTex, transparent: true, depthWrite: false, opacity: pal.theme === "dark" ? 0.9 : 0.5 }));
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = 0.002;
    const platform = new THREE.Mesh(new RoundedBoxGeometry(width, PLAT_TOP, 2.3, 3, 0.1),
      new THREE.MeshStandardMaterial({ color: look.platform || pal.panel2, roughness: 0.8, metalness: 0.15 }));
    platform.position.y = PLAT_TOP / 2;
    platform.userData.lane = i;
    const strip = new THREE.Mesh(new THREE.BoxGeometry(width - 0.3, 0.05, 0.07),
      new THREE.MeshBasicMaterial({ color, toneMapped: false }));
    strip.position.set(0, PLAT_TOP - 0.06, 1.16);
    const belt = new THREE.Mesh(new THREE.PlaneGeometry(width - 0.5, 1.25),
      new THREE.MeshStandardMaterial({ map: beltTex.clone(), roughness: 1, metalness: 0 }));
    belt.material.map.repeat.set((width - 0.5) / 1.2, 1);
    belt.material.map.needsUpdate = true;
    belt.rotation.x = -Math.PI / 2;
    belt.position.y = PLAT_TOP + 0.003;
    group.add(shadow, platform, strip, belt);

    const mods = [];
    for (let k = 0; k < K; k++) {
      const m = new THREE.Group();
      m.position.set(modX(k), PLAT_TOP, 0);
      const base = new THREE.Mesh(new RoundedBoxGeometry(MOD_W + 0.16, BASE_H, MOD_D + 0.16, 2, 0.03),
        new THREE.MeshStandardMaterial({ color: metal, roughness: 0.5, metalness: look.metalness - 0.05 }));
      base.position.y = BASE_H / 2;
      const body = new THREE.Group();
      body.position.y = BASE_H;
      const shell = new THREE.Mesh(new RoundedBoxGeometry(MOD_W, MOD_H, MOD_D, 3, 0.08),
        new THREE.MeshStandardMaterial({ color: pal.text, transparent: true, opacity: look.shellOpacity,
                                         roughness: look.shellRough, metalness: 0.1, depthWrite: false }));
      shell.position.y = MOD_H / 2;
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(MOD_W, MOD_H, MOD_D)),
        new THREE.LineBasicMaterial({ color: pal.text2, transparent: true, opacity: look.edgeOpacity }));
      edges.position.y = MOD_H / 2;
      const cap = new THREE.Mesh(new RoundedBoxGeometry(MOD_W + 0.05, 0.08, MOD_D + 0.05, 2, 0.03),
        new THREE.MeshStandardMaterial({ color: metal, roughness: 0.4, metalness: look.metalness + 0.05 }));
      cap.position.y = MOD_H + 0.04;
      const fillGeo = new THREE.BoxGeometry(MOD_W - 2 * FILL_IN, 1, MOD_D - 2 * FILL_IN);
      fillGeo.translate(0, 0.5, 0);
      const fill = new THREE.Mesh(fillGeo, new THREE.MeshStandardMaterial({ color: pal.ok, emissive: pal.ok,
        emissiveIntensity: 0.25, roughness: 0.35, metalness: 0.05 }));
      fill.position.y = 0.08;
      const thU = rectLoop(MOD_W + 0.14, MOD_D + 0.14, false, pal.text);
      const thL = rectLoop(MOD_W + 0.14, MOD_D + 0.14, true, pal.text2);
      thU.visible = thL.visible = false;
      const select = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(MOD_W + 0.12, MOD_H + 0.12, MOD_D + 0.12)),
        new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, toneMapped: false }));
      select.position.y = MOD_H / 2;
      body.add(shell, edges, cap, fill, thU, thL, select);
      const ripple = new THREE.Mesh(new THREE.RingGeometry(0.62, 0.7, 48),
        new THREE.MeshBasicMaterial({ color: pal.text, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
      ripple.rotation.x = -Math.PI / 2;
      ripple.position.y = 0.01;
      const pop = new CSS2DObject(el("cost-pop mono"));
      pop.position.set(0, MOD_H + 0.5, 0);
      pop.visible = false;
      body.add(pop);
      m.add(base, body, ripple);
      if (i === 0) {
        const tag = new CSS2DObject(el("comp-tag mono", `C${k + 1}`));
        tag.position.set(0, MOD_H + 0.55, -0.2);
        body.add(tag);
      }
      group.add(m);
      mods.push({ group: m, body, fill, thU, thL, select, ripple, pop, pulse: 0, rippleA: 1, dropA: 1, popA: 1, popText: "" });
    }

    const beaconX = -x0 - 0.55;
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.9, 12),
      new THREE.MeshStandardMaterial({ color: metal, roughness: 0.4, metalness: look.metalness + 0.05 }));
    pole.position.set(beaconX, PLAT_TOP + 0.45, -0.75);
    const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.17, 24, 16),
      new THREE.MeshStandardMaterial({ color: pal.ok, emissive: pal.ok, emissiveIntensity: 2.2, toneMapped: false }));
    lamp.position.set(beaconX, PLAT_TOP + 1.0, -0.75);
    group.add(pole, lamp);

    const left = el("lane-tag");
    left.innerHTML = `<span class="lane-swatch" style="background:${pal.lanes[i % 6]}"></span>`
      + `<span class="lane-no mono">${i + 1}</span><span class="lane-name">${esc(info.label)}</span>`
      + (info.trained_on ? `<span class="chip">${esc(info.trained_on)}</span>` : "");
    const tagL = new CSS2DObject(left);
    tagL.center.set(1, 0.5);
    tagL.position.set(x0 - 0.25, PLAT_TOP + 0.2, 0);
    const right = el("lane-status");
    right.innerHTML = `<span class="lane-cost mono"></span><span class="lane-state"></span>`;
    const tagR = new CSS2DObject(right);
    tagR.center.set(0, 0.5);
    tagR.position.set(-x0 + 0.25, PLAT_TOP + 0.2, 0);
    group.add(tagL, tagR);

    return { group, platform, strip, belt, lamp, mods, left, right, cost: right.firstChild, state: right.lastChild,
             costText: "", stateText: "", beltX: 0, width, x0, z, down: false };
  }

  /** Camera framing the platforms within hz of depth zc: the closest distance along CAM_DIR at which they fit the
   *  free part of the stage (pixels left for the lane labels, the question card and the player bar), then a pan that
   *  centres them there. */
  function frame(zc, hz) {
    const W = Math.max(1, host.clientWidth);
    const H = Math.max(1, host.clientHeight);
    const m = safeArea ? safeArea() : { top: 200, bottom: 90 };
    const lw = Math.max(160, ...lanes.map((ln) => ln.left.offsetWidth || 0));
    const rw = Math.max(90, ...lanes.map((ln) => ln.right.offsetWidth || 0));
    const win = { x0: -1 + (2 * (lw + 24)) / W, x1: 1 - (2 * (rw + 24)) / W,
                  y0: -1 + (2 * (m.bottom + 12)) / H, y1: 1 - (2 * (m.top + 12)) / H };
    const hx = lanes[0].width / 2;
    const corners = [];
    for (const x of [-hx, hx]) for (const y of [0, PLAT_TOP + MOD_H + 0.75]) for (const z of [zc - hz, zc + hz]) corners.push(new THREE.Vector3(x, y, z));
    const cam = camera.clone();
    const target = new THREE.Vector3(0, 0.8, zc);
    const box = (dist) => {
      cam.position.copy(CAM_DIR).multiplyScalar(dist).add(target);
      cam.lookAt(target);
      cam.updateMatrixWorld();
      const b = { x0: Infinity, x1: -Infinity, y0: Infinity, y1: -Infinity };
      for (const c of corners) {
        const p = c.clone().project(cam);
        b.x0 = Math.min(b.x0, p.x); b.x1 = Math.max(b.x1, p.x);
        b.y0 = Math.min(b.y0, p.y); b.y1 = Math.max(b.y1, p.y);
      }
      return b;
    };
    let dist = 30;
    for (let pass = 0; pass < 3; pass++) {
      let lo = 2;
      let hi = 400;
      for (let it = 0; it < 40; it++) {
        const mid = (lo + hi) / 2;
        const b = box(mid);
        if (b.x1 - b.x0 <= win.x1 - win.x0 && b.y1 - b.y0 <= win.y1 - win.y0) hi = mid;
        else lo = mid;
      }
      dist = hi;
      const b = box(dist);
      const halfH = Math.tan(THREE.MathUtils.degToRad(FOV / 2)) * dist;
      const right = new THREE.Vector3(1, 0, 0).applyQuaternion(cam.quaternion);
      const up = new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion);
      target.addScaledVector(right, ((b.x0 + b.x1) / 2 - (win.x0 + win.x1) / 2) * halfH * camera.aspect);
      target.addScaledVector(up, ((b.y0 + b.y1) / 2 - (win.y0 + win.y1) / 2) * halfH);
    }
    return { target, pos: CAM_DIR.clone().multiplyScalar(dist).add(target), dist };
  }

  /** A focused line: the same framing for its platform alone, so its labels stay on screen and below the card. */
  const focusFrame = (i) => frame(lanes[i].z, 1.15);

  /** Overview camera over every platform; a focused line keeps its own framing. */
  function fit() {
    if (!lanes.length) return;
    const all = frame(0, ((lanes.length - 1) * LANE_GAP + 2.3) / 2);
    overview = { target: all.target, pos: all.pos };
    scene.fog.near = all.dist * LOOK[pal.theme].fogNear;
    scene.fog.far = all.dist * LOOK[pal.theme].fogFar;
    controls.minDistance = 3;
    controls.maxDistance = all.dist * 2.2;
    if (tween) return;
    const f = focused != null && lanes[focused] ? focusFrame(focused) : overview;
    controls.target.copy(f.target);
    camera.position.copy(f.pos);
  }

  function goTo(target, pos, ms = 650) {
    if (ms <= 0) {
      tween = null;
      controls.target.copy(target);
      camera.position.copy(pos);
      return;
    }
    tween = { t0: performance.now(), ms, fromT: controls.target.clone(), fromP: camera.position.clone(), toT: target, toP: pos };
  }

  function setEpisode(next) {
    const keep = ep && next && ep.lanes.length === next.lanes.length && ep.scenario.K === next.scenario.K
      && ep.lanes.every((l, i) => l.key === next.lanes[i].key);
    ep = next;
    if (!keep) {
      disposeLanes();
      if (!ep) return;
      const n = ep.lanes.length;
      const K = ep.scenario.K;
      lanes = ep.lanes.map((info, i) => buildLane(i, info, K, n));
      needsFit = true;
      fit();
      sweep.scale.z = (n - 1) * LANE_GAP + 2.6;
      sweepGlow.scale.x = 1;
      sweepGlow.scale.y = 1;
      sweepGlow.geometry.dispose();
      sweepGlow.geometry = new THREE.PlaneGeometry((n - 1) * LANE_GAP + 2.6, 2.2);
      bounds = { x0: lanes[0].x0 + 0.6, x1: -lanes[0].x0 - 0.6 };
      if (focused != null && focused < n) focusLane(focused, 0);
      else focused = null;
    }
  }

  function thresholds(i, j) {
    const meta = ep.lanes[i].meta || {};
    const ex = ep.steps[j].lanes[i].explain;
    if (ex && ex.theta_U) return { L: ex.theta_L, U: ex.theta_U };
    if (meta.theta_U) return { L: meta.theta_L, U: meta.theta_U };
    return null;
  }

  function onEvent(e) {
    if (e.type === "shock") {
      lanes.forEach((ln, i) => {
        if (ln.down || (e.lane != null && e.lane !== i)) return;
        ln.mods.forEach((m, k) => {
          if (e.shared || e.comp === k) {
            m.pulse = 1;
            m.rippleA = 0;
          }
        });
      });
    } else if (e.type === "replace") {
      const m = lanes[e.lane]?.mods[e.comp];
      if (!m) return;
      m.dropA = 0;
      const L = ep.steps[e.j].lanes[e.lane];
      if (L.replace.indexOf(1) === e.comp) {      // one cost label per visit: the visit's replacement cost
        m.popA = 0;
        m.popText = `−${Math.round(L.cost.R)}`;
      }
    } else if (e.type === "inspection") {
      sweepAnim = 0;
    }
  }

  function render(t, events = []) {
    const now = performance.now();
    const dt = Math.min(0.1, (now - lastNow) / 1000);
    lastNow = now;
    if (tween) {
      const p = Math.min(1, (now - tween.t0) / tween.ms);
      const e = 1 - Math.pow(1 - p, 3);
      controls.target.lerpVectors(tween.fromT, tween.toT, e);
      camera.position.lerpVectors(tween.fromP, tween.toP, e);
      if (p >= 1) tween = null;
    }
    controls.update();
    if (ep && lanes.length) {
      for (const e of events) onEvent(e);
      const loc = locate(ep, t);
      const dT = Math.max(0, Math.min(1, t - lastT));
      lastT = t;
      const pulseClock = 0.5 + 0.5 * Math.sin(now * 0.009);
      lanes.forEach((ln, i) => {
        const st = levelsAt(ep, i, t);
        const step = ep.steps[loc.j].lanes[i];
        const th = thresholds(i, loc.j);
        ln.down = st.down;
        if (!st.down) ln.beltX -= dT * 3.2;
        ln.belt.material.map.offset.x = ln.beltX;
        ln.mods.forEach((m, k) => {
          const lv = st.levels[k];
          m.fill.scale.y = Math.max(0.004, Math.min(lv, 1)) * FILL_H;
          ramp(lv, fillColor);
          m.fill.material.color.copy(fillColor);
          m.fill.material.emissive.copy(fillColor);
          m.pulse = Math.max(0, m.pulse - dt * 4.5);
          m.rippleA = Math.min(1, m.rippleA + dt * 1.8);
          m.dropA = Math.min(1, m.dropA + dt * 1.5);
          m.popA = Math.min(1, m.popA + dt * 0.7);
          const failGlow = st.failed[k] ? 0.5 + 0.9 * pulseClock : 0;
          const decide = loc.phase === "decide" && step.replace[k];
          const p = decide ? loc.u / DECISION : 1;
          const dropDet = decide ? Math.sin(Math.PI * p) : 0;
          const dropRt = m.dropA < 1 ? Math.sin(Math.PI * m.dropA) : 0;
          const drop = Math.max(dropDet, dropRt);
          m.body.position.y = BASE_H - 0.55 * drop;
          m.fill.material.emissiveIntensity = LOOK[pal.theme].glow + 1.3 * m.pulse + failGlow + 1.2 * drop;
          m.select.material.opacity = decide ? 0.9 : 0;
          const r = m.rippleA < 1 ? m.rippleA : 0;
          m.ripple.material.opacity = r ? (1 - r) * 0.7 : 0;
          m.ripple.scale.setScalar(1 + r * 1.3);
          const first = decide && step.replace.indexOf(1) === k;
          const showPop = first || m.popA < 1;
          m.pop.visible = showPop;
          if (showPop) {
            const a = first ? p * 0.3 : m.popA;
            if (first) m.popText = `−${Math.round(step.cost.R)}`;
            if (m.pop.element.textContent !== m.popText) m.pop.element.textContent = m.popText;
            m.pop.position.y = MOD_H + 0.45 + a * 0.9;
            m.pop.element.style.opacity = String(first ? 1 : Math.max(0, 1 - a * a));
          }
          if (th) {
            m.thU.visible = m.thL.visible = true;
            m.thU.position.y = 0.08 + th.U[k] * FILL_H;
            m.thL.position.y = 0.08 + th.L[k] * FILL_H;
            m.thL.visible = Math.abs(th.L[k] - th.U[k]) > 1e-6;
          } else {
            m.thU.visible = m.thL.visible = false;
          }
        });
        ln.lamp.material.color.set(st.down ? pal.fail : pal.ok);
        ln.lamp.material.emissive.set(st.down ? pal.fail : pal.ok);
        ln.lamp.material.emissiveIntensity = (st.down ? 1.4 + 2.2 * pulseClock : 1.8) * LOOK[pal.theme].lamp;
        const c = costsUpTo(ep, i, t);
        const costText = t > 0 ? c.costRate.toFixed(3) : "—";
        if (costText !== ln.costText) {
          ln.cost.textContent = costText;
          ln.costText = costText;
        }
        const stateText = st.down ? "down" : "run";
        if (stateText !== ln.stateText) {
          ln.state.className = `lane-state is-${stateText}`;
          ln.state.innerHTML = "<i></i><span></span>";   // the word comes from CSS, in the page's language
          ln.stateText = stateText;
        }
        ln.right.classList.toggle("is-dim", focused != null && focused !== i);
        ln.left.classList.toggle("is-dim", focused != null && focused !== i);
        ln.left.classList.toggle("is-focus", focused === i);
      });
      // Inspection sweep: follows t inside the decision phase, or replays briefly in real time.
      sweepAnim = Math.min(1, sweepAnim + dt * 1.6);
      const a = loc.phase === "decide" ? loc.u / DECISION : sweepAnim < 1 ? sweepAnim : null;
      if (a != null) {
        const x = bounds.x0 + (bounds.x1 - bounds.x0) * a;
        const op = Math.sin(Math.PI * a);
        sweep.position.set(x, PLAT_TOP + 1.1, 0);
        sweepGlow.position.set(x, PLAT_TOP + 1.1, 0);
        sweep.material.opacity = (pal.theme === "dark" ? 0.45 : 0.35) * op;
        sweepGlow.material.opacity = (pal.theme === "dark" ? 0.05 : 0.07) * op;
      } else {
        sweep.material.opacity = 0;
        sweepGlow.material.opacity = 0;
      }
    }
    composer.render();
    labels.render(scene, camera);
    if (needsFit && lanes.length && lanes[0].left.offsetWidth) {   // labels are in the DOM now: fit to their real size
      needsFit = false;
      fit();
    }
  }

  function setTheme() {
    pal = readPalette();
    applyPalette();
    beltTex.dispose();
    beltTex = beltTexture(pal);
    const cur = ep;
    ep = null;
    setEpisode(cur);
  }

  function focusLane(i, ms = 650) {
    if (i != null && !lanes.length) {   // no lines yet: setEpisode applies it once they are built
      focused = i;
      return;
    }
    focused = i;
    if (i == null || !lanes[i]) {
      focused = null;
      goTo(overview.target.clone(), overview.pos.clone(), ms);
      return;
    }
    const f = focusFrame(i);
    goTo(f.target, f.pos, ms);
  }

  /** Back to the framed view after orbiting: the focused line's framing, else the overview. */
  function resetView(ms = 650) {
    if (!lanes.length) return;
    const f = focused != null && lanes[focused] ? focusFrame(focused) : overview;
    goTo(f.target.clone(), f.pos.clone(), ms);
  }

  let down = null;
  const onDown = (e) => { down = { x: e.clientX, y: e.clientY }; };
  const onUp = (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
    const r = labels.domElement.getBoundingClientRect();
    const v = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(v, camera);
    const hit = raycaster.intersectObjects(lanes.map((ln) => ln.platform), false)[0];
    const i = hit ? hit.object.userData.lane : null;
    clickCbs.forEach((cb) => cb(i));
  };
  labels.domElement.addEventListener("pointerdown", onDown);
  labels.domElement.addEventListener("pointerup", onUp);

  function resize() {
    const w = Math.max(1, host.clientWidth);
    const h = Math.max(1, host.clientHeight);
    renderer.setSize(w, h);
    composer.setSize(w, h);
    bloom.resolution.set(w / 2, h / 2);
    labels.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    fit();
  }
  const ro = new ResizeObserver(resize);
  ro.observe(host);
  resize();
  if (theme) setTheme(theme);

  return {
    setEpisode,
    render,
    setTheme,
    focusLane,
    resetView,
    onLaneClick(cb) { clickCbs.push(cb); },
    resize,
    dispose() {
      ro.disconnect();
      disposeLanes();
      controls.dispose();
      composer.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.domElement.remove();
    },
  };
}
