// Thin client for the simulator server (simulator/server.py).

export class ApiError extends Error {
  constructor(status, body) {
    super(body?.detail || body?.error || `HTTP ${status}`);
    this.status = status;
    this.body = body || {};
  }
}

async function request(path, init) {
  let r;
  try {
    r = await fetch(path, init);
  } catch (e) {
    throw new ApiError(0, { error: "offline", detail: String(e) });
  }
  let body = null;
  try {
    body = await r.json();
  } catch {
    body = null;
  }
  if (!r.ok) throw new ApiError(r.status, body);
  return body;
}

const q = (o) => new URLSearchParams(o).toString();
const post = (body) => ({ method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });

export const getPresets = () => request("/api/presets");
export const getScenarios = () => request("/api/scenarios");
export const getMethods = (sc) => request(`/api/methods?${q({ scenario: sc })}`);
export const getPresetMethods = (preset, sc) => request(`/api/preset_methods?${q({ preset, scenario: sc })}`);
export const postEpisode = ({ scenario, methods, seed }) => request("/api/episode", post({ scenario, methods, seed }));
export const solveDP = (sc) => request("/api/dp/solve", post({ scenario: sc }));
export const dpStatus = (sc) => request(`/api/dp/status?${q({ scenario: sc })}`);
export const getPareto = (sc) => request(`/api/pareto/${encodeURIComponent(sc)}`);
export const getAcquisition = () => request("/api/info/acquisition");

export function uploadModel(qFile, cfgFile) {
  const form = new FormData();
  form.append("q_pt", qFile);
  form.append("config_json", cfgFile);
  return request("/api/upload", { method: "POST", body: form });
}

/** Start a batch run; onMessage gets every server message (start, progress, done, cancelled, error). */
export function openBatch(params, onMessage) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/api/batch`);
  let finished = false;
  ws.onopen = () => ws.send(JSON.stringify(params));
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (["done", "cancelled", "error"].includes(m.type)) finished = true;
    onMessage(m);
  };
  ws.onclose = () => {
    if (!finished) onMessage({ type: "error", error: "connection", detail: "The batch connection closed early." });
    finished = true;
  };
  return {
    cancel() {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "cancel" }));
    },
    close() {
      finished = true;
      ws.close();
    },
  };
}
