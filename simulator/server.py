"""FastAPI app of the interactive simulator: REST for presets, methods, episodes, uploads and the exact
optimum, one WebSocket for batch runs, and the static web UI."""
from __future__ import annotations

import asyncio
import math
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from cbm.config import SCENARIOS

from . import dpcache
from .dpcache import DPCacheCold, is_cached
from .engine import batch_stream, run_lockstep, scenario_info
from .presets import PRESETS, focus_for, methods_for, public_presets
from .references import reference_values
from .registry import build_method, load_learned, method_catalog, run_meta, upload_label

WEB = Path(__file__).parent / "web"
MAX_LINES = 6
MAX_BATCH = 10_000


class ApiError(Exception):
    def __init__(self, status: int, error: str, **extra):
        super().__init__(error)
        self.status, self.body = status, {"error": error, **extra}


def _clean(x):
    """JSON-safe copy: numpy scalars to Python, NaN and infinities to None, tuples to lists."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _rows(path: Path) -> list[dict]:
    return _clean(pd.read_csv(path).to_dict("records")) if path.exists() else []


def create_app(results: Path = Path("results"), upload_root: Path | None = None) -> FastAPI:
    results = Path(results)
    upload_root = Path(upload_root or Path(tempfile.gettempdir()) / "drl4im-sim-uploads")
    uploads: dict[str, dict] = {}            # this session's uploads: id -> {"label", "scenario", "family"}
    dp_jobs: dict[str, dict] = {}            # scenario -> {"state", "t0", "elapsed", "detail"}
    dp_lock = threading.Lock()
    app = FastAPI(title="Maintenance Twin")

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return JSONResponse(e.body, status_code=e.status)

    def scenario(name) -> object:
        if not isinstance(name, str) or name not in SCENARIOS:
            raise ApiError(400, "unknown_scenario", detail=str(name))
        return SCENARIOS[name]

    def keys_of(methods) -> list[str]:
        if (not isinstance(methods, list) or not 1 <= len(methods) <= MAX_LINES
                or not all(isinstance(k, str) for k in methods) or len(set(methods)) != len(methods)):
            raise ApiError(400, "bad_request", detail=f"methods: 1 to {MAX_LINES} distinct method keys")
        return methods

    def build(key: str, sc):
        if key.startswith("upload:") and key[7:] not in uploads:
            raise ApiError(400, "unknown_method", detail=key)
        try:
            return build_method(key, sc, results, upload_root)
        except DPCacheCold:
            raise ApiError(409, "dp_cache_cold", scenario=sc.name)
        except (KeyError, FileNotFoundError):
            raise ApiError(400, "unknown_method", detail=key)
        except ValueError as e:
            raise ApiError(422, "incompatible", detail=str(e))

    # ------------------------------------------------------------------ catalog
    @app.get("/api/presets")
    def presets():
        return public_presets()

    @app.get("/api/preset_methods")
    def preset_methods(preset: str, scenario: str):
        p = next((p for p in PRESETS if p["id"] == preset), None)
        if p is None:
            raise ApiError(400, "unknown_preset", detail=preset)
        if scenario not in SCENARIOS:
            raise ApiError(400, "unknown_scenario", detail=scenario)
        return {"methods": methods_for(p, scenario, results), "focus": focus_for(p, scenario)}

    @app.get("/api/scenarios")
    def scenarios():
        names = []
        for p in PRESETS:
            names += [s for s in p["scenarios"] if s not in names]
        return [scenario_info(SCENARIOS[s]) for s in names]

    @app.get("/api/methods")
    def methods(scenario: str):
        sc = SCENARIOS.get(scenario)
        if sc is None:
            raise ApiError(400, "unknown_scenario", detail=scenario)
        return _clean(method_catalog(sc, results, uploads))

    # ------------------------------------------------------------------ simulation
    @app.post("/api/episode")
    async def episode(body: dict):
        sc = scenario(body.get("scenario"))
        keys = keys_of(body.get("methods"))
        try:
            seed = int(body.get("seed", 10_000))
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", detail="seed must be an integer")

        def work():
            ep = run_lockstep(sc, [build(k, sc) for k in keys], seed)
            ep["refs"] = reference_values(results, sc, keys)
            return _clean(ep)
        return await run_in_threadpool(work)

    @app.websocket("/api/batch")
    async def batch(ws: WebSocket):
        await ws.accept()
        try:
            req = await ws.receive_json()
        except WebSocketDisconnect:
            return
        try:
            sc = scenario(req.get("scenario"))
            keys = keys_of(req.get("methods"))
            n = req.get("n", 1000)
            if not isinstance(n, int) or not 1 <= n <= MAX_BATCH:
                raise ApiError(400, "bad_request", detail=f"n: 1 to {MAX_BATCH} episodes")
            await run_in_threadpool(lambda: [build(k, sc) for k in keys])
        except ApiError as e:
            await ws.send_json({"type": "error", **e.body})
            await ws.close()
            return
        loop, queue, stop = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

        def put(m):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, m)
            except RuntimeError:    # the event loop is gone (server shutting down)
                stop.set()

        def produce():
            try:
                for m in batch_stream(sc.name, keys, n, results=results, upload_dir=upload_root,
                                      ref=req.get("ref"), record_q=bool(req.get("record_q")), stop=stop):
                    if m["type"] == "done":
                        m["refs"] = reference_values(results, sc, keys)
                    put(_clean(m))
            except Exception as e:
                put({"type": "error", "error": "internal", "detail": f"{type(e).__name__}: {e}"})
            finally:
                put(None)

        async def listen():
            try:
                while True:
                    if (await ws.receive_json()).get("type") == "cancel":
                        stop.set()
            except Exception:       # disconnect or a malformed message: stop the run
                stop.set()

        threading.Thread(target=produce, daemon=True).start()
        listener = asyncio.create_task(listen())
        try:
            while (m := await queue.get()) is not None:
                await ws.send_json(m)
        except Exception:
            stop.set()
        finally:
            listener.cancel()
        try:
            await ws.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ uploads
    @app.post("/api/upload")
    async def upload(q_pt: UploadFile = File(...), config_json: UploadFile = File(...)):
        uid = uuid.uuid4().hex[:8]
        d = upload_root / uid
        d.mkdir(parents=True, exist_ok=True)
        (d / "q.pt").write_bytes(await q_pt.read())
        (d / "config.json").write_bytes(await config_json.read())
        try:
            meta = run_meta(upload_root, uid)
            if not isinstance(meta, dict) or meta.get("scenario") not in SCENARIOS:
                raise ValueError("config.json names no known training scenario")
            if meta.get("tabular"):
                raise ValueError("tabular agents cannot be uploaded; their Q tables live in results/")
            await run_in_threadpool(load_learned, upload_root, uid)
        except Exception as e:
            shutil.rmtree(d, ignore_errors=True)
            raise ApiError(422, "bad_upload", detail=f"{type(e).__name__}: {e}")
        uploads[uid] = {"label": upload_label(meta, uid), "scenario": meta["scenario"],
                        "family": "multicritic" if meta.get("multicritic") else "dqn"}
        sc = SCENARIOS[meta["scenario"]]
        entry = next(m for m in method_catalog(sc, results, {uid: uploads[uid]}) if m["key"] == f"upload:{uid}")
        return _clean(entry)

    # ------------------------------------------------------------------ exact optimum
    def dp_state(name: str) -> dict:
        job = dp_jobs.get(name)
        if job and job["state"] == "running":
            return {"state": "running", "elapsed": time.time() - job["t0"]}
        if is_cached(name):
            return {"state": "done", "elapsed": job["elapsed"] if job else 0.0}
        if job and job["state"] == "error":
            return {"state": "error", "elapsed": job["elapsed"], "detail": job["detail"]}
        return {"state": "cold", "elapsed": 0.0}

    def dp_scenario(name):
        sc = scenario(name)
        if sc.K != 2:
            raise ApiError(400, "bad_request", detail="the exact optimum is solved for two components only")
        return sc

    @app.post("/api/dp/solve")
    def dp_solve(body: dict):
        sc = dp_scenario(body.get("scenario"))
        with dp_lock:
            st = dp_state(sc.name)
            if st["state"] in ("running", "done"):
                return st
            job = dp_jobs[sc.name] = {"state": "running", "t0": time.time(), "elapsed": 0.0, "detail": None}

        def work():
            try:
                dpcache.solve(sc)
                job["state"] = "done"
            except Exception as e:
                job["state"], job["detail"] = "error", f"{type(e).__name__}: {e}"
            job["elapsed"] = time.time() - job["t0"]
        threading.Thread(target=work, daemon=True).start()
        return dp_state(sc.name)

    @app.get("/api/dp/status")
    def dp_status(scenario: str):
        return dp_state(dp_scenario(scenario).name)

    # ------------------------------------------------------------------ data for panels
    @app.get("/api/pareto/{name}")
    def pareto(name: str):
        sc = scenario(name)
        return {"rules": _rows(results / f"heuristic_pareto_{sc.name}.csv"),
                "agents": _rows(results / f"pareto_{sc.name}-v2.csv")}

    @app.get("/api/info/acquisition")
    def acquisition():
        return _rows(results / "acquisition_cost.csv")

    app.mount("/", StaticFiles(directory=WEB, html=True, check_dir=False), name="web")
    return app
