"""本地 Web UI：统一 Runner、实时事件及受限文件访问。"""

import asyncio
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from opendetectrl.core.specs import ExperimentSpec
from opendetectrl.experiments.artifacts import ArtifactStore, canonical
from opendetectrl.experiments.config import redact_message, reject_secrets


def create_app(root="runs", runner_factory=None):
    try:
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import HTMLResponse, StreamingResponse
        from starlette.middleware.trustedhost import TrustedHostMiddleware
    except ImportError as error:
        raise ImportError("Web UI 需要 server extra") from error
    from opendetectrl.experiments.runner import ExperimentRunner

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    workspace = Path(__file__).parents[3].resolve()
    app = FastAPI(title="OpenDetectRL", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    executor = ThreadPoolExecutor(max_workers=1)
    jobs = {}
    registry = ArtifactStore(root)
    job_lock = threading.RLock()
    app.state.jobs = jobs

    def persist(job):
        job["updated"] = time.time()
        registry.save_run({k: v for k, v in job.items() if k not in ("runner", "future", "store")})

    def job_store(job):
        return job.get("store") or ArtifactStore(root / job["id"])

    @app.middleware("http")
    async def local_origin(request, call_next):
        origin = request.headers.get("origin")
        if request.method in ("POST", "PUT", "DELETE") and origin:
            parsed = urlparse(origin)
            if parsed.netloc != request.headers.get("host"):
                from starlette.responses import JSONResponse

                return JSONResponse({"detail": "跨源任务请求被拒绝"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'"
        )
        return response

    def validate_web(config):
        reject_secrets(config)
        from opendetectrl.core.config import CACHE_ROOT, MODEL_CACHE_DIR

        allowed_roots = [
            workspace,
            root,
            Path(CACHE_ROOT).resolve(),
            Path(MODEL_CACHE_DIR).resolve(),
        ]
        forbidden = {
            "python",
            "worker_python",
            "command",
            "shell",
            "entrypoint",
            "trust_remote_code",
            "allow_download",
            "use_openai",
        }
        path_keys = {
            "path",
            "artifact",
            "model_path",
            "checkpoint_path",
            "resume_checkpoint",
            "threshold_artifact",
            "algorithm_config",
            "database_path",
            "lease_directory",
        }

        def check(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in forbidden and item not in (False, None):
                        raise ValueError("Web UI 不允许配置可执行代码或外部 Python 环境")
                    if key == "local_files_only" and item is not True:
                        raise ValueError("Web UI 默认仅使用本地模型")
                    if key == "backend" and item == "openai":
                        raise ValueError("Web UI 不发起付费／远程生成请求")
                    if isinstance(item, str) and (
                        key in path_keys
                        or (
                            key == "name"
                            and (item.startswith(("/", "./", "../")) or Path(item).exists())
                        )
                    ):
                        candidate = Path(item).resolve()
                        if not any(candidate.is_relative_to(base) for base in allowed_roots):
                            raise ValueError("Web 文件访问限于项目、运行目录及配置的模型／数据缓存")
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        check(config)
        spec = ExperimentSpec.from_dict(config)
        if spec.data.path:
            path = Path(spec.data.path).resolve()
            if not path.is_relative_to(workspace) and not path.is_relative_to(root):
                raise ValueError("Web 自定义数据只能来自项目或运行目录")
        if spec.data.format == "hf":
            raise ValueError("HF 数据下载请在 CLI 中显式执行")
        if spec.options.get("backend") == "openai":
            raise ValueError("付费／远程生成请在 CLI 中显式执行，Web 默认不发起外部请求")
        return spec

    def submit(spec, job_id=None):
        with job_lock:
            job_id = job_id or uuid.uuid4().hex
            old = jobs.get(job_id)
            if old and (
                old["state"] not in ("interrupted", "cancelled", "fail", "needs_setup")
                or old.get("future") is not None
                and not old["future"].done()
            ):
                raise HTTPException(409, "仅可恢复已停止的失败、中断或取消任务")
            spec.output_dir = str(root / job_id)
            runner = runner_factory(spec) if runner_factory else ExperimentRunner(spec)
            if old and old["run_id"] != runner.run_id:
                raise HTTPException(409, "代码或配置已变化，不能续写原任务；请新建运行")
            job = {
                "id": job_id,
                "state": "pending",
                "runner": runner,
                "store": runner.store,
                "config": spec.to_dict(),
                "run_id": runner.run_id,
                "created": old["created"] if old else time.time(),
            }
            jobs[job_id] = job
            persist(job)

            def run():
                with job_lock:
                    if job["state"] in ("cancelled", "interrupted"):
                        return
                    job["state"] = "running"
                    persist(job)
                try:
                    report = runner.run()
                    with job_lock:
                        job["report"] = report
                        if job["state"] not in ("cancelled", "interrupted"):
                            states = {v.get("status") for v in report["results"].values()}
                            job["state"] = (
                                "cancelled"
                                if "cancelled" in states
                                else "fail"
                                if states & {"fail", "needs_setup"}
                                else "pass"
                            )
                        persist(job)
                except Exception as error:
                    with job_lock:
                        if job["state"] not in ("cancelled", "interrupted"):
                            job["state"] = "fail"
                        job["error"] = redact_message(error)
                        persist(job)

            job["future"] = executor.submit(run)
            return job_id

    @asynccontextmanager
    async def lifespan(application):
        import fcntl

        handle = (root / ".server.lock").open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RuntimeError("该运行目录已由另一 Web 服务持有，拒绝重复 worker")
        try:
            for job in registry.load_runs():
                if not re.fullmatch(r"[0-9a-f]{32}", job["id"]):
                    raise ValueError("持久任务标识符无效")
                if job["state"] in ("pending", "running"):
                    job["state"] = "interrupted"
                    persist(job)
                jobs[job["id"]] = job
            yield
        finally:
            with job_lock:
                for job in jobs.values():
                    future = job.get("future")
                    if future is not None and not future.done():
                        job["state"] = "interrupted" if job["state"] != "cancelled" else "cancelled"
                        future.cancel()
                        job["runner"].cancel(job["runner"].run_id)
                        persist(job)
            executor.shutdown(wait=True, cancel_futures=True)
            handle.close()

    app.router.lifespan_context = lifespan

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

    @app.get("/app.js")
    def script():
        from starlette.responses import Response

        return Response(
            (Path(__file__).parent / "app.js").read_text(encoding="utf-8"),
            media_type="application/javascript",
        )

    @app.get("/methods")
    def methods():
        from opendetectrl.integrations.catalog import method_catalog

        return method_catalog()

    @app.post("/runs")
    async def launch(request: Request):
        try:
            payload = await request.json()
            spec = validate_web(payload)
            job_id = submit(spec)
            return {"id": job_id}
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=422, detail=redact_message(error))

    @app.get("/runs")
    def history():
        with job_lock:
            return [
                {"id": key, "state": job["state"], "error": job.get("error")}
                for key, job in jobs.items()
            ]

    @app.get("/runs/{job_id}")
    def status(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404)
        with job_lock:
            job = jobs[job_id]
            return {
                "id": job_id,
                "state": job["state"],
                "error": job.get("error"),
                "tasks": job_store(job).tasks(),
                "created": job["created"],
                "updated": job["updated"],
            }

    @app.post("/runs/{job_id}/cancel")
    def cancel(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404)
        with job_lock:
            job = jobs[job_id]
            if job["state"] in ("pass", "fail", "needs_setup", "cancelled"):
                raise HTTPException(409, "终态任务不能改写为取消")
            job["state"] = "cancelled"
            if job.get("future") is not None:
                job["future"].cancel()
            store = job_store(job)
            store.update(job["run_id"], "cancelled")
            for task in store.tasks():
                if task["state"] in ("pending", "running"):
                    store.update(task["id"], "cancelled")
            persist(job)
            return {"state": "cancelled"}

    @app.post("/runs/{job_id}/resume")
    def resume(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404)
        with job_lock:
            return {"id": submit(validate_web(jobs[job_id]["config"]), job_id)}

    @app.get("/runs/{job_id}/events")
    async def events(job_id: str):
        if job_id not in jobs:
            raise HTTPException(404)

        async def stream():
            after = 0
            while True:
                batch = job_store(jobs[job_id]).events(after)
                for event in batch:
                    after = event["id"]
                    yield "data: " + canonical(event) + "\n\n"
                if len(batch) < 500 and jobs[job_id]["state"] not in ("pending", "running"):
                    yield "event: done\ndata: {}\n\n"
                    break
                await asyncio.sleep(0.2)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/runs/{job_id}/report", response_class=HTMLResponse)
    def report(job_id: str):
        from opendetectrl.reporting.html import render_report

        if job_id not in jobs or "report" not in jobs[job_id]:
            raise HTTPException(404)
        return render_report(jobs[job_id]["report"])

    return app
