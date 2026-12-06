"""FastAPI Backend REST Application for CausalTwin."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from causaltwin.assistant import list_ollama_models
from .service import CausalTwinService


class WhatIfRequest(BaseModel):
    """Payload for What-If sensitivity simulation."""

    record_pos: int = Field(ge=0)
    proposed_values: dict[str, float]
    task_name: str | None = None


class FaultInjectionRequest(BaseModel):
    """Payload for on-demand automated fault injection."""

    fault_type: str = "spike_outliers"
    severity: float = Field(default=0.5, ge=0.0, le=5.0)
    target_channel: str | None = None
    task_name: str | None = None


class CsvUploadRequest(BaseModel):
    """Payload for custom CSV ingestion from the browser or CLI."""

    filename: str = Field(min_length=1, max_length=260)
    csv_text: str = Field(min_length=1)
    dataset_name: str | None = Field(default=None, max_length=120)
    target_column: str | None = None
    time_column: str | None = None
    data_origin_type: str = "user_uploaded_csv"
    baseline_mode: str = "auto"


class AssistantRequest(BaseModel):
    """Payload for Module 13 Grounded Industrial AI Assistant."""

    dataset_id: str
    question: str = Field(min_length=1, max_length=1000)
    task_name: str | None = None
    record_pos: int | None = Field(default=None, ge=0)
    model_name: str | None = None
    history: list[dict[str, str]] | None = None
    use_ollama: bool = True


def create_app(project_root: Path | None = None) -> FastAPI:
    """Create and configure the CausalTwin FastAPI application."""
    service = CausalTwinService(project_root=project_root)

    api = FastAPI(
        title="CausalTwin Industrial Intelligence API",
        version="0.1.0",
        description="Scientifically grounded predictive maintenance, fault diagnosis, and causal discovery API.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.middleware("http")
    async def no_cache_frontend_assets(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response
    api.state.service = service

    def _handle_lookup_errors(exc: Exception) -> HTTPException:
        if isinstance(exc, KeyError):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, FileNotFoundError):
            return HTTPException(status_code=503, detail=str(exc))
        if isinstance(exc, (ValueError, IndexError)):
            return HTTPException(status_code=400, detail=str(exc))
        return HTTPException(status_code=500, detail=str(exc))

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        datasets = service.list_datasets_payload()
        loaded_ids = [
            d["dataset_id"] for d in datasets if d["is_loaded"] and not d.get("is_custom")
        ]
        return {
            "status": "ok",
            "project": "CausalTwin",
            "registered_datasets": len(datasets),
            "loaded_datasets": loaded_ids,
            "promotion_policy": service.get_promotion_decisions(),
        }

    @api.get("/api/datasets")
    def list_datasets() -> dict[str, Any]:
        return {"datasets": service.list_datasets_payload()}

    @api.post("/api/datasets/upload")
    def upload_csv_dataset(req: CsvUploadRequest) -> dict[str, Any]:
        try:
            return service.upload_custom_csv(
                csv_text=req.csv_text,
                filename=req.filename,
                dataset_name=req.dataset_name,
                target_column=req.target_column,
                time_column=req.time_column,
                data_origin_type=req.data_origin_type,
                baseline_mode=req.baseline_mode,
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.delete("/api/datasets/{dataset_id}")
    def delete_custom_dataset(dataset_id: str) -> dict[str, Any]:
        try:
            service.delete_custom_dataset(dataset_id)
            return {"status": "deleted", "dataset_id": dataset_id}
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/overview/{dataset_id}")
    def get_overview(
        dataset_id: str,
        task_name: str | None = Query(default=None),
        record_pos: int | None = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        try:
            return service.get_overview(dataset_id, task_name=task_name, record_pos=record_pos)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/monitoring/{dataset_id}/summary")
    def get_monitoring_summary(dataset_id: str) -> dict[str, Any]:
        try:
            return service.get_monitoring_summary(dataset_id)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/monitoring/{dataset_id}/record/{record_pos}")
    def get_monitoring_record(dataset_id: str, record_pos: int) -> dict[str, Any]:
        try:
            return service.get_record_assessment(dataset_id, record_pos)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/monitoring/{dataset_id}/trends")
    def get_monitoring_trends(
        dataset_id: str,
        channels: str | None = Query(default=None, description="Comma-separated channel names"),
        hydraulic_cycle_id: int | None = Query(default=None, ge=1, le=2205),
        tep_fault_id: int = Query(default=4, ge=0, le=21),
        tep_split: str = Query(default="test"),
        ai4i_limit: int = Query(default=300, ge=10, le=2000),
    ) -> dict[str, Any]:
        try:
            ch_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None
            return service.get_trends(
                dataset_id,
                channels=ch_list,
                hydraulic_cycle_id=hydraulic_cycle_id,
                tep_fault_id=tep_fault_id,
                tep_split=tep_split,
                ai4i_limit=ai4i_limit,
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/prediction/{dataset_id}")
    def get_prediction(
        dataset_id: str, task_name: str | None = Query(default=None)
    ) -> dict[str, Any]:
        try:
            return service.get_prediction_summary(dataset_id, task_name=task_name)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/prediction/{dataset_id}/explain/{record_pos}")
    def explain_prediction_record(
        dataset_id: str,
        record_pos: int,
        task_name: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            return service.explain_record(dataset_id, record_pos, task_name=task_name)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/diagnosis/{dataset_id}")
    def get_diagnosis(dataset_id: str) -> dict[str, Any]:
        try:
            return service.get_diagnosis_report(dataset_id)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/causal/transfer")
    def get_cross_machine_transfer() -> dict[str, Any]:
        try:
            return service.get_cross_machine_transfer()
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/causal/{dataset_id}")
    def get_causal(
        dataset_id: str,
        regime: str | None = Query(default=None),
        fault_id: int | None = Query(default=None, ge=0, le=21),
    ) -> dict[str, Any]:
        try:
            return service.get_causal_graph(dataset_id, regime=regime, fault_id=fault_id)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/whatif/{dataset_id}/controls")
    def get_whatif_controls(
        dataset_id: str,
        task_name: str | None = Query(default=None),
        record_pos: int | None = Query(default=None, ge=0),
    ) -> dict[str, Any]:
        try:
            return service.get_whatif_controls(dataset_id, task_name=task_name, record_pos=record_pos)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.post("/api/whatif/{dataset_id}/simulate")
    def simulate_whatif(dataset_id: str, req: WhatIfRequest) -> dict[str, Any]:
        try:
            return service.run_whatif_simulation(
                dataset_id=dataset_id,
                record_pos=req.record_pos,
                proposed_values=req.proposed_values,
                task_name=req.task_name,
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/decisions/{dataset_id}")
    def get_decisions(dataset_id: str) -> dict[str, Any]:
        try:
            return service.get_decisions_gate(dataset_id)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/benchmarking/{dataset_id}")
    def get_benchmarking(
        dataset_id: str, task_name: str | None = Query(default=None)
    ) -> dict[str, Any]:
        try:
            return service.get_benchmarking_and_robustness(dataset_id, task_name=task_name)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/drift/{dataset_id}")
    def get_drift(
        dataset_id: str, task_name: str | None = Query(default=None)
    ) -> dict[str, Any]:
        try:
            return service.get_drift_report(dataset_id, task_name=task_name)
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.post("/api/fault-injection/{dataset_id}/run")
    def run_fault_injection(dataset_id: str, req: FaultInjectionRequest) -> dict[str, Any]:
        try:
            return service.run_fault_injection(
                dataset_id,
                fault_type=req.fault_type,
                severity=req.severity,
                target_channel=req.target_channel,
                task_name=req.task_name,
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/audit/{dataset_id}/export")
    def export_audit(
        dataset_id: str,
        format: str = Query(default="json"),
        task_name: str | None = Query(default=None),
        record_pos: int | None = Query(default=None, ge=0),
    ) -> Any:
        try:
            out = service.export_audit_record(
                dataset_id, fmt=format, task_name=task_name, record_pos=record_pos
            )
            if format.lower() in ("md", "markdown"):
                return PlainTextResponse(
                    content=str(out),
                    media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{dataset_id}_audit_record.md"'},
                )
            return JSONResponse(
                content=out,
                headers={"Content-Disposition": f'attachment; filename="{dataset_id}_audit_record.json"'},
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    @api.get("/api/assistant/models")
    def get_assistant_models() -> dict[str, Any]:
        return list_ollama_models()

    @api.post("/api/assistant/ask")
    def ask_assistant(req: AssistantRequest) -> dict[str, Any]:
        try:
            return service.ask_assistant(
                dataset_id=req.dataset_id,
                question=req.question,
                task_name=req.task_name,
                record_pos=req.record_pos,
                model_name=req.model_name,
                history=req.history,
                use_ollama=req.use_ollama,
            )
        except Exception as exc:
            raise _handle_lookup_errors(exc) from exc

    frontend_dir = service.project_root / "frontend"
    if frontend_dir.exists():
        api.mount("/static", StaticFiles(directory=frontend_dir), name="static")

        @api.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

    return api


app = create_app()
