"""Pydantic request models for the gateway's own (non-OpenAI) endpoints. /v1/chat/completions is validated manually and passed through unchanged."""
from typing import Optional, Dict, Any, List, Literal
from pydantic import BaseModel, Field


class FrameRequest(BaseModel):
    source_id: str = Field(..., pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    task_type: Optional[Literal["camera", "printer"]] = None      # defaults to the client's class
    image: str = Field(..., description="data: URL or raw base64 of a JPEG/PNG snapshot")
    kind: Optional[Literal["patrol", "event"]] = None
    prompt: Optional[str] = Field(None, max_length=2000)
    max_tokens: Optional[int] = Field(None, ge=1, le=2048)
    force: bool = False                                          # skip the motion gate
    ttl_s: Optional[float] = Field(None, gt=0, le=3600)
    roi: Optional[List[float]] = Field(None, min_length=4, max_length=4)    # normalised [x0,y0,x1,y1] region compared by the CPU pre-processor


class AdminParams(BaseModel):
    max_queue: Optional[int] = Field(None, ge=1, le=256)
    interactive_grace_s: Optional[float] = Field(None, ge=0, le=300)
    mode: Optional[Literal["agent", "balanced", "vision"]] = None
    mode_params: Optional[Dict[str, Dict[str, float]]] = None    # mode -> {max_gap_s|budget_frac|budget_window_s|defer_p0_queue|p0_wait_cap_s|grace_s|suspect_cooldown_s: value}
    starvation_s: Optional[float] = Field(None, ge=10, le=3600)
    aging_p2_s: Optional[float] = Field(None, ge=10, le=3600)
    aging_p3_s: Optional[float] = Field(None, ge=10, le=3600)
    client_rpm: Optional[Dict[str, int]] = None                  # client_id -> rpm (1..600)
    client_max_queued: Optional[Dict[str, int]] = None           # client_id -> 1..32
