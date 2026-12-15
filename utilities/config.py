"""Basir settings.

`Settings` holds two kinds of configuration:
    * Fields: values that can change per machine, read from `env/.env` and the environment.
    * Properties: derived paths and fixed constants.

Precedence, lowest to highest: field default < env/.env file < <FIELD> env var
< BASIR_<FIELD> env var < keyword arguments.

Only what the built phases use lives here; each later phase adds its own settings.

    from utilities.config import get_settings
    settings = get_settings()
"""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from utilities.utility import parse_env_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder (under the project root) holding the settings file .env and the stack's stack.env.
ENV_DIR = "env"

# Optional environment prefix: BASIR_DEVICE overrides DEVICE.
ENV_PREFIX = "basir_"


class Settings(BaseModel):
    """Application settings for Basir."""

    model_config = ConfigDict(extra="ignore")

    app_env: str = Field(default="development", description="development, staging or production")
    device: str = Field(default="auto", description="auto, cuda, cpu or mps")
    data_dir: str | None = Field(default=None, description="Data root (default: project root)")

    # Observability: MLflow (evaluation runs) and Langfuse (runtime traces)
    mlflow_tracking_uri: str | None = Field(default=None, description="Default: SQLite in the data root")
    langfuse_public_key: str | None = Field(default=None, description="Langfuse public key")
    langfuse_secret_key: str | None = Field(default=None, description="Langfuse secret key")
    langfuse_base_url: str | None = Field(default=None, description="Langfuse URL (default: Langfuse Cloud)")

    # Orchestration: Airflow runs the pipelines (REST API /api/v2 and web UI at the same URL)
    airflow_url: str = Field(default="http://127.0.0.1:18080", description="Airflow API server and web UI")
    airflow_username: str = Field(default="admin", description="Airflow user for the REST API")
    airflow_password: str | None = Field(
        default=None, description="Its password (blank = AIRFLOW_ADMIN_PASSWORD from env/stack.env)"
    )

    # Server and UI: the services it summarises (all optional; shown as "not reachable" when down)
    grafana_url: str = Field(default="http://127.0.0.1:13000", description="Grafana, embedded on the Dashboards page")
    prometheus_url: str = Field(default="http://127.0.0.1:19090", description="Prometheus, scrapes /metrics")

    # Live ingest: per-phone queues and the GPU worker's micro-batches
    ingest_queue_size: int = Field(default=2, ge=1, description="Frames kept per phone; older ones are dropped")
    batch_max_size: int = Field(default=8, ge=1, description="Most frames per GPU batch")
    batch_max_wait_ms: float = Field(default=20.0, ge=0, description="Longest wait to fill a batch")

    # Console: the phone listener on the LAN, the live view and the live map
    ingest_host: str = Field(default="0.0.0.0", description="Interface of the phone-only listener (LAN)")
    ingest_port: int = Field(default=18001, description="Port of the phone-only listener")
    ingest_tls: bool = Field(default=True, description="HTTPS on the phone listener (phone browsers need it)")
    mlflow_embed_port: int = Field(default=18002, description="Loopback port that frames the MLflow UI")
    airflow_embed_port: int = Field(default=18003, description="Loopback port that frames the Airflow UI")
    langfuse_embed_port: int = Field(default=18004, description="Loopback port that frames the Langfuse UI")
    view_max_fps: float = Field(default=15.0, gt=0, description="Most frames/s sent to a Live view")
    map_voxel_m: float = Field(default=0.02, gt=0, description="Live map voxel size in metres")
    map_keyframe_m: float = Field(default=0.05, ge=0, description="Move this far to fuse a new keyframe")
    map_keyframe_deg: float = Field(default=5.0, ge=0, description="Or turn this many degrees")
    map_max_points: int = Field(default=2_000_000, ge=1, description="Voxels kept per live map")
    map_min_obs: int = Field(
        default=2, ge=1, le=10, description="Keyframes that must see a voxel before the live map shows it"
    )
    map_switch_keyframes: int = Field(
        default=5,
        ge=1,
        description="A colour-only phone's new tracking segment is shown once it has this many keyframes",
    )
    map_idle_ttl_s: float = Field(default=600.0, gt=0, description="Free a live map after this long without frames")
    map_max_sessions: int = Field(default=8, ge=1, description="Most live maps kept at once")
    rebuild_pause_container: str = Field(
        default="basir-llm-1", description="Container stopped while a map rebuild has the GPU ('' = none; docs/54)"
    )
    rebuild_vggt_dir: Path | None = Field(
        default=None, description="Where VGGT's code is fetched (default ~/.cache/basir/rebuild/vggt; docs/54)"
    )
    ingest_max_image_side: int = Field(default=4096, ge=1, description="Largest image width/height a phone may send")
    worker_startup_timeout_s: float = Field(default=120.0, gt=0, description="Wait this long for the GPU worker")
    token_ttl_days: float = Field(default=30.0, gt=0, description="A paired phone's token stops working after this")

    # Ask: the LLM (llama.cpp, Gemma 4) and the speech service, both in the stack's `voice` profile
    llm_provider: Literal["local", "anthropic"] = Field(
        default="local", description="Who answers Ask: the local llama.cpp server, or Claude through the Anthropic API"
    )
    anthropic_api_key: SecretStr | None = Field(default=None, description="Anthropic API key (llm_provider=anthropic)")
    anthropic_model: str = Field(
        default="claude-haiku-5-5", description="Claude model for Ask (llm_provider=anthropic)"
    )
    anthropic_timeout_s: float = Field(
        default=15.0,
        gt=0,
        description="Give up on a Claude call after this long (the local picture check keeps llm_timeout_s)",
    )
    anthropic_max_retries: int = Field(default=1, ge=0, description="Retries of a failed Claude call")
    llm_fallback_local: bool = Field(
        default=False,
        description="When Claude fails, answer with the local LLM (llm_provider=anthropic, docs/47; off by docs/58)",
    )
    llm_url: str = Field(default="http://127.0.0.1:18085", description="llama.cpp server (OpenAI-compatible API)")
    llm_model: str = Field(default="gemma-4-e4b", description="Model name sent to the LLM server (its alias)")
    llm_max_tokens: int = Field(default=400, ge=16, description="Longest answer, in tokens")
    llm_timeout_s: float = Field(default=60.0, gt=0, description="Give up on an LLM call after this long")
    speech_url: str = Field(default="http://127.0.0.1:18090", description="Speech service (Whisper + TTS)")
    ask_lang: str = Field(default="auto", pattern="^(auto|ar|en)$", description="auto, ar or en")
    ask_default_lang: str = Field(
        default="en", pattern="^(ar|en)$", description="When a question's language is unclear"
    )
    voice_ar: str = Field(default="", description="Arabic voice id (blank = the speech service's default)")
    voice_en: str = Field(default="", description="English voice id (blank = the speech service's default)")

    # Keyframe memory (Phase 1): what the camera saw, searchable by text
    perception_model: str = Field(
        default="siglip",
        pattern="^(siglip|stub)$",
        description="siglip: SigLIP 2 + Grounding DINO + OWLv2 + SAM 2; stub: none",
    )
    memory_db_url: str | None = Field(
        default=None, description="Postgres with pgvector (blank = the stack's, database basir, from env/stack.env)"
    )
    keyframe_dir: str | None = Field(
        default=None, description="Keyframe JPEGs (default ~/.local/share/basir/keyframes: keep it off the USB drive)"
    )
    keyframe_interval_s: float = Field(
        default=1.0, gt=0, description="Colour only: at most one keyframe candidate per N s"
    )
    keyframe_blur_min: float = Field(default=60.0, ge=0, description="Variance of the Laplacian below this = blurred")
    keyframe_novelty_max: float = Field(
        default=0.92, gt=0, le=1, description="Keep a keyframe only if its cosine to the last one is below this"
    )
    locate_top_k: int = Field(default=20, ge=1, description="Keyframes checked by the detector per question")
    locate_det_min: float = Field(default=0.35, gt=0, lt=1, description="Grounding DINO score that counts as seen")
    locate_first_k: int = Field(
        default=8, ge=0, description="Detect these frames first; the rest only without a confident hit (0 = all)"
    )
    locate_confident: float = Field(
        default=0.5, gt=0, lt=1, description="A first-stage detection this sure skips the second stage"
    )
    memory_idle_unload_s: float = Field(
        default=0.0, ge=0, description="Free Grounding DINO and SAM 2 after this long without a question (0 = never)"
    )
    memory_warm: bool = Field(
        default=True, description="Load and run Grounding DINO, OWLv2 and SAM 2 when the worker starts"
    )
    detector_compile: bool = Field(default=False, description="torch.compile Grounding DINO (compiled while warming)")
    estimate: bool = Field(
        default=True, description="Colour-only phones: estimate depth, pose and intrinsics on the laptop (docs/32)"
    )
    estimate_hz: float = Field(
        default=10.0,
        gt=0,
        le=15,
        description="Colour-only: frames a second tracked per phone; only keyframes (and one a second) wait for depth"
        " (docs/55)",
    )
    estimate_chain_segments: bool = Field(
        default=True,
        description="Colour-only: a new tracking segment continues from the last pose, so the whole session shares one"
        " world and directions survive a tracking drop (approximate until a merge measures it; docs/32)",
    )
    estimate_depth_width: int = Field(default=256, ge=64, le=640, description="Columns of the estimated depth image")
    separate_sessions: bool = Field(
        default=True,
        description="Every phone session is independent: its own map and world, and a phone's questions search only"
        " its own session (no relocalisation into HOME_WORLD); the Console still searches all (docs/35)",
    )
    home_world: str = Field(
        default="home",
        pattern=r"^[A-Za-z0-9._\-]{0,64}$",
        description="With SEPARATE_SESSIONS off: colour-only sessions join this world by relocalisation (the first one"
        " claims it); '' = off",
    )
    require_calibration: bool = Field(
        default=True,
        description="A colour-only phone must measure its depth scale once (Calibrate distance) before anything it"
        " streams is kept; the scale is saved per phone, so it is asked only once (docs/57)",
    )
    home_from_scan: bool = Field(
        default=True,
        description="Once a room has been scanned (docs/57), colour-only sessions join it by relocalisation even with"
        " SEPARATE_SESSIONS on; only a scan makes the home world then (no session claims it)",
    )
    estimate_hfov_deg: float = Field(
        default=65.0, gt=20, lt=150, description="Horizontal field of view assumed when a phone sends no intrinsics"
    )
    catalogue: bool = Field(
        default=True, description="Scan keyframes for household objects while the GPU is idle (Objects tab, docs/33)"
    )
    catalogue_chunk: int = Field(
        default=128, ge=1, le=256, description="Nouns per OWLv2 pass (the scan's detector reads them all at once)"
    )
    catalogue_min_score: float = Field(
        default=0.25, gt=0, lt=1, description="Catalogue boxes below this are dropped (OWLv2 scale, docs/37)"
    )
    catalogue_merge_m: float = Field(
        default=0.5, gt=0, description="Same label, same world, this close: one object in the catalogue"
    )
    catalogue_idle_s: float = Field(
        default=0.5, ge=0, description="The catalogue scans only after the GPU worker has been quiet this long"
    )
    catalogue_explore_s: float = Field(
        default=2.0, ge=0, description="While a phone streams, scan its newest keyframe this often (0 = only when idle)"
    )
    people: bool = Field(
        default=True,
        description="Recognise people you introduce to Basir, by face, for one phone session (docs/41); needs the face"
        " model in FACE_MODEL_DIR",
    )
    face_model_dir: Path = Field(
        default=Path.home() / ".cache" / "basir" / "faces",
        description="InsightFace buffalo_l's det_10g.onnx and w600k_r50.onnx (non-commercial weights, docs/41)",
    )
    face_match: float = Field(
        default=0.40, gt=0, lt=1, description="Face embeddings this similar (cosine) are the same person (docs/41)"
    )
    people_check_hz: float = Field(default=2.0, gt=0, le=10, description="Face checks a second per streaming phone")
    people_ask_after_s: float = Field(
        default=3.0, ge=0, description="An unknown face in view this long: Basir asks once who it is (0 = never asks)"
    )
    people_announce_cooldown_s: float = Field(
        default=120.0, ge=0, description="A known person is announced again only after being out of view this long"
    )
    session_end_grace_s: float = Field(
        default=120.0,
        ge=0,
        description="A phone gone this long has ended its session: its people and objects are erased (docs/41)",
    )
    session_restart_grace_s: float = Field(
        default=600.0,
        ge=0,
        description="At start, keep an open session whose phone was connected this recently (a restart, docs/48)",
    )
    blur_faces: bool = Field(default=True, description="Blur faces in stored keyframe pictures (docs/41)")
    blur_faces_in_recordings: bool = Field(
        default=True, description="Blur faces in a phone's recording once it stops (docs/48)"
    )
    review_log: bool = Field(
        default=True,
        description="Keep every Ask turn (question, tool results, answer, picture) on the laptop for review (docs/51)",
    )
    unsure_objects: bool = Field(
        default=True, description="Ask about objects Basir cannot name, and learn what the user calls them (docs/42)"
    )
    unsure_check_hz: float = Field(default=1.0, ge=0, description="Object checks a second per streaming phone")
    unsure_objectness: float = Field(
        default=0.3, gt=0, le=1, description="OWLv2 objectness from which an unnamed box counts as an object"
    )
    unsure_near_m: float = Field(default=1.5, gt=0, description="Only an object this close makes Basir ask")
    unsure_ask_after_s: float = Field(
        default=2.0, ge=0, description="An unnamed object in the middle of the view this long: Basir asks (0 = never)"
    )
    unsure_ask_cooldown_s: float = Field(default=120.0, ge=0, description="At most one such question this often")
    taught_match: float = Field(
        default=0.85, gt=0, le=1, description="SigLIP 2 cosine at which a crop is an object the user taught"
    )
    remember_max_age_s: float = Field(
        default=6 * 3600.0,
        ge=0,
        description="A 'where is' question answers from a sighting this recent before searching (0 = never)",
    )
    guidance: bool = Field(default=True, description="After a where-answer, guide the asking phone to the object")
    guidance_check_hz: float = Field(default=2.0, gt=0, le=10, description="Re-acquire / track checks per second")
    guidance_total_check_hz: float = Field(
        default=4.0, gt=0, description="All guided phones together; past it each phone's checks slow down"
    )
    guidance_timeout_s: float = Field(default=120.0, gt=0, description="Guidance stops after this long")
    guidance_looks_min: float = Field(
        default=0.85,
        ge=0,
        le=1,
        description="A live box counts as the object when it looks this much like its stored picture (SigLIP 2"
        " cosine), wherever the pose puts it (docs/56)",
    )
    guidance_looks_unsure: float = Field(
        default=0.72,
        gt=0,
        le=1,
        description="From this SigLIP 2 cosine up to guidance_looks_min, ask Claude if it is the same object (docs/58)",
    )
    guidance_ask_same: bool = Field(
        default=True, description="Ask Claude about boxes in the unsure band (llm_provider=anthropic, docs/58)"
    )
    guidance_found_m: float = Field(
        default=0.5, gt=0, description="A live mask counts as the object when its 3D point is this close to it"
    )
    guidance_missing_checks: int = Field(
        default=3, ge=1, description="Checks that see the spot without the object before 'it may have moved'"
    )
    guidance_speak_every_s: float = Field(default=4.0, ge=0, description="At most one spoken direction this often")
    guidance_track_s: float = Field(default=10.0, gt=0, description="Keep the mask on the object this long, then stop")
    query_rerank: bool = Field(
        default=True, description="Phase 5 picture check: the local Gemma picks the described one among the top crops"
    )
    query_rerank_top: int = Field(default=4, ge=2, le=6, description="Crops shown to the picture check")
    query_rerank_side: int = Field(default=160, ge=96, le=448, description="Pixels per crop in the picture check")
    query_rerank_margin: float = Field(
        default=0.2, gt=0, description="Run the picture check only when the best two candidates score closer than this"
    )
    query_rerank_timeout_s: float = Field(
        default=1.5, gt=0, description="Give up on the local picture check after this long (keep the scored order)"
    )
    query_rerank_cloud_timeout_s: float = Field(
        default=4.0, gt=0, description="Give up on the picture check on Claude after this long (docs/58)"
    )

    def __init__(self, _env_file: Path | str | None = None, **values: Any):
        """Load settings. An explicit `_env_file` is used on its own: if it does not
        exist, no env file is read (it never falls back to the project's env/.env)."""
        fields = {name.lower(): name for name in type(self).model_fields}
        env_file = Path(_env_file) if _env_file else _default_env_file()

        data: dict[str, Any] = {}
        for source in (parse_env_file(env_file) if env_file else {}, _environment_values(fields)):
            for key, value in source.items():
                if (field := fields.get(key.lower())) is None:
                    continue
                if value.strip():
                    data[field] = value.strip()
                else:
                    data.pop(field, None)  # empty means "unset": fall back to the default
        data.update(values)
        super().__init__(**data)

    # --------------------------------------------------------------------------
    # Paths
    # --------------------------------------------------------------------------

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def base_data_dir(self) -> Path:
        """`data_dir` if set (relative paths are taken from the project root), else the project root."""
        if self.data_dir and self.data_dir.strip():
            path = Path(self.data_dir.strip())
            return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
        return PROJECT_ROOT

    @property
    def review_dir(self) -> Path:
        """Kept Ask turns, one folder per session (docs/51; git-ignored)."""
        return self.base_data_dir / "review"

    @property
    def datasets_dir(self) -> Path:
        """TUM RGB-D sequences and phone recordings."""
        return self.base_data_dir / "datasets"

    @property
    def outputs_dir(self) -> Path:
        """Generated files such as point clouds (git-ignored)."""
        return self.base_data_dir / "outputs"

    # --------------------------------------------------------------------------
    # Observability
    # --------------------------------------------------------------------------

    @property
    def mlflow_uri(self) -> str:
        """`mlflow_tracking_uri`, or a local SQLite store in the data directory."""
        if self.mlflow_tracking_uri and self.mlflow_tracking_uri.strip():
            return self.mlflow_tracking_uri.strip()
        return f"sqlite:///{self.base_data_dir / 'mlflow.db'}"

    @property
    def mlflow_artifacts_dir(self) -> Path:
        return self.base_data_dir / "mlartifacts"

    @property
    def devices_file(self) -> Path:
        """Hashed per-phone tokens (git-ignored)."""
        return self.base_data_dir / "devices.json"

    @property
    def keyframe_path(self) -> Path:
        if self.keyframe_dir and self.keyframe_dir.strip():
            return Path(self.keyframe_dir.strip()).expanduser()
        return Path.home() / ".local" / "share" / "basir" / "keyframes"

    @property
    def certs_dir(self) -> Path:
        """The phone listener's self-signed certificate (git-ignored)."""
        return self.base_data_dir / "certs"

    @property
    def rebuild_code_dir(self) -> Path:
        """VGGT's code, fetched at a pinned commit by basir.rebuild.vggt (docs/54)."""
        return self.rebuild_vggt_dir or Path.home() / ".cache" / "basir" / "rebuild" / "vggt"

    @property
    def live_map_dir(self) -> Path:
        """Saved live maps (.ply + trajectory)."""
        return self.outputs_dir / "live_map"

    @property
    def mlflow_ui_url(self) -> str | None:
        """The MLflow web UI for deep links: the tracking URI when it is an HTTP server, else None."""
        uri = self.mlflow_uri
        return uri.rstrip("/") if uri.startswith(("http://", "https://")) else None

    @property
    def langfuse_enabled(self) -> bool:
        """Tracing is on only when both Langfuse keys are set."""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    # --------------------------------------------------------------------------
    # Runtime
    # --------------------------------------------------------------------------

    @property
    def effective_device(self) -> str:
        """`device`, with 'auto' resolved to cuda, mps or cpu."""
        target = self.device.strip().lower()
        if target != "auto":
            return target
        try:
            import torch
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # --------------------------------------------------------------------------
    # Constants
    # --------------------------------------------------------------------------

    @property
    def default_camera_intrinsics(self) -> dict[str, float]:
        """TUM RGB-D / Kinect v1 default calibration (640x480, depth factor 5000)."""
        return {
            "fx": 525.0,
            "fy": 525.0,
            "cx": 319.5,
            "cy": 239.5,
            "depth_scale": 5000.0,
            "width": 640.0,
            "height": 480.0,
        }


def _default_env_file() -> Path | None:
    """$ENV_FILE if set, else <project>/env/.env if it exists."""
    if os.getenv("ENV_FILE"):
        return Path(os.environ["ENV_FILE"])
    candidate = PROJECT_ROOT / ENV_DIR / ".env"
    return candidate if candidate.is_file() else None


def _environment_values(fields: dict[str, str]) -> dict[str, str]:
    """Environment variables that match a field; BASIR_<FIELD> wins over <FIELD>."""
    plain: dict[str, str] = {}
    prefixed: dict[str, str] = {}
    for key, value in os.environ.items():
        k = key.lower()
        if k.startswith(ENV_PREFIX) and k[len(ENV_PREFIX) :] in fields:
            prefixed[k[len(ENV_PREFIX) :]] = value
        elif k in fields:
            plain[k] = value
    return {**plain, **prefixed}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The shared Settings instance. Call `get_settings.cache_clear()` to reload."""
    return Settings()
