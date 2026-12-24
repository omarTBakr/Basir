"""The Basir Console: phone ingest, live view, live map, Prometheus `/metrics` and the web UI in one app.

    python scripts/serve.py      # Console on 127.0.0.1:18000 + phone listener on the LAN (:18001)

The lifespan starts the GPU worker process and the batcher, and stops them (and the live
map fusion tasks) on shutdown. `basir.api.ingest.create_ingest_app` serves the phone
stream alone, sharing this app's state.

Security: the Console trusts only loopback. `TrustedHostMiddleware` refuses any other Host
(DNS rebinding) and `OriginGuard` refuses cross-origin WebSockets and POSTs, so a website open
in the laptop's browser can neither watch `/ws/view`, feed `/ws/stream` nor post to the
Devices or map APIs (docs/09-server-and-ui.md, "Security").
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
import functools
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from basir import __version__
from basir.api import ask, devices_page, guide, ingest, mapping, metrics, objects, people, ui, viewer
from basir.api import memory as memory_api
from basir.api import review as review_api
from basir.api.airflow_view import AirflowView
from basir.api.batcher import Batcher
from basir.api.devices import DeviceRegistry
from basir.api.estimate import ColourOnlyEstimator
from basir.api.framebus import InProcessFrameBus
from basir.api.guide import LiveMapRoutes
from basir.api.ingest import IngestState
from basir.api.mapping import MapManager
from basir.api.memory import SightingLinks, render_sighting
from basir.api.middleware import LOOPBACK_HOSTS, TEST_HOSTS, add_standard_middleware
from basir.api.mlflow_view import MLflowView
from basir.api.pairing import PairingRequests
from basir.api.posed import PosedDepthEstimator
from basir.api.tokens import TokenStore
from basir.api.viewer import LatestFrames
from basir.api.worker import InferenceBackend, ProcessBackend
from basir.ask.review import ReviewLog
from basir.ask.tools import NoMemoryYet, Sighting
from basir.estimate.calibration import DepthScales
from basir.guidance.ask import AskGuide
from basir.guidance.looks import same_object_from
from basir.guidance.manager import GuidanceManager, GuidanceOptions
from basir.memory.catalogue import Catalogue, load_nouns
from basir.memory.locator import MemoryLocator
from basir.memory.relocaliser import Relocaliser
from basir.memory.service import WorkerPerception, faces_on, open_memory, perception_options
from basir.memory.sightings import GuidanceOutcomes
from basir.people.faces import blur_faces
from basir.people.lifetime import SessionLifetime
from basir.people.service import PeopleOptions, PeopleService
from basir.pipelines.airflow_client import credentials
from basir.query.rerank import reranker_from
from basir.teach.service import TeachOptions, TeachService
from utilities.config import Settings, get_settings
from utilities.tracing import delete_traces

logger = logging.getLogger("basir.api.app")


FRAMES_PER_BUILD_MINUTE = 150  # recorded frames: the 16:46 scan, 658 frames (259 kept) rebuilt in 4.4 min (docs/57)


def _build_home(app: FastAPI, device: str, folder: Path, frames: int) -> float:
    """A room scan ended (docs/57): rebuild it into the home room; the minutes it should take."""
    from basir.api.ui import start_map_rebuild

    why = start_map_rebuild(app, folder, home=True)
    if why is not None:
        logger.warning("The room scan of %s was not built: %s", device, why)
        app.state.ingest._blur_later(folder)
    else:  # its faces are blurred once the worker is back (docs/48): the build reads the unblurred frames first
        app.state.map_rebuild_task.add_done_callback(lambda _: app.state.ingest._blur_later(folder))
    from basir.rebuild.walk import is_posed

    if is_posed(folder):  # docs/61: the robot's frames are fused at its own poses, no VGGT (16 s for 231 frames)
        return 1.5 + frames / 1000
    return 2 + frames / FRAMES_PER_BUILD_MINUTE  # + loading the detector, SAM 2 and SigLIP for the objects


def _colour_only_estimator(
    device: str,
    session: str,
    sink: Any,
    *,
    depth_fn: Any,
    relocalise: Any,
    hz: float,
    depth_width: int,
    hfov_deg: float,
    scales: DepthScales,
    chain: bool = True,
    require_calibration: bool = False,
) -> ColourOnlyEstimator:
    saved = scales.get(device)
    return ColourOnlyEstimator(
        device,
        session,
        depth_fn,
        sink,
        hz=hz,
        depth_width=depth_width,
        hfov_deg=hfov_deg,
        relocalise=relocalise,
        depth_scale=saved or 1.0,
        on_calibrated=lambda d, scale, distance: scales.set(d, scale, distance),
        chain=chain,
        ration_depth=True,  # docs/55: track every frame, depth only for the frames the tracker keeps
        calibrated=saved is not None or not require_calibration,  # docs/57: measured once per phone, then kept
    )


def _posed_estimator(
    device: str,
    session: str,
    sink: Any,
    session_of: Any,
    *,
    depth_fn: Any,
    hz: float,
    depth_width: int,
    scales: DepthScales,
) -> PosedDepthEstimator:
    """docs/59: depth for a device that sends its own pose (the robot), scaled by its saved depth scale."""
    return PosedDepthEstimator(
        device,
        session,
        depth_fn,
        sink,
        hz=hz,
        depth_width=depth_width,
        depth_scale=scales.get(device) or 1.0,
        session_of=session_of,
    )


def create_app(settings: Settings | None = None, backend: InferenceBackend | None = None) -> FastAPI:
    """Build the app; `backend` defaults to the spawned GPU worker (tests pass a fake)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = backend or ProcessBackend(
            settings.device,
            settings.worker_startup_timeout_s,
            perception=settings.perception_model == "siglip",
            perception_options=perception_options(settings),
        )
        await asyncio.to_thread(engine.start)
        app.state.engine = engine  # the map rebuild stops and restarts it (basir.rebuild.handover)
        memory, why = await open_memory(settings, engine)
        app.state.memory, app.state.memory_off_reason = memory, why
        bus = InProcessFrameBus(settings.ingest_queue_size)
        devices = DeviceRegistry()
        maps = MapManager(settings)
        tokens = TokenStore(settings.devices_file, settings.token_ttl_days)  # TOKEN_TTL_DAYS
        app.state.depth_scales = DepthScales(settings.devices_file.with_name("depth_scales.json"))
        app.state.ingest = IngestState(
            bus,
            devices,
            engine.device,
            LatestFrames(),
            maps,
            tokens,
            PairingRequests(),
            settings.datasets_dir,
            memory=memory,
            blur_recordings=settings.blur_faces_in_recordings,
        )
        app.state.ingest.on_scan = functools.partial(_build_home, app)  # docs/57
        if memory is not None:
            reranker = reranker_from(settings)
            app.state.ask.locator = MemoryLocator(
                memory.store,
                memory.perception,
                settings.locate_top_k,
                settings.locate_det_min,
                poses=app.state.ingest,
                first_k=settings.locate_first_k,
                confident=settings.locate_confident,
                reranker=reranker,
                separate_sessions=settings.separate_sessions,
                nouns=load_nouns(),
                remember_s=settings.remember_max_age_s,
                home_scan=settings.home_from_scan,
            )
            if reranker is not None:  # in the background: a missing llm container only means a cold first check
                app.state.rerank_warm = asyncio.create_task(reranker.warm())
        else:
            app.state.ask.locator = NoMemoryYet(why)
        app.state.ask.on_sighting = functools.partial(_mark_sighting, app.state.ingest)
        if settings.estimate and getattr(engine, "perception", False):
            depth_fn = (memory.perception if memory is not None else WorkerPerception(engine)).estimate_depth
            # docs/57: with SEPARATE_SESSIONS on, sessions still join a scanned room (HOME_FROM_SCAN), never claim one
            joins = not settings.separate_sessions or settings.home_from_scan
            relocaliser = (
                Relocaliser(memory.store, memory.perception, settings.home_world, claim=not settings.separate_sessions)
                if memory is not None and settings.home_world and joins
                else None
            )
            app.state.relocaliser = relocaliser
            app.state.ingest.estimate = functools.partial(
                _colour_only_estimator,
                depth_fn=depth_fn,
                relocalise=relocaliser.offer if relocaliser is not None else None,
                hz=settings.estimate_hz,
                depth_width=settings.estimate_depth_width,
                hfov_deg=settings.estimate_hfov_deg,
                scales=app.state.depth_scales,
                chain=settings.estimate_chain_segments,
                require_calibration=settings.require_calibration,
            )
            app.state.ingest.posed = functools.partial(
                _posed_estimator,
                depth_fn=depth_fn,
                hz=settings.estimate_hz,
                depth_width=settings.estimate_depth_width,
                scales=app.state.depth_scales,
            )
        catalogue = None
        if memory is not None and settings.catalogue:
            catalogue = Catalogue(
                memory.store,
                memory.perception,
                load_nouns(),
                chunk=settings.catalogue_chunk,
                min_score=settings.catalogue_min_score,
                merge_m=settings.catalogue_merge_m,
                idle_s=settings.catalogue_idle_s,
                idle_for=getattr(engine, "idle_for", None),
                explore_s=settings.catalogue_explore_s,
            )
            catalogue.start()
        app.state.catalogue = catalogue
        if memory is not None and settings.guidance:
            routes = LiveMapRoutes(maps, app.state.ingest.trails)
            guidance = GuidanceManager(
                memory.perception,
                GuidanceOptions.from_settings(settings),
                route_for=routes.route_for,
                trust_for=app.state.ingest.trust_for,
                looks=_stored_looks(memory),
                picture=_stored_picture(memory),
                same=same_object_from(settings),
            )
            guidance.on_outcome = GuidanceOutcomes(memory.store, app.state.ingest, load_nouns())
            guidance.on_event = app.state.ingest.record_guide
            app.state.ingest.guidance = guidance
            app.state.ask.guide = AskGuide(guidance, app.state.ingest)
        app.state.people = people_service = None
        if memory is not None and faces_on(settings):  # docs/41
            ingest_state = app.state.ingest
            people_service = PeopleService(
                memory.store,
                memory.perception,
                PeopleOptions.from_settings(settings),
                asker=app.state.ask.phones.get,
                poses=ingest_state,
                guiding=lambda device: ingest_state.guidance is not None and device in ingest_state.guidance.active,
            )
            app.state.people = app.state.ingest.people = app.state.ask.people = people_service
        elif settings.people:
            logger.warning("People are off: the face model is not in %s (docs/41)", settings.face_model_dir)
        app.state.teach = teach_service = None
        if memory is not None and settings.unsure_objects:  # docs/42
            ingest_state = app.state.ingest
            teach_service = TeachService(
                memory.store,
                memory.perception,
                load_nouns(),
                TeachOptions.from_settings(settings),
                asker=app.state.ask.phones.get,
                guiding=lambda device: ingest_state.guidance is not None and device in ingest_state.guidance.active,
            )
            app.state.teach = app.state.ingest.teach = app.state.ask.teach = teach_service
            if people_service is not None:  # one question at a time: a person or an object
                teach_service.others_pending = people_service.pending
                people_service.others_pending = teach_service.pending

        async def session_ended(device: str, root: str) -> None:
            if people_service is not None:
                people_service.forget_phone(device, root)
            if teach_service is not None:
                teach_service.forget_phone(device, root)
            # docs/48: the Console's copy of the conversation (questions, answers, audio) and its Langfuse traces go too
            trace_ids = app.state.ask.monitor.forget(device)
            deleted = await asyncio.to_thread(delete_traces, trace_ids)
            logger.info("Session %s: forgot its conversations, deleted %d Langfuse traces", root, deleted)

        lifetime = SessionLifetime(
            memory.store if memory is not None else None,
            settings.session_end_grace_s,
            session_ended,
            restart_grace_s=settings.session_restart_grace_s,
        )
        app.state.ingest.lifetime = app.state.lifetime = lifetime
        review = None
        if settings.review_log:  # docs/51: every turn kept on the laptop, filed under the phone's session
            blurring = memory is not None and faces_on(settings)  # no face model: keep no pictures at all
            review = ReviewLog(
                settings.review_dir,
                root_of=lifetime.base,
                picture=app.state.sighting_links.image if blurring else None,
                find_faces=memory.perception.faces if memory is not None and blurring else None,
                blur=blur_faces,
            )
        app.state.ask.review = app.state.review = review
        sweep = asyncio.create_task(lifetime.sweep())  # sessions an earlier run left open (docs/41, docs/48)
        heartbeat = asyncio.create_task(lifetime.heartbeat())
        batcher = Batcher(bus, engine, devices.deliver, settings.batch_max_size, settings.batch_max_wait_ms / 1000)
        task = asyncio.create_task(batcher.run())
        try:
            yield
        finally:
            for device in list(app.state.ingest.recordings):  # flush and close any recording in progress
                await asyncio.to_thread(app.state.ingest.stop_recording, device)
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            sweep.cancel()
            heartbeat.cancel()
            await asyncio.gather(sweep, heartbeat, return_exceptions=True)
            await lifetime.close()
            if review is not None:
                await review.drain()
            if people_service is not None:
                await people_service.close()
            if teach_service is not None:
                await teach_service.close()
            if app.state.ingest.guidance is not None:
                await app.state.ingest.guidance.close()
            if catalogue is not None:
                await catalogue.stop()
            await maps.stop()
            if memory is not None:
                await memory.stop()
                await memory.store.close()
            await asyncio.to_thread(engine.stop)

    app = FastAPI(title="Basir", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.mlflow = MLflowView(settings.mlflow_uri, settings.mlflow_ui_url)
    app.state.airflow = AirflowView(settings.airflow_url, credentials(settings))
    app.state.sighting_links = SightingLinks(renderer=functools.partial(render_sighting, app))
    app.state.memory, app.state.memory_off_reason = None, "the Console is starting"
    app.state.people = None
    app.state.teach = None
    app.state.ask = ask.AskServices.from_settings(settings, sighting_url=app.state.sighting_links.url)
    add_standard_middleware(app, trusted_hosts=[*LOOPBACK_HOSTS, *TEST_HOSTS])
    app.include_router(metrics.router)
    app.include_router(ingest.router)
    app.include_router(viewer.router)
    app.include_router(mapping.router)
    app.include_router(devices_page.router)
    app.include_router(memory_api.router)
    app.include_router(memory_api.phone_router)
    app.include_router(objects.router)
    app.include_router(people.router)
    app.include_router(guide.router)
    app.include_router(review_api.router)
    app.include_router(ask.router)  # before ui.router, whose /{key} catches the rest
    app.include_router(ui.router)
    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    return app


def _mark_sighting(ingest: IngestState, sighting: Sighting, phrase: str) -> None:
    """Put the found object in the 3D map of every phone streaming in the world it was seen in."""
    if sighting.position is None or sighting.world is None:
        return
    for device, pose in list(ingest.poses.items()):
        if pose.world == sighting.world:
            ingest.maps.add_marker(device, phrase, sighting.position, sighting.seen)


def _stored_picture(memory: Any) -> Any:
    """docs/56: a guidance target's stored picture (its box in its keyframe, a little around it), as a JPEG."""
    from basir.memory.models import zoom_crop

    async def picture(target: Any) -> bytes | None:
        keyframe = await memory.store.get(target.keyframe_id)
        if keyframe is None or target.box is None:
            return None
        jpeg = await asyncio.to_thread(memory.store.path(keyframe).read_bytes)
        return await asyncio.to_thread(zoom_crop, jpeg, list(target.box), 0.1, 32)

    return picture


def _stored_looks(memory: Any) -> Any:
    """docs/56: that picture, embedded (SigLIP 2)."""
    picture = _stored_picture(memory)

    async def looks(target: Any) -> Any:
        crop = await picture(target)
        return None if crop is None else (await memory.perception.embed_images([crop]))[0]

    return looks
