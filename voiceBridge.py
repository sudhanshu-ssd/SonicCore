"""
voiceBridge.py — LiveKit WebRTC Room Bridge for SonicCore Voice Pipeline.

Connects Stages 1–2 Voice Plumbing (`RTCtransport`, `VADDetector`, `STT`, `TTS`,
`OutputControl`, `TurnHandler`) to `RuntimeOrchestrator.handle_voice_turn` when a
browser participant joins a LiveKit WebRTC room from `/api/livekit/token`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
from typing import Any, Callable, Optional
import uuid

from outputController import OutputControl
from rtc import RTCtransport
from runtimeOrchestrator import SonicCoreRuntime
from stt import STT
from tts import TTS
from turnHandler import TurnHandler
from vad import VADDetector

logger = logging.getLogger("SonicCore.VoiceBridge")


@dataclass(slots=True)
class VoiceRoomSession:
    session_id: str
    room: Any
    rtc_transport: Any
    turn_handler: Any
    output_control: Any
    runner_task: asyncio.Task[None]


class LiveKitVoiceBridge:
    """Manages per-session LiveKit room voice pipelines wired to RuntimeOrchestrator."""

    def __init__(
        self,
        runtime: SonicCoreRuntime,
        *,
        livekit_url: Optional[str] = None,
        livekit_api_key: Optional[str] = None,
        livekit_api_secret: Optional[str] = None,
        room_factory: Optional[Callable[[], Any]] = None,
        rtc_factory: Optional[Callable[[Any], Any]] = None,
        stt_factory: Optional[Callable[[], Any]] = None,
        tts_factory: Optional[Callable[[], Any]] = None,
        vad_factory: Optional[Callable[[], Any]] = None,
        stt_model: str = "nova-3",
        tts_model: str = "aura-2-andromeda-en",
    ) -> None:
        self.runtime = runtime
        self.livekit_url = livekit_url
        self.livekit_api_key = livekit_api_key
        self.livekit_api_secret = livekit_api_secret
        self._room_factory = room_factory
        self._rtc_factory = rtc_factory
        self._stt_factory = stt_factory
        self._tts_factory = tts_factory
        self._vad_factory = vad_factory
        self.stt_model = stt_model
        self.tts_model = tts_model
        self._sessions: dict[str, VoiceRoomSession] = {}
        self._lock = asyncio.Lock()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._closed = False
        self._warmed_vad: Optional[Any] = None
        self._vad_warm_task: Optional[asyncio.Task[None]] = None
        self._bg_cleanup_tasks: set[asyncio.Task[None]] = set()

    def is_configured(self) -> bool:
        lk_url, lk_key, lk_secret = self._resolve_credentials()
        if not (lk_url and lk_key and lk_secret):
            return False
        if self._stt_factory is None or self._tts_factory is None:
            return bool(os.getenv("DEEPGRAM_API_KEY", "").strip())
        return True

    def _schedule_vad_replenish(self) -> None:
        if self._closed or self._vad_factory is not None:
            return
        if self._vad_warm_task is not None and not self._vad_warm_task.done():
            return

        async def _fill() -> None:
            try:
                det = await VADDetector.create_prewarmed()
                if self._closed:
                    await det.close()
                    return
                if self._warmed_vad is None:
                    self._warmed_vad = det
                else:
                    await det.close()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Background VAD prewarm skipped: %s", exc)

        self._vad_warm_task = asyncio.create_task(_fill(), name="soniccore-vad-prewarm")

    async def prewarm(self) -> None:
        """Preloads Silero VAD ONNX + warms Talker gateway off the first user turn."""
        if self._closed:
            return
        if self._vad_factory is None and self._warmed_vad is None:
            self._schedule_vad_replenish()
        gw = getattr(self.runtime, "talker_gateway", None)
        if gw is not None and callable(getattr(gw, "prewarm", None)):
            try:
                await gw.prewarm()
            except Exception:
                pass

    async def _acquire_vad(self) -> Any:
        if self._vad_factory is not None:
            return self._vad_factory()
        if self._warmed_vad is not None:
            det = self._warmed_vad
            self._warmed_vad = None
            self._schedule_vad_replenish()
            return det
        warm_task = self._vad_warm_task
        if warm_task is not None and not warm_task.done():
            try:
                await warm_task
            except Exception:
                pass
            if self._warmed_vad is not None:
                det = self._warmed_vad
                self._warmed_vad = None
                self._schedule_vad_replenish()
                return det
        det = await VADDetector.create_prewarmed()
        self._schedule_vad_replenish()
        return det

    def get_session_voice_status(self, session_id: str) -> dict[str, Any]:
        """Reports whether both LiveKit room audio and TurnHandler streaming are live."""
        rec = self._sessions.get(session_id)
        conn_state = str(getattr(getattr(rec, "room", None), "connection_state", "")).upper() if rec else ""
        if rec is None or rec.runner_task.done() or "DISCONNECTED" in conn_state:
            return {
                "session_id": session_id,
                "agent_connected": False,
                "outbound_ready": False,
                "mic_subscribed": False,
                "pipeline_streaming": False,
                "voice_ready": False,
            }
        outbound_ready = (
            getattr(rec.output_control, "audio_source", None) is not None
            or getattr(rec.rtc_transport, "audio_source", None) is not None
        )
        mic_ev = getattr(rec.rtc_transport, "_mic_ready_event", None)
        mic_subscribed = bool(mic_ev.is_set()) if mic_ev is not None else False
        fill_ev = getattr(rec.turn_handler, "filling_event", None)
        pipeline_streaming = bool(fill_ev.is_set()) if fill_ev is not None else False
        return {
            "session_id": session_id,
            "agent_connected": True,
            "outbound_ready": outbound_ready,
            "mic_subscribed": mic_subscribed,
            "pipeline_streaming": pipeline_streaming,
            "voice_ready": bool(outbound_ready and mic_subscribed and pipeline_streaming),
        }

    def _resolve_credentials(self) -> tuple[str, str, str]:
        lk_url = (self.livekit_url if self.livekit_url is not None else os.getenv("LIVEKIT_URL", "")).strip()
        lk_key = (self.livekit_api_key if self.livekit_api_key is not None else os.getenv("LIVEKIT_API_KEY", "")).strip()
        lk_secret = (
            self.livekit_api_secret if self.livekit_api_secret is not None else os.getenv("LIVEKIT_API_SECRET", "")
        ).strip()
        return lk_url, lk_key, lk_secret

    def active_sessions(self) -> list[str]:
        return [sid for sid, rec in self._sessions.items() if not rec.runner_task.done()]

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    async def _teardown_record(self, rec: VoiceRoomSession) -> None:
        """Stops a VoiceRoomSession completely outside `self._lock` to prevent re-entrant lock waits."""
        async with self._lock:
            cur = self._sessions.get(rec.session_id)
            if cur is None or cur is rec:
                self.runtime.orchestrator.detach_voice_pipeline(rec.session_id)
        if not rec.runner_task.done():
            rec.runner_task.cancel()
            await asyncio.gather(rec.runner_task, return_exceptions=True)
        try:
            if hasattr(rec.rtc_transport, "aclose"):
                await rec.rtc_transport.aclose()
        except Exception:
            pass
        try:
            await rec.turn_handler.aclose()
        except Exception:
            pass
        try:
            await rec.room.disconnect()
        except Exception:
            pass

    async def ensure_session_voice(
        self,
        session_id: str,
        *,
        force_refresh: bool = False,
    ) -> VoiceRoomSession:
        """Joins `session_id` LiveKit room if not already connected, attaching TurnHandler + OutputControl."""
        if self._closed:
            raise RuntimeError("LiveKitVoiceBridge is closed.")

        async with self._get_session_lock(session_id):
            if self._closed:
                raise RuntimeError("LiveKitVoiceBridge is closed.")
            stale_rec: Optional[VoiceRoomSession] = None
            async with self._lock:
                existing = self._sessions.get(session_id)
                if existing is not None:
                    conn_state = str(getattr(existing.room, "connection_state", "")).upper()
                    is_alive = (not existing.runner_task.done()) and ("DISCONNECTED" not in conn_state)
                    if is_alive and not force_refresh:
                        return existing
                    stale_rec = self._sessions.pop(session_id, None)
            if stale_rec is not None:
                await self._teardown_record(stale_rec)

            lk_url, lk_key, lk_secret = self._resolve_credentials()
            if not lk_url or not lk_key or not lk_secret:
                raise RuntimeError(
                    "LiveKit credentials not configured (LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)."
                )
            if (self._stt_factory is None or self._tts_factory is None) and not os.getenv(
                "DEEPGRAM_API_KEY", ""
            ).strip():
                raise RuntimeError(
                    "DEEPGRAM_API_KEY not configured for Deepgram STT/TTS voice pipeline."
                )

            from livekit import api, rtc

            room = self._room_factory() if self._room_factory is not None else rtc.Room()
            rtc_transport = self._rtc_factory(room) if self._rtc_factory is not None else RTCtransport(room=room)
            # Register track subscription BEFORE connect so fast tracks aren't missed
            rtc_transport.check_inbound_mic()

            agent_identity = f"soniccore_agent_{session_id}_{uuid.uuid4().hex[:6]}"
            agent_token = (
                api.AccessToken(lk_key, lk_secret)
                .with_identity(agent_identity)
                .with_grants(api.VideoGrants(room_join=True, room=session_id))
                .to_jwt()
            )

            session_state = await self.runtime.orchestrator.create_or_load_session(session_id)
            tts = self._tts_factory() if self._tts_factory is not None else TTS(model=self.tts_model)

            async def _warm_tts() -> None:
                try:
                    await tts.prewarm()
                except Exception as exc:
                    logger.debug("TTS prewarm skipped: %s", exc)

            async def _warm_talker() -> None:
                gw = getattr(self.runtime, "talker_gateway", None)
                if gw is not None and callable(getattr(gw, "prewarm", None)):
                    try:
                        await gw.prewarm()
                    except Exception:
                        pass

            vad_holder: list[Any] = []

            async def _load_vad() -> Any:
                v = await self._acquire_vad()
                vad_holder.append(v)
                return v

            try:
                await asyncio.gather(
                    room.connect(lk_url, agent_token),
                    _warm_tts(),
                    _load_vad(),
                    _warm_talker(),
                )
            except Exception:
                try:
                    await tts.aclose()
                except Exception:
                    pass
                if vad_holder:
                    try:
                        await vad_holder[0].close()
                    except Exception:
                        pass
                try:
                    await room.disconnect()
                except Exception:
                    pass
                raise

            def _is_visitor(participant: Any) -> bool:
                ident = str(getattr(participant, "identity", "") or "")
                return not ident.startswith("soniccore_agent_")

            def _has_active_visitors() -> bool:
                remotes = getattr(room, "remote_participants", {})
                vals = remotes.values() if isinstance(remotes, dict) else ()
                return any(_is_visitor(p) for p in vals)

            visitor_seen = {"active": _has_active_visitors()}
            if hasattr(room, "on"):
                @room.on("participant_connected")
                def _on_participant_joined(participant: Any) -> None:
                    if _is_visitor(participant):
                        visitor_seen["active"] = True

                @room.on("participant_disconnected")
                def _on_participant_left(participant: Any) -> None:
                    if _is_visitor(participant) and visitor_seen["active"] and not _has_active_visitors():
                        logger.info("Visitor left LiveKit room '%s'; scheduling voice bridge cleanup.", session_id)
                        t = asyncio.create_task(self.disconnect_session(session_id, expected_room=room))
                        self._bg_cleanup_tasks.add(t)
                        t.add_done_callback(self._bg_cleanup_tasks.discard)

            try:
                audio_source = await rtc_transport.setup_outbound(track_name="SonicCore Voice")
                stt = self._stt_factory() if self._stt_factory is not None else STT(model=self.stt_model)
                vad = vad_holder[0]
                oc = OutputControl(audio_source=audio_source, tts=tts)
                handler = TurnHandler(
                    session_id=session_id,
                    conversation_id=session_id,
                    runtime=self.runtime.orchestrator.handle_voice_turn,
                    tts=tts,
                    stt=stt,
                    vad=vad,
                    output_control=oc,
                    rtc_transport=rtc_transport,
                    wait_for_mic_timeout=None,
                    initial_turn_id=session_state.turn_id,
                )
            except Exception:
                try:
                    await room.disconnect()
                except Exception:
                    pass
                raise

            self.runtime.orchestrator.attach_voice_pipeline(
                session_id,
                turn_handler=handler,
                output_control=oc,
            )

            async def _run_handler() -> None:
                try:
                    await handler.start()
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.warning("Voice bridge exited for session %s: %s", session_id, exc)
                finally:
                    await self._cleanup_session_resources(session_id, handler, room, rtc_transport)

            runner_task = asyncio.create_task(_run_handler(), name=f"soniccore-voice-{session_id}")
            rec = VoiceRoomSession(
                session_id=session_id,
                room=room,
                rtc_transport=rtc_transport,
                turn_handler=handler,
                output_control=oc,
                runner_task=runner_task,
            )
            async with self._lock:
                self._sessions[session_id] = rec
            logger.info("LiveKitVoiceBridge connected agent to room '%s'", session_id)
            return rec

    async def _cleanup_session_resources(
        self,
        session_id: str,
        handler: Any,
        room: Any,
        rtc_transport: Any = None,
    ) -> None:
        should_detach = False
        async with self._lock:
            cur = self._sessions.get(session_id)
            if cur is None or cur.turn_handler is handler:
                should_detach = True
                if cur is not None and cur.turn_handler is handler:
                    self._sessions.pop(session_id, None)
        if should_detach:
            self.runtime.orchestrator.detach_voice_pipeline(session_id)
        try:
            if rtc_transport is not None and hasattr(rtc_transport, "aclose"):
                await rtc_transport.aclose()
        except Exception:
            pass
        try:
            await handler.aclose()
        except Exception:
            pass
        try:
            await room.disconnect()
        except Exception:
            pass

    async def disconnect_session(self, session_id: str, *, expected_room: Any = None) -> bool:
        async with self._lock:
            cur = self._sessions.get(session_id)
            if cur is None or (expected_room is not None and cur.room is not expected_room):
                return False
            rec = self._sessions.pop(session_id, None)
        if rec is None:
            return False
        await self._teardown_record(rec)
        return True

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._vad_warm_task is not None and not self._vad_warm_task.done():
            self._vad_warm_task.cancel()
            await asyncio.gather(self._vad_warm_task, return_exceptions=True)
        if self._warmed_vad is not None:
            try:
                await self._warmed_vad.close()
            except Exception:
                pass
            self._warmed_vad = None
        for t in list(self._bg_cleanup_tasks):
            if not t.done():
                t.cancel()
        if self._bg_cleanup_tasks:
            await asyncio.gather(*list(self._bg_cleanup_tasks), return_exceptions=True)
        self._bg_cleanup_tasks.clear()
        for sid in list(self._sessions.keys()):
            await self.disconnect_session(sid)
