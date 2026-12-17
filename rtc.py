from livekit import rtc
from typing import Optional
import asyncio
import logging

logger = logging.getLogger('sonic_core.rtc')

class RTCtransport:
    def __init__(self,room: rtc.Room):
        self.room = room
        self.audio_stream : Optional[rtc.AudioStream]  = None
        self.audio_source :  Optional[rtc.AudioSource]  = None
        self.local_track : Optional[rtc.LocalAudioTrack] = None

        self._mic_ready_event = asyncio.Event()
        self._mic_hook_registered = False
        self._mic_generation: int = 0
        self._mic_generation_event = asyncio.Event()
        self._closed = False

    def check_inbound_mic(self):
        if getattr(self, "_mic_hook_registered", False):
            return
        self._mic_hook_registered = True

        @self.room.on('track_subscribed')
        def on_track_sub(track:rtc.Track,
                        publication:rtc.TrackPublication,
                        participant:rtc.RemoteParticipant):
            if track.kind == rtc.TrackKind.KIND_AUDIO and not self._closed:
                logger.info(f"Subscribed to remote mic track: {track.sid} from {participant.identity}")

                old_stream = self.audio_stream
                self.audio_stream = rtc.AudioStream(
                    track,
                    sample_rate = 16000,
                    num_channels = 1,
                    capacity = 20
                )
                self._mic_generation += 1
                self._mic_ready_event.set()
                self._mic_generation_event.set()
                if old_stream is not None and hasattr(old_stream, "aclose"):
                    try:
                        asyncio.create_task(old_stream.aclose())
                    except Exception:
                        pass

    async def wait_for_mic_replacement(self, seen_generation: int, timeout: Optional[float] = None) -> Optional[rtc.AudioStream]:
        """Waits for a newer remote mic track subscription if the visitor switches/re-publishes."""
        while not self._closed:
            if self._mic_generation > seen_generation and self.audio_stream is not None:
                return self.audio_stream
            self._mic_generation_event.clear()
            if self._mic_generation > seen_generation and self.audio_stream is not None:
                return self.audio_stream
            if timeout is None or timeout <= 0:
                await self._mic_generation_event.wait()
            else:
                await asyncio.wait_for(self._mic_generation_event.wait(), timeout=timeout)
        return None

    async def aclose(self) -> None:
        self._closed = True
        self._mic_generation_event.set()
        if self.audio_stream is not None and hasattr(self.audio_stream, "aclose"):
            try:
                await self.audio_stream.aclose()
            except Exception:
                pass



    async def mic_audio_stream(self, timeout: Optional[float] = 15.0):
        try:
            if timeout is None or timeout <= 0:
                await self._mic_ready_event.wait()
            else:
                await asyncio.wait_for(self._mic_ready_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            raise TimeoutError("Timed Out Waiting for User's audio")

        assert self.audio_stream is not None
        return self.audio_stream    


        

    async def setup_outbound(self,track_name:str = 'Sonic core'):

        if self.audio_source is not None:
            return self.audio_source

        self.audio_source = rtc.AudioSource(sample_rate = 24000,num_channels = 1)

        self.local_track = rtc.LocalAudioTrack.create_audio_track(track_name,self.audio_source)

        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)

        await self.room.local_participant.publish_track(self.local_track,options)

        logger.info("Outbound audio track published successfully (24kHz mono).")
        return self.audio_source

    def clear_speaker(self):
        if self.audio_source is not None:
            self.audio_source.clear_queue()


    

            

            






    


