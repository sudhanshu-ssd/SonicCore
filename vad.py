from livekit import rtc,agents
from livekit.plugins import silero
import asyncio
import logging
from typing import Optional,AsyncGenerator


logger = logging.getLogger('sonic_core.vad')


class VADDetector:
    def __init__(self, threshold:float = 0.7, min_speech_duration:float = 0.3, sample_rate:int  = 16000):
        self.threshold = threshold
        self.min_speech_duration = min_speech_duration
        self.sample_rate = sample_rate

        self._vad = silero.VAD.load(       # here we are importing the silero vad detection model
            activation_threshold = self.threshold,    #confirmation threshold we set to detect human voice, 0.7 is good to supress coughts,bg noise
            min_speech_duration  =self.min_speech_duration,   # least amount of time of guman speech required for it to detect
            sample_rate = self.sample_rate,            #sampling rate is equal to our audio_stream of rtc
            force_cpu = True
        )

        self._stream : Optional[agents.vad.VADStream]  = None    # the actual audio stream we gonna use to communicate to vad model(or its what i think)


    def start(self):
        # Initializes a two-way processing stream: our code pushes raw audio frames IN (push_frame),
        # and Silero VAD evaluates them and streams detection decisions/events OUT (START_OF_SPEECH).
        self._stream = self._vad.stream()


    def push_frame(self,frames : rtc.AudioFrame):
        if self._stream is None:
            raise RuntimeError("VADDetector not started. Call start() before pushing frames.")
        self._stream.push_frame(frames)    # here we are feeding frames to vad model so they accumulate


    async def listen_events(self) -> AsyncGenerator[agents.vad.VADEvent,None]:

        if self._stream is None:
            raise RuntimeError("VADDetector not started. Call start() before listening.")
        async for events in self._stream:
            yield events              # here we  yield events from self._stream sent from  vad model 


    async def warmup(self) -> None:
        """Runs a single tiny silent window so ONNX JIT finishes before live speech arrives."""
        stream = self._vad.stream()
        try:
            silent_pcm = bytes(int(self.sample_rate * 0.04) * 2)  # 40ms silence >= 512 samples @ 16kHz
            samples = int(self.sample_rate * 0.04)
            stream.push_frame(
                rtc.AudioFrame(
                    data=silent_pcm,
                    sample_rate=self.sample_rate,
                    num_channels=1,
                    samples_per_channel=samples,
                )
            )
            stream.flush()
            stream.end_input()
            async for _ in stream:
                pass
        except Exception as exc:
            logger.debug("VAD warmup skipped: %s", exc)
        finally:
            await stream.aclose()

    @classmethod
    async def create_prewarmed(
        cls,
        threshold: float = 0.7,
        min_speech_duration: float = 0.3,
        sample_rate: int = 16000,
    ) -> "VADDetector":
        """Loads and warms Silero VAD off the event loop to eliminate first-turn lag."""
        detector = await asyncio.to_thread(
            cls,
            threshold=threshold,
            min_speech_duration=min_speech_duration,
            sample_rate=sample_rate,
        )
        await detector.warmup()
        return detector

    async def close(self):
        if self._stream is not None:
            await self._stream.aclose()
            self._stream = None