from deepgram import AsyncDeepgramClient
from deepgram.core.events import EventType
from livekit import rtc
import asyncio

import logging

logger = logging.getLogger('sonice_core.raw-stt')

class STTraw:
    def __init__(self,
                model:str = "flux-general-multi",
                encoding:str = "linear16",
                sample_rate:int=16000,
                eot_threshold:float=0.7,
                eot_timeout_ms:int = 4500):
        self.model = model
        self.encoding = encoding
        self.sample_rate = sample_rate
        self.eot_threshold  = eot_threshold
        self.eot_timeout_ms = eot_timeout_ms

        self._client = AsyncDeepgramClient()
        self._conn = None
        self._close_event = asyncio.Event()
        self._ready_event = asyncio.Event()
        self._startup_error = None
        self._task = None
        self._sender_task = None

        self.queue = asyncio.Queue(10)

        self.buffer  = bytearray()
        self.chunk_size = 2560
        self._event_queue = asyncio.Queue(150)

    async def client_start(self):
        try:
            async with self._client.listen.v2.connect(
                model=self.model,
                encoding=self.encoding,
                sample_rate=self.sample_rate,
                eot_threshold=self.eot_threshold,
                eot_timeout_ms=self.eot_timeout_ms,
            ) as connection:
                self._conn = connection

                # event callbacks from flux model
                self._conn.on(EventType.MESSAGE, self.model_message)
                self._conn.on(EventType.ERROR, self.model_message)
                self._conn.on(EventType.OPEN, self.model_message)
                self._conn.on(EventType.CLOSE, self.model_message)

                await self._conn.start_listening()
                self._ready_event.set()
                await self._close_event.wait()
        except Exception as e:
            logger.error(f'Deepgram connection failed: {e}')
            self._startup_error = e
            self._ready_event.set()


    async def start(self):
        self._task = asyncio.create_task(self.client_start(), name='deepgram-worker')
        await self._ready_event.wait()

        if self._startup_error is not None:
            raise self._startup_error

        self._sender_task = asyncio.create_task(self.pulling_audio(), name='deepgram-sender')

    async def close(self):
        self._close_event.set()
        if self._sender_task is not None and not self._sender_task.done():
            self._sender_task.cancel()
        self._event_queue.put_nowait(None)

        if self._task is not None and not self._task.done():
            await self._task


    async def push_frame(self,frames:rtc.AudioFrame):

        try:
            self.queue.put_nowait(frames.data.tobytes())
            return True

        except asyncio.QueueFull:
            logger.error("Cannot push anymore frames as Queue is Full")
            try:
                self.queue.get_nowait()
                self.queue.task_done()

                self.queue.put_nowait(frames.data.tobytes())
                return True
            except asyncio.QueueEmpty:
                pass
        except Exception as e:
            logger.error(f'error while pushing frame {e}')
            pass
        


    async def pulling_audio(self):

        try:
            while not self._close_event.is_set():
                frame_data = await self.queue.get()
                self.buffer.extend(frame_data)
            
                while len(self.buffer) >= self.chunk_size:
                    chunk = bytes(self.buffer[:self.chunk_size])
                    del self.buffer[:self.chunk_size]
                    if self._conn is not None:
                        await self._conn.send_media(chunk)

                self.queue.task_done()
        
        except asyncio.CancelledError:
            pass



    async def listen_for_events(self):

        while not self._close_event.is_set():
            msg = await self._event_queue.get()
            if msg is None:
                break
            yield msg

    def model_message(self,msg):
        self._event_queue.put_nowait(msg)


