###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################

import math
import torch
import numpy as np

import subprocess
import os
import time
import cv2
import glob
import resampy

import queue
from queue import Queue
from threading import Thread, Event
from io import BytesIO
import soundfile as sf

import asyncio
from av import AudioFrame, VideoFrame

import av
from fractions import Fraction

from ttsreal import EdgeTTS,SovitsTTS,XTTS,CosyVoiceTTS,FishTTS,TencentTTS,DoubaoTTS,IndexTTS2,AzureTTS,BailianCosyVoiceTTS,GenerateAudioTTS
from logger import logger
from window_preview import PreviewWindow

from tqdm import tqdm
def read_imgs(img_list):
    frames = []
    logger.info('reading images...')
    for img_path in tqdm(img_list):
        frame = cv2.imread(img_path)
        frames.append(frame)
    return frames

def play_audio(quit_event, frame_queue, opt):
    import pyaudio
    p = pyaudio.PyAudio()

    requested_channels = max(1, int(getattr(opt, "audio_channels", 1)))
    requested_device = getattr(opt, "audio_device_index", None)
    if requested_device is not None and requested_device < 0:
        requested_device = None

    def _open_stream(device_index, channels):
        kwargs = dict(
            rate=16000,
            channels=channels,
            format=pyaudio.paInt16,
            output=True,
        )
        if device_index is not None:
            kwargs["output_device_index"] = device_index
        return p.open(**kwargs)

    stream = None
    playback_channels = requested_channels
    try:
        try:
            stream = _open_stream(requested_device, playback_channels)
        except OSError as exc:
            logger.warning("Audio device open failed (%s), trying fallbacks", exc)
            stream = None
            if requested_device is not None:
                try:
                    stream = _open_stream(None, playback_channels)
                    logger.info("Fallback to default audio device succeeded")
                except OSError as inner_exc:
                    logger.warning("Default device also failed (%s)", inner_exc)
            if stream is None and playback_channels != 1:
                playback_channels = 1
                logger.info("Retrying audio output with mono channel")
                stream = _open_stream(None, playback_channels)

        stream.start_stream()
        while not quit_event.is_set():
            try:
                chunk = frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            data = chunk
            if playback_channels > 1:
                mono = np.frombuffer(chunk, dtype=np.int16)
                expanded = np.tile(mono[:, None], (1, playback_channels)).reshape(-1)
                data = expanded.tobytes()
            stream.write(data)
    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()
        p.terminate()

class BaseReal:
    def __init__(self, opt):
        self.opt = opt
        self.sample_rate = 16000
        self.chunk = self.sample_rate // opt.fps # 320 samples per chunk (20ms * 16000 / 1000)
        self.sessionid = self.opt.sessionid
        self.video_fps = max(1, min(getattr(opt, "video_fps", 60), 120))
        self.frame_interval = 1.0 / self.video_fps
        self._gpu_resize_enabled = False
        self._gpu_resize_src = None
        if getattr(opt, "gpu_resize", True) and hasattr(cv2, "cuda"):
            try:
                if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    self._gpu_resize_src = cv2.cuda_GpuMat()
                    self._gpu_resize_enabled = True
                    logger.info("CUDA resize acceleration enabled")
            except Exception as exc:
                logger.warning("CUDA resize init failed, fallback to CPU resize: %s", exc)
                self._gpu_resize_enabled = False

        if opt.tts == "edgetts":
            self.tts = EdgeTTS(opt,self)
        elif opt.tts == "gpt-sovits":
            self.tts = SovitsTTS(opt,self)
        elif opt.tts == "xtts":
            self.tts = XTTS(opt,self)
        elif opt.tts == "cosyvoice":
            self.tts = CosyVoiceTTS(opt,self)
        elif opt.tts == "fishtts":
            self.tts = FishTTS(opt,self)
        elif opt.tts == "tencent":
            self.tts = TencentTTS(opt,self)
        elif opt.tts == "doubao":
            self.tts = DoubaoTTS(opt,self)
        elif opt.tts == "indextts2":
            self.tts = IndexTTS2(opt,self)
        elif opt.tts == "azuretts":
            self.tts = AzureTTS(opt,self)
        elif opt.tts == "bailian_cosyvoice":
            self.tts = BailianCosyVoiceTTS(opt,self)
        elif opt.tts == "generate_audio":
            self.tts = GenerateAudioTTS(opt,self)

        self.speaking = False

        self.recording = False
        self._record_video_pipe = None
        self._record_audio_pipe = None
        self.width = self.height = 0

        # Timing statistics for performance monitoring
        self.timing_stats = {
            'llm_start_time': None,
            'llm_end_time': None,
            'tts_start_time': None,
            'tts_end_time': None,
            'total_start_time': None,
            'total_end_time': None,
            'llm_time': None,
            'tts_time': None,
            'total_time': None
        }
        
        # Store LLM response text for display
        self.llm_response_text = ""

        self.curr_state=0
        self.custom_img_cycle = {}
        self.custom_audio_cycle = {}
        self.custom_audio_index = {}
        self.custom_index = {}
        self.custom_opt = {}
        self.__loadcustom()

    def put_msg_txt(self,msg,datainfo:dict={}):
        # Record TTS start time if this is the first TTS message
        import time
        if self.timing_stats['tts_start_time'] is None:
            self.timing_stats['tts_start_time'] = time.perf_counter()
        self.tts.put_msg_txt(msg,datainfo)
    
    def put_audio_frame(self,audio_chunk,datainfo:dict={}): #16khz 20ms pcm
        self.asr.put_audio_frame(audio_chunk,datainfo)

    def put_audio_file(self,filebyte,datainfo:dict={}): 
        input_stream = BytesIO(filebyte)
        stream = self.__create_bytes_stream(input_stream)
        streamlen = stream.shape[0]
        idx=0
        while streamlen >= self.chunk:  #and self.state==State.RUNNING
            self.put_audio_frame(stream[idx:idx+self.chunk],datainfo)
            streamlen -= self.chunk
            idx += self.chunk
    
    def __create_bytes_stream(self,byte_stream):
        #byte_stream=BytesIO(buffer)
        stream, sample_rate = sf.read(byte_stream) # [T*sample_rate,] float64
        logger.info(f'[INFO]put audio stream {sample_rate}: {stream.shape}')
        stream = stream.astype(np.float32)

        if stream.ndim > 1:
            logger.info(f'[WARN] audio has {stream.shape[1]} channels, only use the first.')
            stream = stream[:, 0]
    
        if sample_rate != self.sample_rate and stream.shape[0]>0:
            logger.info(f'[WARN] audio sample rate is {sample_rate}, resampling into {self.sample_rate}.')
            stream = resampy.resample(x=stream, sr_orig=sample_rate, sr_new=self.sample_rate)

        return stream

    def flush_talk(self):
        self.tts.flush_talk()
        self.asr.flush_talk()

    def is_speaking(self)->bool:
        return self.speaking
    
    def __loadcustom(self):
        for item in self.opt.customopt:
            logger.info(item)
            input_img_list = glob.glob(os.path.join(item['imgpath'], '*.[jpJP][pnPN]*[gG]'))
            input_img_list = sorted(input_img_list, key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            self.custom_img_cycle[item['audiotype']] = read_imgs(input_img_list)
            self.custom_audio_cycle[item['audiotype']], sample_rate = sf.read(item['audiopath'], dtype='float32')
            self.custom_audio_index[item['audiotype']] = 0
            self.custom_index[item['audiotype']] = 0
            self.custom_opt[item['audiotype']] = item

    def init_customindex(self):
        self.curr_state=0
        for key in self.custom_audio_index:
            self.custom_audio_index[key]=0
        for key in self.custom_index:
            self.custom_index[key]=0

    def notify(self,eventpoint):
        logger.info("notify:%s",eventpoint)

    def start_recording(self):
        """开始录制视频"""
        if self.recording:
            return

        command = ['ffmpeg',
                    '-y', '-an',
                    '-f', 'rawvideo',
                    '-vcodec','rawvideo',
                    '-pix_fmt', 'bgr24', #像素格式
                    '-s', "{}x{}".format(self.width, self.height),
                    '-r', str(self.video_fps),
                    '-i', '-',
                    '-pix_fmt', 'yuv420p', 
                    '-vcodec', "h264",
                    #'-f' , 'flv',                  
                    f'temp{self.opt.sessionid}.mp4']
        self._record_video_pipe = subprocess.Popen(command, shell=False, stdin=subprocess.PIPE)

        acommand = ['ffmpeg',
                    '-y', '-vn',
                    '-f', 's16le',
                    #'-acodec','pcm_s16le',
                    '-ac', '1',
                    '-ar', '16000',
                    '-i', '-',
                    '-acodec', 'aac',
                    #'-f' , 'wav',                  
                    f'temp{self.opt.sessionid}.aac']
        self._record_audio_pipe = subprocess.Popen(acommand, shell=False, stdin=subprocess.PIPE)

        self.recording = True
        # self.recordq_video.queue.clear()
        # self.recordq_audio.queue.clear()
        # self.container = av.open(path, mode="w")
    
        # process_thread = Thread(target=self.record_frame, args=())
        # process_thread.start()
    
    def record_video_data(self,image):
        if self.width == 0:
            print("image.shape:",image.shape)
            self.height,self.width,_ = image.shape
        if self.recording:
            self._record_video_pipe.stdin.write(image.tostring())

    def record_audio_data(self,frame):
        if self.recording:
            self._record_audio_pipe.stdin.write(frame.tostring())
    
    # def record_frame(self): 
    #     videostream = self.container.add_stream("libx264", rate=25)
    #     videostream.codec_context.time_base = Fraction(1, 25)
    #     audiostream = self.container.add_stream("aac")
    #     audiostream.codec_context.time_base = Fraction(1, 16000)
    #     init = True
    #     framenum = 0       
    #     while self.recording:
    #         try:
    #             videoframe = self.recordq_video.get(block=True, timeout=1)
    #             videoframe.pts = framenum #int(round(framenum*0.04 / videostream.codec_context.time_base))
    #             videoframe.dts = videoframe.pts
    #             if init:
    #                 videostream.width = videoframe.width
    #                 videostream.height = videoframe.height
    #                 init = False
    #             for packet in videostream.encode(videoframe):
    #                 self.container.mux(packet)
    #             for k in range(2):
    #                 audioframe = self.recordq_audio.get(block=True, timeout=1)
    #                 audioframe.pts = int(round((framenum*2+k)*0.02 / audiostream.codec_context.time_base))
    #                 audioframe.dts = audioframe.pts
    #                 for packet in audiostream.encode(audioframe):
    #                     self.container.mux(packet)
    #             framenum += 1
    #         except queue.Empty:
    #             print('record queue empty,')
    #             continue
    #         except Exception as e:
    #             print(e)
    #             #break
    #     for packet in videostream.encode(None):
    #         self.container.mux(packet)
    #     for packet in audiostream.encode(None):
    #         self.container.mux(packet)
    #     self.container.close()
    #     self.recordq_video.queue.clear()
    #     self.recordq_audio.queue.clear()
    #     print('record thread stop')
		
    def stop_recording(self):
        """停止录制视频"""
        if not self.recording:
            return
        self.recording = False 
        self._record_video_pipe.stdin.close()  #wait() 
        self._record_video_pipe.wait()
        self._record_audio_pipe.stdin.close()
        self._record_audio_pipe.wait()
        cmd_combine_audio = f"ffmpeg -y -i temp{self.opt.sessionid}.aac -i temp{self.opt.sessionid}.mp4 -c:v copy -c:a copy data/record.mp4"
        os.system(cmd_combine_audio) 
        #os.remove(output_path)

    def mirror_index(self,size, index):
        #size = len(self.coord_list_cycle)
        turn = index // size
        res = index % size
        if turn % 2 == 0:
            return res
        else:
            return size - res - 1 
    
    def get_audio_stream(self,audiotype):
        idx = self.custom_audio_index[audiotype]
        stream = self.custom_audio_cycle[audiotype][idx:idx+self.chunk]
        self.custom_audio_index[audiotype] += self.chunk
        if self.custom_audio_index[audiotype]>=self.custom_audio_cycle[audiotype].shape[0]:
            self.curr_state = 1  #当前视频不循环播放，切换到静音状态
        return stream
    
    def set_custom_state(self,audiotype, reinit=True):
        print('set_custom_state:',audiotype)
        if self.custom_audio_index.get(audiotype) is None:
            return
        self.curr_state = audiotype
        if reinit:
            self.custom_audio_index[audiotype] = 0
            self.custom_index[audiotype] = 0

    def process_frames(self,quit_event,loop=None,audio_track=None,video_track=None):
        enable_transition = False  # 设置为False禁用过渡效果，True启用
        
        if enable_transition:
            _last_speaking = False
            _transition_start = time.time()
            _transition_duration = 0.1  # 过渡时间
            _last_silent_frame = None  # 静音帧缓存
            _last_speaking_frame = None  # 说话帧缓存
        
        audio_tmp = None
        audio_thread = None
        preview_window = None
        vircam = None

        if self.opt.transport in ('virtualcam','window'):
            audio_tmp = queue.Queue(maxsize=3000)
            audio_thread = Thread(
                target=play_audio,
                args=(quit_event, audio_tmp, self.opt),
                daemon=True,
                name="pyaudio_stream"
            )
            audio_thread.start()

        if self.opt.transport=='virtualcam':
            import pyvirtualcam
            vircam = None
        elif self.opt.transport=='window':
            preview_window = PreviewWindow(
                title=getattr(self.opt, 'preview_title', 'LiveTalking Preview'),
                width=self.opt.W,
                height=self.opt.H
            )
        
        # 帧率控制相关变量
        last_frame_time = time.perf_counter()
        last_combine_frame = None
        target_interval = self.frame_interval
        
        while not quit_event.is_set():
            # 基于时间的帧率控制
            current_time = time.perf_counter()
            elapsed = current_time - last_frame_time
            
            # 如果还没到显示时间，先等待
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)
            
            # 尝试从队列获取新帧（非阻塞）
            try:
                res_frame,idx,audio_frames = self.res_frame_queue.get(block=False)
            except queue.Empty:
                # 队列为空时，如果有缓存帧，使用它来保持流畅度
                if last_combine_frame is not None:
                    combine_frame = last_combine_frame
                    # 直接显示缓存的帧（跳过处理逻辑）
                    if self.opt.transport=='window':
                        if not preview_window.show(combine_frame):
                            logger.info('preview window closed by user')
                            quit_event.set()
                            break
                    elif self.opt.transport=='virtualcam':
                        if vircam:
                            vircam.send(combine_frame)
                    elif self.opt.transport not in ('virtualcam','window'): #webrtc
                        image = combine_frame
                        new_frame = VideoFrame.from_ndarray(image, format="bgr24")
                        asyncio.run_coroutine_threadsafe(video_track._queue.put((new_frame,None)), loop)
                    self.record_video_data(combine_frame)
                    target_interval = self.frame_interval
                    
                    last_frame_time = time.perf_counter()
                    if self.opt.transport=='virtualcam':
                        vircam.sleep_until_next_frame()
                    continue
                else:
                    # 没有缓存帧，等待新帧（带超时）
                    try:
                        res_frame,idx,audio_frames = self.res_frame_queue.get(block=True, timeout=0.05)
                    except queue.Empty:
                        # 如果超时仍无帧，更新帧时间戳并继续循环
                        last_frame_time = time.perf_counter()
                        target_interval = self.frame_interval
                        continue
            
            if enable_transition:
                # 检测状态变化
                current_speaking = not (audio_frames[0][1]!=0 and audio_frames[1][1]!=0)
                if current_speaking != _last_speaking:
                    logger.info(f"状态切换：{'说话' if _last_speaking else '静音'} → {'说话' if current_speaking else '静音'}")
                    _transition_start = time.time()
                _last_speaking = current_speaking

            if audio_frames[0][1]!=0 and audio_frames[1][1]!=0: #全为静音数据，只需要取fullimg
                self.speaking = False
                audiotype = audio_frames[0][1]
                if self.custom_index.get(audiotype) is not None: #有自定义视频
                    mirindex = self.mirror_index(len(self.custom_img_cycle[audiotype]),self.custom_index[audiotype])
                    target_frame = self.custom_img_cycle[audiotype][mirindex]
                    self.custom_index[audiotype] += 1
                else:
                    target_frame = self.frame_list_cycle[idx]
                
                if enable_transition:
                    # 说话→静音过渡
                    if time.time() - _transition_start < _transition_duration and _last_speaking_frame is not None:
                        alpha = min(1.0, (time.time() - _transition_start) / _transition_duration)
                        combine_frame = cv2.addWeighted(_last_speaking_frame, 1-alpha, target_frame, alpha, 0)
                    else:
                        combine_frame = target_frame
                    # 缓存静音帧
                    _last_silent_frame = combine_frame.copy()
                else:
                    combine_frame = target_frame
            else:
                self.speaking = True
                try:
                    current_frame = self.paste_back_frame(res_frame,idx)
                except Exception as e:
                    logger.warning(f"paste_back_frame error: {e}")
                    continue
                if enable_transition:
                    # 静音→说话过渡
                    if time.time() - _transition_start < _transition_duration and _last_silent_frame is not None:
                        alpha = min(1.0, (time.time() - _transition_start) / _transition_duration)
                        combine_frame = cv2.addWeighted(_last_silent_frame, 1-alpha, current_frame, alpha, 0)
                    else:
                        combine_frame = current_frame
                    # 缓存说话帧
                    _last_speaking_frame = combine_frame.copy()
                else:
                    combine_frame = current_frame

            cv2.putText(combine_frame, "LiveTalking", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (128,128,128), 1)
            
            # 缓存当前帧（用于队列为空时保持流畅度）
            last_combine_frame = combine_frame.copy()
            
            if self.opt.transport=='virtualcam':
                if vircam==None:
                    height, width,_= combine_frame.shape
                    vircam = pyvirtualcam.Camera(width=width, height=height, fps=self.video_fps, fmt=pyvirtualcam.PixelFormat.BGR,print_fps=True)
                vircam.send(combine_frame)
            elif self.opt.transport=='window':
                if not preview_window.show(combine_frame):
                    logger.info('preview window closed by user')
                    quit_event.set()
                    break
            else: #webrtc
                image = combine_frame
                new_frame = VideoFrame.from_ndarray(image, format="bgr24")
                asyncio.run_coroutine_threadsafe(video_track._queue.put((new_frame,None)), loop)
            self.record_video_data(combine_frame)

            for audio_frame in audio_frames:
                frame,type,eventpoint = audio_frame
                if frame.dtype != np.float32:
                    frame = frame.astype(np.float32)
                frame = np.clip(frame, -1.0, 1.0)
                pcm16 = (frame * 32767.0).astype(np.int16)

                if self.opt.transport in ('virtualcam','window'):
                    audio_tmp.put(pcm16.tobytes())
                else: #webrtc
                    new_frame = AudioFrame(format='s16', layout='mono', samples=pcm16.shape[0])
                    new_frame.planes[0].update(pcm16.tobytes())
                    new_frame.sample_rate=16000
                    asyncio.run_coroutine_threadsafe(audio_track._queue.put((new_frame,eventpoint)), loop)
                self.record_audio_data(pcm16)
            
            audio_chunks = len(audio_frames) if audio_frames else 0
            audio_interval = (audio_chunks * self.chunk) / self.sample_rate if audio_chunks else 0.0
            target_interval = max(self.frame_interval, audio_interval) if audio_interval > 0 else self.frame_interval
            
            # 更新帧时间戳
            last_frame_time = time.perf_counter()
            
            if self.opt.transport=='virtualcam':
                vircam.sleep_until_next_frame()
        if self.opt.transport=='virtualcam':
            if audio_thread:
                audio_thread.join()
            if vircam:
                vircam.close()
        elif self.opt.transport=='window':
            if preview_window:
                preview_window.close()
            if audio_thread:
                audio_thread.join()
        logger.info('basereal process_frames thread stop') 

    def _resize_frame(self, frame: np.ndarray, size) -> np.ndarray:
        """
        Resize helper that prefers CUDA acceleration when available.
        """
        width, height = map(int, size)
        frame = np.ascontiguousarray(frame)
        if self._gpu_resize_enabled and self._gpu_resize_src is not None:
            try:
                self._gpu_resize_src.upload(frame)
                resized_gpu = cv2.cuda.resize(self._gpu_resize_src, (width, height))
                return resized_gpu.download()
            except Exception as exc:
                logger.warning("CUDA resize failed, fallback to CPU resize: %s", exc)
                self._gpu_resize_enabled = False
        return cv2.resize(frame, (width, height))
    
    # def process_custom(self,audiotype:int,idx:int):
    #     if self.curr_state!=audiotype: #从推理切到口播
    #         if idx in self.switch_pos:  #在卡点位置可以切换
    #             self.curr_state=audiotype
    #             self.custom_index=0
    #     else:
    #         self.custom_index+=1