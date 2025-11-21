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

import time
import numpy as np

import queue
from queue import Queue
import torch.multiprocessing as mp

from basereal import BaseReal
from logger import logger


class BaseASR:
    def __init__(self, opt, parent:BaseReal = None):
        self.opt = opt
        self.parent = parent

        self.fps = opt.fps # 20 ms per frame
        self.sample_rate = 16000
        self.chunk = self.sample_rate // self.fps # 320 samples per chunk (20ms * 16000 / 1000)
        self.queue = Queue()
        self.output_queue = mp.Queue()

        self.batch_size = opt.batch_size

        self.frames = []
        self.stride_left_size = opt.l
        self.stride_right_size = opt.r
        #self.context_size = 10
        self.feat_queue = mp.Queue(2)

        #self.warm_up()

    def flush_talk(self):
        # 清空输入队列
        queue_size_before = self.queue.qsize()
        self.queue.queue.clear()
        
        # 清空frames列表，避免上一次对话的残留数据影响下一次对话
        # 这会导致mel特征提取时使用错误的上下文，造成电音和口型不同步
        frames_size_before = len(self.frames)
        self.frames = []
        
        # 清空feat_queue和output_queue中的残留数据，避免使用旧的mel特征和音频帧
        # 这些队列是多进程队列，需要循环取出直到为空
        feat_queue_size = 0
        while not self.feat_queue.empty():
            try:
                self.feat_queue.get_nowait()
                feat_queue_size += 1
            except queue.Empty:
                break
        
        output_queue_size = 0
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
                output_queue_size += 1
            except queue.Empty:
                break
        
        logger.info(f'[BaseASR] flush_talk: cleared queue({queue_size_before}), frames({frames_size_before}), feat_queue({feat_queue_size}), output_queue({output_queue_size})')

    def put_audio_frame(self,audio_chunk,datainfo:dict): #16khz 20ms pcm
        self.queue.put((audio_chunk,datainfo))

    #return frame:audio pcm; type: 0-normal speak, 1-silence; eventpoint:custom event sync with audio
    def get_audio_frame(self):        
        try:
            frame,eventpoint = self.queue.get(block=True,timeout=0.01)
            type = 0
            #print(f'[INFO] get frame {frame.shape}')
        except queue.Empty:
            if self.parent and self.parent.curr_state>1: #播放自定义音频
                frame = self.parent.get_audio_stream(self.parent.curr_state)
                type = self.parent.curr_state
            else:
                frame = np.zeros(self.chunk, dtype=np.float32)
                type = 1
            eventpoint = None

        return frame,type,eventpoint 

    #return frame:audio pcm; type: 0-normal speak, 1-silence; eventpoint:custom event sync with audio
    def get_audio_out(self): 
        return self.output_queue.get()
    
    def warm_up(self):
        for _ in range(self.stride_left_size + self.stride_right_size):
            audio_frame,type,eventpoint=self.get_audio_frame()
            self.frames.append(audio_frame)
            self.output_queue.put((audio_frame,type,eventpoint))
        for _ in range(self.stride_left_size):
            self.output_queue.get()

    def run_step(self):
        pass

    def get_next_feat(self,block,timeout):        
        return self.feat_queue.get(block,timeout)