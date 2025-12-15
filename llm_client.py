# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - LLM客户端

封装智谱AI (ZhipuAI) 的多模态大模型调用，支持流式输出。
"""

import logging
from typing import List, AsyncGenerator, Optional, Dict, Any

from zai import ZhipuAiClient

from models import ReaderConfig, PageInfo, StreamChunk, CroppedImage
from prompts import build_round2_prompt

logger = logging.getLogger(__name__)


class PaperLLMClient:
    """
    论文阅读LLM客户端
    
    封装智谱AI多模态模型的调用，支持：
    - 多图片输入
    - 流式输出
    - Thinking模式
    """
    
    def __init__(self, config: ReaderConfig):
        """
        初始化LLM客户端
        
        Args:
            config: 阅读器配置
        """
        self.config = config
        self.client = ZhipuAiClient(api_key=config.api_key)
    
    def _build_messages(
        self,
        image_urls: List[str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        构建多模态消息
        
        Args:
            image_urls: 图片URL列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            消息列表
        """
        messages = []
        
        # 添加系统提示（如果有）
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        # 构建用户消息内容
        content = []
        
        # 添加图片
        for url in image_urls:
            content.append({
                "type": "image_url",
                "image_url": {"url": url}
            })
        
        # 添加文本提示
        content.append({
            "type": "text",
            "text": prompt
        })
        
        messages.append({
            "role": "user",
            "content": content
        })
        
        return messages
    
    def chat(
        self,
        image_urls: List[str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        同步调用LLM
        
        Args:
            image_urls: 图片URL列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            LLM响应内容
        """
        messages = self._build_messages(image_urls, prompt, system_prompt)
        
        thinking_config = {"type": "enabled"} if self.config.enable_thinking else {"type": "disabled"}
        
        logger.info(f"调用LLM，图片数: {len(image_urls)}, 模型: {self.config.model}")
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            thinking=thinking_config
        )
        
        return response.choices[0].message.content
    
    def chat_stream(
        self,
        image_urls: List[str],
        prompt: str,
        system_prompt: Optional[str] = None
    ):
        """
        流式调用LLM（同步生成器）
        
        Args:
            image_urls: 图片URL列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Yields:
            StreamChunk对象
        """
        # yield StreamChunk(
        #     content="",
        #     phase="done",
        #     is_final=True
        # )
        # return
        messages = self._build_messages(image_urls, prompt, system_prompt)
        
        thinking_config = {"type": "enabled"} if self.config.enable_thinking else {"type": "disabled"}
        
        logger.info(f"流式调用LLM，图片数: {len(image_urls)}, 模型: {self.config.model}")
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            thinking=thinking_config,
            stream=True
        )
        
        current_phase = "thinking"
        
        for chunk in response:
            if not chunk.choices:
                continue
            
            delta = chunk.choices[0].delta
            
            # 检测阶段切换
            if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                # 思考阶段
                yield StreamChunk(
                    content=delta.reasoning_content,
                    phase="thinking"
                )
            elif hasattr(delta, 'content') and delta.content:
                # 回答阶段
                yield StreamChunk(
                    content=delta.content,
                    phase="answer"
                )
            
            # 检查是否结束
            if chunk.choices[0].finish_reason:
                yield StreamChunk(
                    content="",
                    phase="done",
                    is_final=True
                )
    
    async def achat(
        self,
        image_urls: List[str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        异步调用LLM
        
        Args:
            image_urls: 图片URL列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            LLM响应内容
        """
        # 智谱AI SDK 目前主要是同步的，这里用同步方法包装
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.chat(image_urls, prompt, system_prompt)
        )
    
    async def achat_stream(
        self,
        image_urls: List[str],
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> AsyncGenerator[StreamChunk, None]:
        """
        异步流式调用LLM
        
        Args:
            image_urls: 图片URL列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Yields:
            StreamChunk对象
        """
        import asyncio
        
        # 在线程池中运行同步流式调用
        loop = asyncio.get_event_loop()
        
        # 收集所有chunks然后逐个yield
        # 注意：这不是真正的流式，但可以工作
        # 如果智谱AI提供异步SDK，应该直接使用
        def collect_chunks():
            return list(self.chat_stream(image_urls, prompt, system_prompt))
        
        chunks = await loop.run_in_executor(None, collect_chunks)
        
        for chunk in chunks:
            yield chunk
    
    def read_paper_pages(
        self,
        pages: List[PageInfo],
        prompt: str,
        system_prompt: Optional[str] = None
    ):
        """
        读取论文页面（流式）
        
        Args:
            pages: 页面信息列表
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Yields:
            StreamChunk对象
        """
        # 提取所有页面的URL
        image_urls = [p.remote_url for p in pages if p.remote_url]
        
        if not image_urls:
            raise ValueError("没有可用的页面图片URL")
        
        logger.info(f"开始阅读论文，共 {len(image_urls)} 页")
        
        yield from self.chat_stream(image_urls, prompt, system_prompt)
    
    def chat_round2(
        self,
        first_round_content: str,
        cropped_images: List[CroppedImage]
    ) -> str:
        """
        第二轮 LLM 调用：整合裁剪图片 URL，生成最终内容
        
        这是 ReAct 模式的第二轮，将第一轮生成的带占位符内容
        与裁剪后的图片 URL 整合，生成最终的 Markdown 内容。
        
        Args:
            first_round_content: 第一轮生成的内容（带 !<image_ref> 占位符）
            cropped_images: 裁剪后的图片列表
            
        Returns:
            最终的 Markdown 内容（占位符已替换为 HTML <figure>）
        """
        # 构建引用映射
        reference_mapping = {}
        for cropped in cropped_images:
            reference_mapping[cropped.ref.original_text] = {
                "url": cropped.remote_url,
                "title": cropped.ref.title
            }
        
        if not reference_mapping:
            logger.info("没有图表引用需要处理，跳过第二轮调用")
            return first_round_content
        
        # 构建第二轮 prompt
        system_prompt, user_prompt = build_round2_prompt(
            first_round_content,
            reference_mapping
        )
        
        logger.info(f"第二轮 LLM 调用，处理 {len(reference_mapping)} 个图表引用")
        
        # 纯文本调用，不需要图片
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 第二轮不需要 thinking 模式，直接生成
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens
        )
        
        result = response.choices[0].message.content
        logger.info("第二轮 LLM 调用完成")
        
        return result
    
    def chat_round2_stream(
        self,
        first_round_content: str,
        cropped_images: List[CroppedImage]
    ):
        """
        第二轮 LLM 调用（流式版本）
        
        Args:
            first_round_content: 第一轮生成的内容（带占位符）
            cropped_images: 裁剪后的图片列表
            
        Yields:
            StreamChunk对象
        """
        # 构建引用映射
        reference_mapping = {}
        for cropped in cropped_images:
            reference_mapping[cropped.ref.original_text] = {
                "url": cropped.remote_url,
                "title": cropped.ref.title
            }
        
        if not reference_mapping:
            logger.info("没有图表引用需要处理，直接返回原内容")
            yield StreamChunk(content=first_round_content, phase="answer")
            yield StreamChunk(content="", phase="done", is_final=True)
            return
        
        # 构建第二轮 prompt
        system_prompt, user_prompt = build_round2_prompt(
            first_round_content,
            reference_mapping
        )
        
        logger.info(f"第二轮流式 LLM 调用，处理 {len(reference_mapping)} 个图表引用")
        
        # 纯文本调用
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True
        )
        
        for chunk in response:
            if not chunk.choices:
                continue
            
            delta = chunk.choices[0].delta
            
            if hasattr(delta, 'content') and delta.content:
                yield StreamChunk(
                    content=delta.content,
                    phase="answer"
                )
            
            if chunk.choices[0].finish_reason:
                yield StreamChunk(
                    content="",
                    phase="done",
                    is_final=True
                )


