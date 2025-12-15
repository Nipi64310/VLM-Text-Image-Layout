# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - 数据模型定义

定义模块中使用的所有数据结构。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


class ReferenceType(Enum):
    """引用类型枚举"""
    IMAGE = "image"
    TABLE = "table"


@dataclass
class ImageRef:
    """
    图表引用信息
    
    Attributes:
        page_num: 页码（从1开始）
        crop_box: 裁剪框坐标 [x1, y1, x2, y2]（千分位坐标 0-999）
        title: 图表标题
        ref_type: 引用类型（图片或表格）
        original_text: 原始引用文本
    """
    page_num: int
    crop_box: List[int]
    title: str
    ref_type: ReferenceType = ReferenceType.IMAGE
    original_text: str = ""
    
    @property
    def x1(self) -> int:
        return self.crop_box[0]
    
    @property
    def y1(self) -> int:
        return self.crop_box[1]
    
    @property
    def x2(self) -> int:
        return self.crop_box[2]
    
    @property
    def y2(self) -> int:
        return self.crop_box[3]
    
    @property
    def width(self) -> int:
        return self.x2 - self.x1
    
    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass
class PageInfo:
    """
    PDF页面信息
    
    Attributes:
        page_num: 页码（从1开始）
        local_path: 本地图片路径
        remote_url: 云端图片URL
        width: 图片宽度
        height: 图片高度
    """
    page_num: int
    local_path: str = ""
    remote_url: str = ""
    width: int = 0
    height: int = 0


@dataclass
class ReaderConfig:
    """
    阅读器配置
    
    Attributes:
        api_key: 智谱AI API密钥
        model: 使用的模型名称
        dpi: PDF转图片的DPI
        image_format: 输出图片格式
        enable_thinking: 是否启用思考模式
        temperature: 生成温度
        max_tokens: 最大生成token数
        store_bucket: 存储桶名称
        store_prefix: 存储路径前缀
        url_expire_seconds: URL过期时间（秒）
    """
    api_key: str
    model: str = "glm-4.6v"
    dpi: int = 150
    image_format: str = "png"
    enable_thinking: bool = True
    temperature: float = 0.7
    max_tokens: int = 4096
    # 存储配置
    store_endpoint: str = ""
    store_ak: str = ""
    store_sk: str = ""
    store_bucket: str = ""
    store_provider: str = ""
    store_prefix: str = ""
    url_expire_seconds: int = 3600 * 24 * 7  # 7天


@dataclass
class StreamChunk:
    """
    流式输出块
    
    Attributes:
        content: 输出内容
        phase: 输出阶段（thinking/answer/tool_call/done）
        is_final: 是否是最终块
    """
    content: str
    phase: str = "answer"
    is_final: bool = False


@dataclass
class CroppedImage:
    """
    裁剪后的图片信息
    
    Attributes:
        ref: 原始引用信息
        local_path: 裁剪后图片本地路径
        remote_url: 裁剪后图片云端URL
    """
    ref: ImageRef
    local_path: str = ""
    remote_url: str = ""


@dataclass
class ReadResult:
    """
    阅读结果
    
    Attributes:
        content: 最终Markdown内容
        thinking: 思考过程
        image_refs: 解析出的图表引用列表
        cropped_images: 裁剪后的图片列表
    """
    content: str = ""
    thinking: str = ""
    image_refs: List[ImageRef] = field(default_factory=list)
    cropped_images: List[CroppedImage] = field(default_factory=list)

