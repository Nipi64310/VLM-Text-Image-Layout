# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - 图片处理

包含图片上传到云端和根据坐标裁剪图片的功能。
支持 GLM-4V 模型的坐标转换（从模型resize后的坐标转换回原始坐标）。
"""

import os
import math
import logging
import tempfile
import uuid
from typing import List, Optional, Tuple
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    raise ImportError("请安装 Pillow: pip install Pillow")

from xxxx import StoreDao

from models import PageInfo, ImageRef, CroppedImage, ReaderConfig

logger = logging.getLogger(__name__)


def thousandth_to_pixel(
    coord: List[int],
    image_width: int,
    image_height: int
) -> List[int]:
    """
    将千分位坐标 (0-999) 转换为像素坐标
    
    GLM-4.6V 模型输出的坐标是千分位坐标，范围 0-999，
    需要根据图片实际尺寸转换为像素坐标。
    
    Args:
        coord: [x1, y1, x2, y2] 千分位坐标 (0-999)
        image_width: 图片宽度（像素）
        image_height: 图片高度（像素）
    
    Returns:
        [x1, y1, x2, y2] 像素坐标
    """
    x1 = int(coord[0] / 1000 * image_width)
    y1 = int(coord[1] / 1000 * image_height)
    x2 = int(coord[2] / 1000 * image_width)
    y2 = int(coord[3] / 1000 * image_height)
    return [x1, y1, x2, y2]


def glm46v_smart_resize(
    height: int,
    width: int,
    patch_size: int = 14,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    min_pixels: int = 12544,        # 112 * 112，来自 preprocessor_config.json
    max_pixels: int = 9633792,      # 来自 preprocessor_config.json
) -> Tuple[int, int]:
    """
    计算 GLM-4.6V 模型对图片进行 resize 后的尺寸
    
    完全复刻 HuggingFace transformers 中 Glm46VImageProcessor 的 smart_resize 逻辑。
    
    Args:
        height: 原始图片高度
        width: 原始图片宽度
        patch_size: vision encoder 的 patch 大小，默认 14
        merge_size: merge 大小，默认 2
        temporal_patch_size: 时间维度 patch 大小，默认 2
        min_pixels: 最小像素数 (shortest_edge)，默认 12544
        max_pixels: 最大像素数 (longest_edge)，默认 9633792
        
    Returns:
        (resized_height, resized_width) 元组
    """
    factor = patch_size * merge_size  # 28
    num_frames = temporal_patch_size  # 对于单张图片，使用 temporal_patch_size
    temporal_factor = temporal_patch_size
    
    # 检查输入有效性
    if num_frames < temporal_factor:
        raise ValueError(f"num_frames:{num_frames} must be >= temporal_factor:{temporal_factor}")
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be >= factor:{factor}")
    
    # 舍入到 factor 的倍数
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = round(num_frames / temporal_factor) * temporal_factor
    
    # 如果超过最大像素，按比例缩小
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((num_frames * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    # 如果小于最小像素，按比例放大
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    
    return h_bar, w_bar


# 保持向后兼容的别名
glm4v_smart_resize = glm46v_smart_resize


def convert_coords_to_original(
    crop_box: List[int],
    original_width: int,
    original_height: int,
    patch_size: int = 14,
    merge_size: int = 2,
) -> List[int]:
    """
    将 GLM-4V 模型输出的坐标转换回原始图片坐标
    
    模型输出的坐标是基于 resize 后的图片尺寸，需要转换回原始尺寸。
    
    Args:
        crop_box: 模型输出的坐标 [x1, y1, x2, y2]
        original_width: 原始图片宽度
        original_height: 原始图片高度
        patch_size: GLM-4V patch 大小，默认 14
        merge_size: GLM-4V merge 大小，默认 2
        
    Returns:
        转换后的坐标 [x1, y1, x2, y2]
    """
    # 计算模型 resize 后的尺寸
    resized_height, resized_width = glm4v_smart_resize(
        original_height, 
        original_width,
        patch_size=patch_size,
        merge_size=merge_size
    )
    
    # 计算缩放比例
    scale_x = original_width / resized_width
    scale_y = original_height / resized_height
    
    # 转换坐标
    x1 = int(crop_box[0] * scale_x)
    y1 = int(crop_box[1] * scale_y)
    x2 = int(crop_box[2] * scale_x)
    y2 = int(crop_box[3] * scale_y)
    
    logger.debug(
        f"坐标转换: 原始尺寸={original_width}x{original_height}, "
        f"resize后={resized_width}x{resized_height}, "
        f"scale=({scale_x:.3f}, {scale_y:.3f}), "
        f"模型坐标={crop_box} -> 原始坐标=[{x1}, {y1}, {x2}, {y2}]"
    )
    
    return [x1, y1, x2, y2]


class ImageProcessor:
    """
    图片处理器
    
    负责图片的上传和裁剪功能。
    """
    
    def __init__(self, config: ReaderConfig):
        """
        初始化图片处理器
        
        Args:
            config: 阅读器配置
        """
        self.config = config
        self._store_dao: Optional[StoreDao] = None
    
    @property
    def store_dao(self) -> StoreDao:
        """延迟初始化 StoreDao"""
        if self._store_dao is None:
            self._store_dao = StoreDao()
            self._store_dao.init(
                self.config.store_endpoint,
                self.config.store_ak,
                self.config.store_sk,
                self.config.store_bucket,
                self.config.store_provider
            )
        return self._store_dao
    
    def upload_image(self, local_path: str, remote_key: Optional[str] = None) -> str:
        """
        上传图片到云端
        
        Args:
            local_path: 本地图片路径
            remote_key: 云端存储键名，默认自动生成
            
        Returns:
            图片的访问URL
        """
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"图片文件不存在: {local_path}")
        
        if remote_key is None:
            # 自动生成存储键名
            ext = Path(local_path).suffix
            unique_id = uuid.uuid4().hex[:12]
            filename = Path(local_path).stem
            remote_key = f"{self.config.store_prefix}/{filename}_{unique_id}{ext}"
        
        logger.debug(f"上传图片: {local_path} -> {remote_key}")
        
        if self.store_dao.upload_from_file(remote_key, local_path):
            url = self.store_dao.generate_url(remote_key, self.config.url_expire_seconds)
            logger.info(f"图片上传成功: {url}")
            return url
        else:
            raise RuntimeError(f"图片上传失败: {local_path}")
    
    def upload_pages(self, pages: List[PageInfo]) -> List[PageInfo]:
        """
        批量上传页面图片
        
        Args:
            pages: PageInfo列表
            
        Returns:
            更新了remote_url的PageInfo列表
        """
        logger.info(f"开始上传 {len(pages)} 张页面图片")
        
        for page in pages:
            if not page.local_path:
                continue
            
            try:
                url = self.upload_image(page.local_path)
                page.remote_url = url
            except Exception as e:
                logger.error(f"上传第 {page.page_num} 页失败: {e}")
                raise
        
        logger.info(f"所有页面图片上传完成")
        return pages
    
    def crop_image(
        self, 
        image_path: str, 
        crop_box: List[int],
        output_path: Optional[str] = None,
        padding: int = 0,
        is_thousandth: bool = True
    ) -> str:
        """
        裁剪图片
        
        GLM-4.6V 模型输出的坐标是**千分位坐标**（0-999 范围），
        会自动转换为像素坐标进行裁剪。
        
        Args:
            image_path: 输入图片路径
            crop_box: 裁剪框 [x1, y1, x2, y2]
            output_path: 输出路径，默认使用临时文件
            padding: 向外扩展的像素数（可选，用于确保不会裁掉边界内容）
            is_thousandth: 坐标是否为千分位坐标 (0-999)，默认 True
            
        Returns:
            裁剪后图片的路径
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图片文件不存在: {image_path}")
        
        if output_path is None:
            ext = Path(image_path).suffix
            fd, output_path = tempfile.mkstemp(suffix=ext, prefix="cropped_")
            os.close(fd)
        
        try:
            with Image.open(image_path) as img:
                # 如果是千分位坐标，转换为像素坐标
                if is_thousandth:
                    pixel_box = thousandth_to_pixel(crop_box, img.width, img.height)
                    logger.info(
                        f"千分位坐标转换: {crop_box} -> {pixel_box} "
                        f"(图片尺寸: {img.width}x{img.height})"
                    )
                else:
                    pixel_box = crop_box
                
                x1, y1, x2, y2 = pixel_box
                
                # 应用 padding（向外扩展）
                if padding > 0:
                    x1 = x1 - padding
                    y1 = y1 - padding
                    x2 = x2 + padding
                    y2 = y2 + padding
                
                # 确保裁剪框在图片范围内
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img.width, x2)
                y2 = min(img.height, y2)
                
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(
                        f"无效的裁剪框: 原始={crop_box}, 转换后={pixel_box}, "
                        f"裁剪范围=[{x1}, {y1}, {x2}, {y2}], 图片尺寸={img.width}x{img.height}"
                    )
                
                # 裁剪并保存
                cropped = img.crop((x1, y1, x2, y2))
                cropped.save(output_path)
                
                logger.info(
                    f"图片裁剪完成: {output_path}, "
                    f"千分位坐标={crop_box}, 像素坐标=[{x1}, {y1}, {x2}, {y2}], "
                    f"裁剪尺寸={cropped.size}"
                )
                
        except Exception as e:
            logger.error(f"图片裁剪失败: {e}")
            raise
        
        return output_path
    
    def crop_and_upload(
        self,
        page: PageInfo,
        ref: ImageRef
    ) -> CroppedImage:
        """
        裁剪图片并上传
        
        Args:
            page: 页面信息
            ref: 图表引用信息
            
        Returns:
            裁剪后的图片信息
        """
        # 裁剪图片
        cropped_path = self.crop_image(page.local_path, ref.crop_box)
        
        # 上传裁剪后的图片
        url = self.upload_image(cropped_path)
        
        return CroppedImage(
            ref=ref,
            local_path=cropped_path,
            remote_url=url
        )
    
    def process_references(
        self,
        pages: List[PageInfo],
        refs: List[ImageRef]
    ) -> List[CroppedImage]:
        """
        处理所有图表引用：裁剪并上传
        
        Args:
            pages: 页面信息列表
            refs: 图表引用列表
            
        Returns:
            裁剪后的图片列表
        """
        logger.info(f"开始处理 {len(refs)} 个图表引用")
        
        # 创建页码到页面的映射
        page_map = {p.page_num: p for p in pages}
        
        cropped_images: List[CroppedImage] = []
        
        for ref in refs:
            if ref.page_num not in page_map:
                logger.warning(f"引用的页码不存在: {ref.page_num}")
                continue
            
            page = page_map[ref.page_num]
            
            try:
                cropped = self.crop_and_upload(page, ref)
                cropped_images.append(cropped)
                logger.debug(f"处理引用完成: {ref.title}")
            except Exception as e:
                logger.error(f"处理引用失败 [{ref.title}]: {e}")
                # 继续处理其他引用
        
        logger.info(f"图表引用处理完成，成功 {len(cropped_images)}/{len(refs)} 个")
        return cropped_images


def crop_image_from_coords(
    image_path: str,
    crop_box: List[int],
    output_path: Optional[str] = None,
    padding: int = 0,
    is_thousandth: bool = True
) -> str:
    """
    便捷函数：根据坐标裁剪图片
    
    Args:
        image_path: 输入图片路径
        crop_box: 裁剪框 [x1, y1, x2, y2]，千分位坐标 (0-999)
        output_path: 输出路径
        padding: 向外扩展的像素数
        is_thousandth: 坐标是否为千分位坐标，默认 True
        
    Returns:
        裁剪后图片路径
    """
    config = ReaderConfig(api_key="")
    processor = ImageProcessor(config)
    return processor.crop_image(image_path, crop_box, output_path, padding, is_thousandth)

