# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - 引用解析器

解析LLM输出中的图片和表格引用标记，并替换为实际的HTML内容。
"""

import re
import json
import logging
from typing import List, Tuple, Optional, Dict

from .models import ImageRef, ReferenceType, CroppedImage

logger = logging.getLogger(__name__)


# 图片引用正则表达式
IMAGE_REF_PATTERN = re.compile(
    r'!\<image_ref\>\s*\[\s*(\d+)\s*,\s*\[\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*\]\s*,\s*"([^"]+)"\s*\]\s*\</image_ref\>',
    re.IGNORECASE
)

# 表格引用正则表达式
TABLE_REF_PATTERN = re.compile(
    r'!\<table_ref\>\s*\[\s*(\d+)\s*,\s*\[\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*\]\s*,\s*"([^"]+)"\s*\]\s*\</table_ref\>',
    re.IGNORECASE
)

# 备用格式（更宽松的匹配）
IMAGE_REF_PATTERN_ALT = re.compile(
    r'!\<image_ref\>\s*\[([^\]]+)\]\s*\</image_ref\>',
    re.IGNORECASE
)

TABLE_REF_PATTERN_ALT = re.compile(
    r'!\<table_ref\>\s*\[([^\]]+)\]\s*\</table_ref\>',
    re.IGNORECASE
)


class ReferenceParser:
    """
    图表引用解析器
    
    解析LLM输出中的 !<image_ref> 和 !<table_ref> 标记，
    提取页码、坐标和标题信息。
    """
    
    def __init__(self):
        self.image_pattern = IMAGE_REF_PATTERN
        self.table_pattern = TABLE_REF_PATTERN
        self.image_pattern_alt = IMAGE_REF_PATTERN_ALT
        self.table_pattern_alt = TABLE_REF_PATTERN_ALT
    
    def parse_references(self, text: str) -> List[ImageRef]:
        """
        从文本中解析所有图表引用
        
        Args:
            text: 包含引用标记的文本
            
        Returns:
            ImageRef列表
        """
        refs: List[ImageRef] = []
        
        # 解析图片引用
        for match in self.image_pattern.finditer(text):
            try:
                page_num = int(match.group(1))
                x1 = int(match.group(2))
                y1 = int(match.group(3))
                x2 = int(match.group(4))
                y2 = int(match.group(5))
                title = match.group(6)
                
                ref = ImageRef(
                    page_num=page_num,
                    crop_box=[x1, y1, x2, y2],
                    title=title,
                    ref_type=ReferenceType.IMAGE,
                    original_text=match.group(0)
                )
                refs.append(ref)
                logger.debug(f"解析图片引用: {title} @ page {page_num}")
            except Exception as e:
                logger.warning(f"解析图片引用失败: {e}")
        
        # 解析表格引用
        for match in self.table_pattern.finditer(text):
            try:
                page_num = int(match.group(1))
                x1 = int(match.group(2))
                y1 = int(match.group(3))
                x2 = int(match.group(4))
                y2 = int(match.group(5))
                title = match.group(6)
                
                ref = ImageRef(
                    page_num=page_num,
                    crop_box=[x1, y1, x2, y2],
                    title=title,
                    ref_type=ReferenceType.TABLE,
                    original_text=match.group(0)
                )
                refs.append(ref)
                logger.debug(f"解析表格引用: {title} @ page {page_num}")
            except Exception as e:
                logger.warning(f"解析表格引用失败: {e}")
        
        # 如果标准格式没有匹配到，尝试备用格式
        if not refs:
            refs.extend(self._parse_alt_format(text))
        
        logger.info(f"共解析出 {len(refs)} 个引用")
        return refs
    
    def _parse_alt_format(self, text: str) -> List[ImageRef]:
        """
        解析备用格式的引用
        
        备用格式更宽松，尝试从JSON-like内容中提取信息
        """
        refs: List[ImageRef] = []
        
        # 尝试图片备用格式
        for match in self.image_pattern_alt.finditer(text):
            try:
                content = match.group(1)
                ref = self._parse_ref_content(content, ReferenceType.IMAGE, match.group(0))
                if ref:
                    refs.append(ref)
            except Exception as e:
                logger.debug(f"备用格式解析失败: {e}")
        
        # 尝试表格备用格式
        for match in self.table_pattern_alt.finditer(text):
            try:
                content = match.group(1)
                ref = self._parse_ref_content(content, ReferenceType.TABLE, match.group(0))
                if ref:
                    refs.append(ref)
            except Exception as e:
                logger.debug(f"备用格式解析失败: {e}")
        
        return refs
    
    def _parse_ref_content(
        self, 
        content: str, 
        ref_type: ReferenceType,
        original_text: str
    ) -> Optional[ImageRef]:
        """
        解析引用内容字符串
        
        尝试从类似 "4, [[142, 93, 856, 343]], \"Figure 2: ...\"" 的格式中提取信息
        """
        try:
            # 尝试将内容包装成JSON数组并解析
            json_str = f"[{content}]"
            data = json.loads(json_str)
            
            if len(data) >= 3:
                page_num = int(data[0])
                crop_box = data[1][0] if isinstance(data[1][0], list) else data[1]
                title = str(data[2])
                
                return ImageRef(
                    page_num=page_num,
                    crop_box=[int(x) for x in crop_box],
                    title=title,
                    ref_type=ref_type,
                    original_text=original_text
                )
        except json.JSONDecodeError:
            pass
        
        # 使用正则表达式尝试提取
        try:
            # 提取页码
            page_match = re.search(r'^(\d+)', content.strip())
            if not page_match:
                return None
            page_num = int(page_match.group(1))
            
            # 提取坐标框
            coords_match = re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', content)
            if not coords_match:
                return None
            crop_box = [int(coords_match.group(i)) for i in range(1, 5)]
            
            # 提取标题
            title_match = re.search(r'"([^"]+)"', content)
            title = title_match.group(1) if title_match else "Untitled"
            
            return ImageRef(
                page_num=page_num,
                crop_box=crop_box,
                title=title,
                ref_type=ref_type,
                original_text=original_text
            )
        except Exception:
            return None
    
    def replace_references(
        self,
        text: str,
        cropped_images: List[CroppedImage]
    ) -> str:
        """
        将文本中的引用标记替换为HTML figure块
        
        Args:
            text: 原始文本
            cropped_images: 裁剪后的图片列表（包含URL）
            
        Returns:
            替换后的文本
        """
        result = text
        
        # 建立引用到URL的映射
        ref_url_map: Dict[str, str] = {}
        for cropped in cropped_images:
            ref_url_map[cropped.ref.original_text] = cropped.remote_url
        
        # 替换每个引用
        for original_text, url in ref_url_map.items():
            # 从原始文本中提取标题
            ref = self._extract_ref_from_original(original_text)
            if ref:
                html = self._generate_figure_html(url, ref.title)
                result = result.replace(original_text, html)
        
        return result
    
    def _extract_ref_from_original(self, original_text: str) -> Optional[ImageRef]:
        """从原始引用文本中提取信息"""
        # 尝试图片格式
        match = self.image_pattern.search(original_text)
        if match:
            return ImageRef(
                page_num=int(match.group(1)),
                crop_box=[int(match.group(i)) for i in range(2, 6)],
                title=match.group(6),
                ref_type=ReferenceType.IMAGE,
                original_text=original_text
            )
        
        # 尝试表格格式
        match = self.table_pattern.search(original_text)
        if match:
            return ImageRef(
                page_num=int(match.group(1)),
                crop_box=[int(match.group(i)) for i in range(2, 6)],
                title=match.group(6),
                ref_type=ReferenceType.TABLE,
                original_text=original_text
            )
        
        return None
    
    def _generate_figure_html(self, url: str, title: str) -> str:
        """
        生成HTML figure块
        
        Args:
            url: 图片URL
            title: 图片标题
            
        Returns:
            HTML字符串
        """
        return f'''
<figure style="text-align: center;">
  <img src="{url}" alt="{title}">
  <figcaption>{title}</figcaption>
</figure>
'''


def parse_references(text: str) -> List[ImageRef]:
    """
    便捷函数：解析文本中的所有引用
    
    Args:
        text: 包含引用标记的文本
        
    Returns:
        ImageRef列表
    """
    parser = ReferenceParser()
    return parser.parse_references(text)


def replace_references_with_html(
    text: str,
    cropped_images: List[CroppedImage]
) -> str:
    """
    便捷函数：将引用替换为HTML
    
    Args:
        text: 原始文本
        cropped_images: 裁剪后的图片列表
        
    Returns:
        替换后的文本
    """
    parser = ReferenceParser()
    return parser.replace_references(text, cropped_images)


