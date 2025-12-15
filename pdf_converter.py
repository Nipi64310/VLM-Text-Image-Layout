# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - PDF转图片

使用 PyMuPDF (fitz) 将 PDF 文件的每一页转换为图片。
"""

import os
import logging
import tempfile
from typing import List, Optional
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    raise ImportError("请安装 PyMuPDF: pip install PyMuPDF")

from .models import PageInfo, ReaderConfig

logger = logging.getLogger(__name__)


class PDFConverter:
    """
    PDF转图片转换器
    
    将PDF文件的每一页转换为独立的图片文件。
    """
    
    def __init__(self, config: ReaderConfig):
        """
        初始化转换器
        
        Args:
            config: 阅读器配置
        """
        self.config = config
        self.dpi = config.dpi
        self.image_format = config.image_format
    
    def convert(
        self, 
        pdf_path: str, 
        output_dir: Optional[str] = None,
        page_range: Optional[tuple] = None
    ) -> List[PageInfo]:
        """
        将PDF转换为图片
        
        Args:
            pdf_path: PDF文件路径
            output_dir: 输出目录，默认使用临时目录
            page_range: 页码范围 (start, end)，从1开始，None表示全部页面
            
        Returns:
            PageInfo列表，包含每页的信息
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
        
        # 创建输出目录
        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="paper_reader_")
        else:
            os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"开始转换PDF: {pdf_path}")
        logger.info(f"输出目录: {output_dir}")
        
        pages: List[PageInfo] = []
        
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            logger.info(f"PDF共 {total_pages} 页")
            
            # 确定页码范围
            start_page = 1
            end_page = total_pages
            if page_range:
                start_page = max(1, page_range[0])
                end_page = min(total_pages, page_range[1])
            
            # 计算缩放比例（DPI / 72，因为PDF默认72 DPI）
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            
            for page_num in range(start_page - 1, end_page):
                page = doc[page_num]
                
                # 渲染页面为图片
                pix = page.get_pixmap(matrix=matrix)
                
                # 生成输出文件名
                output_filename = f"page_{page_num + 1:04d}.{self.image_format}"
                output_path = os.path.join(output_dir, output_filename)
                
                # 保存图片
                if self.image_format.lower() == "png":
                    pix.save(output_path)
                elif self.image_format.lower() in ["jpg", "jpeg"]:
                    pix.save(output_path, jpg_quality=95)
                else:
                    pix.save(output_path)
                
                page_info = PageInfo(
                    page_num=page_num + 1,
                    local_path=output_path,
                    width=pix.width,
                    height=pix.height
                )
                pages.append(page_info)
                
                logger.debug(f"已转换第 {page_num + 1}/{total_pages} 页: {output_path}")
            
            doc.close()
            logger.info(f"PDF转换完成，共生成 {len(pages)} 张图片")
            
        except Exception as e:
            logger.error(f"PDF转换失败: {e}")
            raise
        
        return pages
    
    def convert_single_page(
        self, 
        pdf_path: str, 
        page_num: int,
        output_path: Optional[str] = None
    ) -> PageInfo:
        """
        转换PDF的单个页面
        
        Args:
            pdf_path: PDF文件路径
            page_num: 页码（从1开始）
            output_path: 输出图片路径，默认使用临时文件
            
        Returns:
            PageInfo对象
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
        
        if output_path is None:
            fd, output_path = tempfile.mkstemp(
                suffix=f".{self.image_format}", 
                prefix=f"page_{page_num}_"
            )
            os.close(fd)
        
        try:
            doc = fitz.open(pdf_path)
            total_pages = len(doc)
            
            if page_num < 1 or page_num > total_pages:
                raise ValueError(f"页码超出范围: {page_num}，PDF共 {total_pages} 页")
            
            page = doc[page_num - 1]
            
            # 计算缩放比例
            zoom = self.dpi / 72.0
            matrix = fitz.Matrix(zoom, zoom)
            
            # 渲染页面
            pix = page.get_pixmap(matrix=matrix)
            
            # 保存图片
            if self.image_format.lower() == "png":
                pix.save(output_path)
            elif self.image_format.lower() in ["jpg", "jpeg"]:
                pix.save(output_path, jpg_quality=95)
            else:
                pix.save(output_path)
            
            page_info = PageInfo(
                page_num=page_num,
                local_path=output_path,
                width=pix.width,
                height=pix.height
            )
            
            doc.close()
            return page_info
            
        except Exception as e:
            logger.error(f"转换第 {page_num} 页失败: {e}")
            raise


def convert_pdf_to_images(
    pdf_path: str,
    output_dir: Optional[str] = None,
    dpi: int = 150,
    image_format: str = "png"
) -> List[str]:
    """
    便捷函数：将PDF转换为图片
    
    Args:
        pdf_path: PDF文件路径
        output_dir: 输出目录
        dpi: 输出DPI
        image_format: 输出格式
        
    Returns:
        图片路径列表
    """
    config = ReaderConfig(
        api_key="",  # 转换时不需要API key
        dpi=dpi,
        image_format=image_format
    )
    converter = PDFConverter(config)
    pages = converter.convert(pdf_path, output_dir)
    return [p.local_path for p in pages]


