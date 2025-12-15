# -*- coding: UTF-8 -*-
"""
论文轻松阅读模块 - Prompt模板

定义论文解读所需的各种Prompt模板。
"""


# 系统提示词
SYSTEM_PROMPT = """你是一位专业的学术论文解读专家，擅长将复杂的技术论文转换成通俗易懂的内容。

你的任务是帮助用户轻松理解论文的核心内容，让阅读像呼吸一样简单。

## 输出规范

### 图片和表格引用格式
当你需要引用论文中的图片或表格时，请使用以下格式：

**图片引用格式：**
```
!<image_ref>[页码, [[x1, y1, x2, y2]], "图片标题"]</image_ref>
```

**表格引用格式：**
```
!<table_ref>[页码, [[x1, y1, x2, y2]], "表格标题"]</table_ref>
```

其中：
- 页码：图片/表格所在的PDF页码（从1开始）
- [x1, y1, x2, y2]：图片/表格在页面上的坐标框（像素）
- 标题：图片/表格的标题或描述

### 示例
```
如图所示 !<image_ref>[3, [[120, 200, 800, 500]], "Figure 1: Model Architecture"]</image_ref>，该模型采用了...
```

## 写作风格
1. 使用通俗易懂的语言，避免过多专业术语
2. 对于必须使用的专业术语，提供简明解释
3. 使用生动的比喻和类比帮助理解
4. 结构清晰，使用适当的标题和列表
5. 突出论文的核心贡献和创新点

## 输出结构
1. 首先用一两句话概括论文的核心内容
2. 按照逻辑顺序解读论文的主要内容
3. 在适当位置引用论文中的图表
4. 最后给出简明的总结
"""


# 用户提示词模板
USER_PROMPT_TEMPLATE = """请帮我解读这篇论文，让阅读像呼吸一样简单。

{additional_instructions}

请用通俗易懂的语言解释论文的核心内容，并在适当的地方引用论文中的图表。

记住使用正确的引用格式：
- 图片：!<image_ref>[页码, [[x1, y1, x2, y2]], "标题"]</image_ref>
- 表格：!<table_ref>[页码, [[x1, y1, x2, y2]], "标题"]</table_ref>
"""


# 简洁版用户提示词
USER_PROMPT_SIMPLE = """帮我把这篇论文转成轻松阅读模式，轻松阅读的唯一标准是：让阅读像呼吸一样简单！

请：
1. 用通俗语言解释核心内容
2. 使用生动的比喻和类比
3. 在合适位置引用图表（使用 !<image_ref> 或 !<table_ref> 格式）
4. 结构清晰，重点突出
"""


# 摘要提取提示词
SUMMARY_PROMPT = """请用3-5句话概括这篇论文的核心内容：
1. 论文解决什么问题？
2. 使用了什么方法？
3. 取得了什么结果？
"""


# 关键图表识别提示词
KEY_FIGURES_PROMPT = """请识别这篇论文中最重要的图表，并说明：
1. 每个图表的位置（页码和大致坐标）
2. 图表展示的内容
3. 为什么这个图表重要

请使用以下格式列出：
!<image_ref>[页码, [[x1, y1, x2, y2]], "图表标题"]</image_ref>
- 内容说明：...
- 重要性：...
"""


# 技术细节解读提示词
TECHNICAL_DETAILS_PROMPT = """请深入解读这篇论文的技术细节：

1. **核心算法/方法**：详细解释论文提出的主要技术方案
2. **创新点**：与现有方法相比有什么不同？
3. **实验设计**：使用了哪些数据集和评估指标？
4. **结果分析**：主要实验结果说明了什么？

请在解释时引用相关的图表。
"""


def get_paper_reading_prompt(
    style: str = "simple",
    additional_instructions: str = ""
) -> tuple:
    """
    获取论文阅读提示词
    
    Args:
        style: 提示词风格
            - "simple": 简洁版
            - "detailed": 详细版
            - "summary": 摘要版
            - "technical": 技术细节版
        additional_instructions: 额外指令
        
    Returns:
        (系统提示词, 用户提示词) 元组
    """
    if style == "simple":
        user_prompt = USER_PROMPT_SIMPLE
    elif style == "detailed":
        user_prompt = USER_PROMPT_TEMPLATE.format(
            additional_instructions=additional_instructions or "请详细解读论文的每个部分。"
        )
    elif style == "summary":
        user_prompt = SUMMARY_PROMPT
    elif style == "technical":
        user_prompt = TECHNICAL_DETAILS_PROMPT
    elif style == "key_figures":
        user_prompt = KEY_FIGURES_PROMPT
    else:
        user_prompt = USER_PROMPT_SIMPLE
    
    # 如果有额外指令，附加到用户提示词
    if additional_instructions and style not in ["detailed"]:
        user_prompt = f"{user_prompt}\n\n额外要求：{additional_instructions}"
    
    return SYSTEM_PROMPT, user_prompt


# 预设的快捷提示词
PRESET_PROMPTS = {
    "easy_read": {
        "name": "轻松阅读",
        "description": "将论文转换为通俗易懂的内容",
        "system": SYSTEM_PROMPT,
        "user": USER_PROMPT_SIMPLE
    },
    "quick_summary": {
        "name": "快速摘要",
        "description": "3-5句话概括论文核心",
        "system": SYSTEM_PROMPT,
        "user": SUMMARY_PROMPT
    },
    "deep_dive": {
        "name": "深度解读",
        "description": "详细分析技术细节",
        "system": SYSTEM_PROMPT,
        "user": TECHNICAL_DETAILS_PROMPT
    },
    "find_figures": {
        "name": "图表识别",
        "description": "识别论文中的关键图表",
        "system": SYSTEM_PROMPT,
        "user": KEY_FIGURES_PROMPT
    }
}


# =============================================================================
# 第二轮 Prompt（ReAct Round 2）- 整合裁剪图片 URL，生成最终内容
# =============================================================================

ROUND2_SYSTEM_PROMPT = """你正在完成论文解读的第二阶段处理。

在第一阶段，你已经生成了论文解读内容，并使用 !<image_ref> 和 !<table_ref> 标记引用了论文中的图表。
现在，系统已经将这些标记对应的图表裁剪出来并上传到云端，你需要将这些标记替换为正确的 HTML 格式。

## 你的任务
1. 将所有 !<image_ref>...</image_ref> 和 !<table_ref>...</table_ref> 标记替换为 HTML <figure> 标签
2. 保持原有的文章结构、风格和内容不变
3. 确保替换后的内容格式正确、美观

## 输出格式
将每个引用标记替换为以下 HTML 格式：

<figure style="text-align: center;">
  <img src="图片URL" alt="图片标题">
  <figcaption>图片标题</figcaption>
</figure>

## 注意事项
- 只替换引用标记，不要修改其他任何内容
- 保持原有的 Markdown 格式
- 确保所有标记都被正确替换
- 如果某个标记没有对应的 URL，保留原始标记不变
"""


ROUND2_USER_PROMPT_TEMPLATE = """请完成论文解读的第二阶段处理：将图表引用标记替换为 HTML 格式。

## 第一阶段生成的内容
{first_round_content}

## 图表引用映射
以下是每个引用标记对应的图片 URL：

{reference_mapping}

## 要求
请将上述内容中的所有 !<image_ref>...</image_ref> 和 !<table_ref>...</table_ref> 标记，
根据映射关系替换为正确的 HTML <figure> 标签。

输出完整的替换后内容，不要遗漏任何部分。
"""


def build_round2_prompt(
    first_round_content: str,
    reference_mapping: dict
) -> tuple:
    """
    构建第二轮 LLM 调用的提示词
    
    Args:
        first_round_content: 第一轮生成的内容（带占位符）
        reference_mapping: 引用映射字典 {原始标记: {"url": "...", "title": "..."}}
        
    Returns:
        (系统提示词, 用户提示词) 元组
    """
    # 格式化引用映射为可读文本
    mapping_lines = []
    for idx, (original_text, info) in enumerate(reference_mapping.items(), 1):
        # 截取原始标记的关键部分用于显示
        if len(original_text) > 80:
            display_text = original_text[:77] + "..."
        else:
            display_text = original_text
        
        mapping_lines.append(
            f"{idx}. 标记: `{display_text}`\n"
            f"   URL: {info['url']}\n"
            f"   标题: {info['title']}"
        )
    
    mapping_text = "\n\n".join(mapping_lines) if mapping_lines else "（无引用标记）"
    
    user_prompt = ROUND2_USER_PROMPT_TEMPLATE.format(
        first_round_content=first_round_content,
        reference_mapping=mapping_text
    )
    
    return ROUND2_SYSTEM_PROMPT, user_prompt
