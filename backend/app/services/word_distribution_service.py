"""智能字数分配服务 - 根据全书目标字数智能分配每章字数

解决章节字数失控问题：
- 大纲生成与字数分配联动
- 根据小说类型和长度自动调整每章字数
- 支持不同的分配策略（均匀/递增/峰值）

基于番茄小说规范（2025）：
- 章节字数: 2050-2300字/章
- 标准字数: 2200字/章
- 签约门槛: 2万字
"""
from typing import List, Dict, Optional
from enum import Enum
import math

from app.logger import get_logger

logger = get_logger(__name__)


class NovelLengthType(str, Enum):
    """小说长度类型"""
    SHORT = "short"      # 短篇: 3-10万字
    MEDIUM = "medium"    # 中篇: 10-30万字
    LONG = "long"        # 长篇: 30-100万字
    EPIC = "epic"        # 超长篇: 100万字以上


class DistributionStrategy(str, Enum):
    """字数分配策略"""
    UNIFORM = "uniform"          # 均匀分配
    INCREASING = "increasing"    # 递增分配（高潮在后）
    PEAKED = "peaked"           # 中间高两头低


class WordDistributionService:
    """智能字数分配服务

    根据全书目标字数智能分配每章字数，解决章节字数失控问题。

    基于番茄小说规范（2025）：
    - 标准章节字数: 2200字（2050-2300字中间值）
    - 签约门槛: 2万字（约10章）
    """

    # 番茄小说规范常量
    FANQIE_WORDS_PER_CHAPTER = 2200      # 番茄标准章节字数
    FANQIE_MIN_WORDS_PER_CHAPTER = 2050  # 番茄最小章节字数
    FANQIE_MAX_WORDS_PER_CHAPTER = 2300  # 番茄最大章节字数
    FANQIE_SIGNUP_THRESHOLD = 20000      # 番茄签约门槛

    # 每种小说类型的默认每章字数（统一使用番茄标准）
    DEFAULT_WORDS_PER_CHAPTER = {
        NovelLengthType.SHORT: 2200,   # 短篇：番茄标准
        NovelLengthType.MEDIUM: 2200,  # 中篇：番茄标准
        NovelLengthType.LONG: 2200,    # 长篇：番茄标准
        NovelLengthType.EPIC: 2200,    # 超长篇：番茄标准
    }

    # 字数分配阈值（基于番茄规范，适当放宽）
    MIN_WORDS_PER_CHAPTER = 1800       # 最小每章字数（番茄最小2050，留10%缓冲）
    MAX_WORDS_PER_CHAPTER = 3000       # 最大每章字数（番茄最大2300，留30%缓冲）

    def __init__(self):
        self.logger = logger

    def infer_novel_type(self, target_words: int) -> NovelLengthType:
        """根据目标字数推断小说类型

        Args:
            target_words: 全书目标字数

        Returns:
            小说长度类型
        """
        if target_words < 100000:
            return NovelLengthType.SHORT
        elif target_words < 300000:
            return NovelLengthType.MEDIUM
        elif target_words < 1000000:
            return NovelLengthType.LONG
        else:
            return NovelLengthType.EPIC

    def get_default_words_per_chapter(self, novel_type: NovelLengthType) -> int:
        """获取每种小说类型的默认每章字数

        Args:
            novel_type: 小说长度类型

        Returns:
            默认每章字数（基于番茄标准2200字）
        """
        return self.DEFAULT_WORDS_PER_CHAPTER.get(novel_type, self.FANQIE_WORDS_PER_CHAPTER)

    def distribute_for_outline_expansion(
        self,
        project_target_words: int,
        outline_count: int,
        chapters_per_outline: int,
        strategy: DistributionStrategy = DistributionStrategy.UNIFORM
    ) -> List[Dict[str, int]]:
        """为大纲展开分配字数

        Args:
            project_target_words: 全书目标字数
            outline_count: 大纲数量
            chapters_per_outline: 每个大纲展开的章节数
            strategy: 分配策略

        Returns:
            字数分配列表 [{"outline_index": 1, "words_per_chapter": 3000}, ...]
        """
        total_chapters = outline_count * chapters_per_outline
        novel_type = self.infer_novel_type(project_target_words)

        # 计算每章平均字数（预留10%缓冲）
        avg_words = int((project_target_words * 1.1) / total_chapters)

        # 根据小说类型调整
        default_words = self.get_default_words_per_chapter(novel_type)
        base_words = max(self.MIN_WORDS_PER_CHAPTER,
                        min(self.MAX_WORDS_PER_CHAPTER, avg_words))

        self.logger.info(
            f"字数分配计算: 全书{project_target_words}字, {total_chapters}章, "
            f"类型={novel_type.value}, 基础字数={base_words}"
        )

        # 为每个大纲分配字数
        distribution = []
        for outline_idx in range(1, outline_count + 1):
            words = self._calculate_chapter_words(
                outline_idx=outline_idx,
                total_outlines=outline_count,
                base_words=base_words,
                strategy=strategy
            )

            distribution.append({
                "outline_index": outline_idx,
                "words_per_chapter": words
            })

        return distribution

    def distribute_for_single_outline(
        self,
        chapter_count: int,
        estimated_words: Optional[int] = None,
        novel_type: Optional[NovelLengthType] = None,
        words_per_chapter: Optional[int] = None
    ) -> List[Dict[str, int]]:
        """为单个大纲展开的章节分配字数

        Args:
            chapter_count: 章节数量
            estimated_words: 预估总字数（可选，将被平均分配到各章）
            novel_type: 小说类型（可选，用于确定默认每章字数）
            words_per_chapter: 每章字数（可选，直接指定每章字数，优先级最高）

        Returns:
            每章字数列表 [{"chapter": 1, "estimated_words": 2200}, ...]
        """
        # 确定每章字数（优先级：words_per_chapter > estimated_words分配 > novel_type默认 > 番茄标准2200）
        if words_per_chapter:
            words_per_chapter_value = words_per_chapter
        elif estimated_words:
            words_per_chapter_value = max(
                self.MIN_WORDS_PER_CHAPTER,
                min(self.MAX_WORDS_PER_CHAPTER, estimated_words // chapter_count)
            )
        elif novel_type:
            words_per_chapter_value = self.get_default_words_per_chapter(novel_type)
        else:
            words_per_chapter_value = self.FANQIE_WORDS_PER_CHAPTER

        # 最终限制在合理范围内
        words_per_chapter_value = max(self.MIN_WORDS_PER_CHAPTER,
                                      min(self.MAX_WORDS_PER_CHAPTER, words_per_chapter_value))

        distribution = []
        for chapter_idx in range(1, chapter_count + 1):
            distribution.append({
                "chapter": chapter_idx,
                "estimated_words": words_per_chapter_value
            })

        self.logger.info(
            f"单大纲字数分配: {chapter_count}章, 每章{words_per_chapter_value}字"
        )

        return distribution

    def _calculate_chapter_words(
        self,
        outline_idx: int,
        total_outlines: int,
        base_words: int,
        strategy: DistributionStrategy
    ) -> int:
        """根据策略计算单章字数

        Args:
            outline_idx: 当前大纲索引（1-based）
            total_outlines: 总大纲数
            base_words: 基础字数
            strategy: 分配策略

        Returns:
            该章节的字数
        """
        progress = outline_idx / total_outlines

        if strategy == DistributionStrategy.UNIFORM:
            # 均匀分配
            multiplier = 1.0

        elif strategy == DistributionStrategy.INCREASING:
            # 递增分配：开篇0.8x, 高潮1.3x, 结尾1.1x
            if progress < 0.3:
                # 开篇阶段
                multiplier = 0.8
            elif progress < 0.7:
                # 发展阶段
                multiplier = 1.0 + (progress - 0.3) * 0.75  # 1.0 -> 1.3
            else:
                # 高潮和结局
                multiplier = 1.3 - (progress - 0.7) * 1.0  # 1.3 -> 1.1

        elif strategy == DistributionStrategy.PEAKED:
            # 中间高两头低：使用正弦曲线
            # peak at 0.5 (middle)
            multiplier = 0.8 + 0.5 * math.sin(progress * math.pi)

        else:
            multiplier = 1.0

        # 计算最终字数并限制范围
        final_words = int(base_words * multiplier)
        return max(self.MIN_WORDS_PER_CHAPTER,
                  min(self.MAX_WORDS_PER_CHAPTER, final_words))

    def get_word_count_instruction(
        self,
        estimated_words: int,
        chapter_count: int = 1
    ) -> str:
        """生成字数约束指令

        根据分配的字数生成相应的提示词约束。

        Args:
            estimated_words: 预估字数
            chapter_count: 章节数量

        Returns:
            字数约束指令文本
        """
        if estimated_words < 2500:
            level = "精简"
            guidance = "大纲应只包含2-3个核心情节点，避免过度展开"
        elif estimated_words <= 4000:
            level = "中等"
            guidance = "大纲可包含3-5个情节点，适度展开"
        else:
            level = "丰富"
            guidance = "大纲可包含更多细节描写和支线内容"

        return f"""<word_count_constraint priority="P0">
【本章字数限制 - 极其重要】
- 本章分配字数：{estimated_words}字（必须严格遵守）
- 内容量级：{level}级（约{estimated_words // 500}个500字段落）

⚠️ 大纲内容量必须与字数限制相匹配：
{guidance}

⚠️ 大纲过详会导致章节超字数，请精简！
⚠️ 大纲过简会导致章节内容不足，请充实！
</word_count_constraint>"""


# 全局实例
word_distribution_service = WordDistributionService()
