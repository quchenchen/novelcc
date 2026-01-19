"""大纲数量智能推荐服务（基于番茄小说规范）

根据目标字数智能推荐初始大纲数量，确保开篇达到番茄签约门槛。
"""
from typing import Dict, Any, Optional
from enum import Enum

from app.logger import get_logger

logger = get_logger(__name__)


class NovelLengthType(str, Enum):
    """小说长度类型（基于番茄小说规范）"""
    SHORT = "short"      # 短篇: 3-10万字
    MEDIUM = "medium"    # 中篇: 10-30万字
    LONG = "long"        # 长篇: 30-100万字
    EPIC = "epic"        # 超长篇: 100万字以上


class OutlineRecommendationService:
    """大纲数量智能推荐服务（基于番茄小说规范）

    番茄小说关键规范（2025）：
    - 签约门槛: 2万字即可申请
    - 章节字数: 2050-2300字/章
    - 日更建议: 4000-8000字/天
    - 建议签约字数: 3万字
    - 开篇要求: 第一章300字内主角必须出场
    """

    # 番茄小说规范常量
    FANQIE_SIGNUP_THRESHOLD = 20000      # 番茄签约门槛：2万字
    FANQIE_WORDS_PER_CHAPTER = 2200      # 番茄推荐章节字数（2050-2300中间值）
    FANQIE_MIN_WORDS_PER_CHAPTER = 2050  # 番茄最小章节字数
    FANQIE_MAX_WORDS_PER_CHAPTER = 2300  # 番茄最大章节字数
    FANQIE_RECOMMENDED_SIGNUP_WORDS = 30000  # 番茄建议签约字数：3万字

    # 小说类型字数阈值
    SHORT_NOVEL_MAX = 100000      # 短篇最大字数
    MEDIUM_NOVEL_MAX = 300000     # 中篇最大字数
    LONG_NOVEL_MAX = 1000000      # 长篇最大字数

    def __init__(self):
        self.logger = logger

    def infer_novel_type(self, target_words: int) -> NovelLengthType:
        """根据目标字数推断小说类型

        Args:
            target_words: 全书目标字数

        Returns:
            小说长度类型
        """
        if target_words < self.SHORT_NOVEL_MAX:
            return NovelLengthType.SHORT
        elif target_words < self.MEDIUM_NOVEL_MAX:
            return NovelLengthType.MEDIUM
        elif target_words < self.LONG_NOVEL_MAX:
            return NovelLengthType.LONG
        else:
            return NovelLengthType.EPIC

    def recommend_initial_outline_count(
        self,
        target_words: int,
        genre: str = "通用"
    ) -> Dict[str, Any]:
        """根据目标字数推荐初始大纲数量（基于番茄规范）

        核心原则：
        - 用户手动指定的值优先级最高
        - 无用户指定时使用智能推荐
        - 开篇至少达到2-3万字（满足番茄签约门槛）
        - 每章约2200字（符合番茄规范）

        Args:
            target_words: 全书目标字数
            genre: 小说类型（用于未来扩展）

        Returns:
            {
                "outline_count": 20,
                "chapters_per_outline": 1,
                "mode": "one-to-one",
                "reasoning": "中篇小说推荐20-30章开局，达到签约门槛",
                "estimated_total_chapters": 20,
                "estimated_opening_words": 44000,
                "novel_type": "medium"
            }
        """
        novel_type = self.infer_novel_type(target_words)

        # 基于番茄规范：签约门槛2万字，每章2200字
        # 至少需要约10章达到签约门槛

        if novel_type == NovelLengthType.SHORT:
            # 短篇 (3-10万字)
            outline_count = max(15, min(20, target_words // 5000))
            chapters_per_outline = 1  # 不展开，1:1模式
            mode = "one-to-one"
            reasoning = "短篇小说推荐15-20章开局，约3-4万字开篇，满足番茄签约门槛（2万字）"

        elif novel_type == NovelLengthType.MEDIUM:
            # 中篇 (10-30万字)
            outline_count = max(20, min(30, target_words // 10000))
            chapters_per_outline = 1  # 主要1:1，少量展开
            mode = "one-to-one"
            reasoning = "中篇小说推荐20-30章开局，约4-7万字开篇，充分铺垫开局"

        elif novel_type == NovelLengthType.LONG:
            # 长篇 (30-100万字)
            outline_count = max(30, min(50, target_words // 20000))
            chapters_per_outline = 1  # 长篇也建议1:1，方便后续展开
            mode = "one-to-one"
            reasoning = "长篇小说推荐30-50章开局，约7-11万字开篇，建立完整故事框架"

        else:  # NovelLengthType.EPIC
            # 超长篇 (100万字以上)
            outline_count = max(50, min(80, target_words // 15000))
            chapters_per_outline = 1
            mode = "one-to-one"
            reasoning = "超长篇小说推荐50-80章开局，约11-18万字开篇，为长篇铺垫坚实基础"

        # 计算预估总章节数和开篇字数
        estimated_total_chapters = outline_count * chapters_per_outline
        estimated_opening_words = estimated_total_chapters * self.FANQIE_WORDS_PER_CHAPTER

        self.logger.info(
            f"大纲推荐: 目标={target_words}字, 类型={novel_type.value}, "
            f"推荐={outline_count}章, 开篇预估={estimated_opening_words}字"
        )

        return {
            "outline_count": outline_count,
            "chapters_per_outline": chapters_per_outline,
            "mode": mode,
            "reasoning": reasoning,
            "estimated_total_chapters": estimated_total_chapters,
            "estimated_opening_words": estimated_opening_words,
            "novel_type": novel_type.value,
            "fanqie_compliant": estimated_opening_words >= self.FANQIE_SIGNUP_THRESHOLD
        }

    def get_optimal_words_per_chapter(
        self,
        novel_type: Optional[NovelLengthType] = None,
        target_words: Optional[int] = None
    ) -> int:
        """获取符合番茄规范的最佳章节字数

        Args:
            novel_type: 小说类型（可选）
            target_words: 目标字数（可选，用于推断类型）

        Returns:
            每章推荐字数（默认2200字）
        """
        # 番茄小说标准章节字数：2050-2300字
        # 统一使用2200字作为标准
        return self.FANQIE_WORDS_PER_CHAPTER

    def calculate_chapters_for_signup(
        self,
        target_signup_words: Optional[int] = None
    ) -> Dict[str, Any]:
        """计算达到签约门槛需要的章节数

        Args:
            target_signup_words: 目标签约字数（默认使用番茄建议3万字）

        Returns:
            {
                "signup_threshold": 20000,
                "recommended_signup_words": 30000,
                "chapters_for_threshold": 10,
                "chapters_for_recommended": 14
            }
        """
        if target_signup_words is None:
            target_signup_words = self.FANQIE_RECOMMENDED_SIGNUP_WORDS

        return {
            "signup_threshold": self.FANQIE_SIGNUP_THRESHOLD,
            "recommended_signup_words": target_signup_words,
            "words_per_chapter": self.FANQIE_WORDS_PER_CHAPTER,
            "chapters_for_threshold": max(1, self.FANQIE_SIGNUP_THRESHOLD // self.FANQIE_WORDS_PER_CHAPTER),
            "chapters_for_recommended": max(1, target_signup_words // self.FANQIE_WORDS_PER_CHAPTER)
        }

    def get_recommendation_summary(self, target_words: int) -> str:
        """获取推荐说明文本（用于向导展示）

        Args:
            target_words: 全书目标字数

        Returns:
            推荐说明文本
        """
        recommendation = self.recommend_initial_outline_count(target_words)
        signup_info = self.calculate_chapters_for_signup()

        return f"""基于番茄小说规范的智能推荐：

📖 小说类型：{recommendation['novel_type']}
📝 推荐开局：{recommendation['outline_count']}章
📊 预估开篇字数：约{recommendation['estimated_opening_words']:,}字
✅ 签约门槛：{signup_info['signup_threshold']:,}字（需{signup_info['chapters_for_threshold']}章）
💡 建议签约字数：{signup_info['recommended_signup_words']:,}字（需{signup_info['chapters_for_recommended']}章）

{recommendation['reasoning']}

每章字数：约{self.FANQIE_WORDS_PER_CHAPTER}字（符合番茄2050-2300字规范）"""


# 全局实例
outline_recommendation_service = OutlineRecommendationService()
