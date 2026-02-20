"""Skills management page — view, manage, and understand learned skills."""
from __future__ import annotations

import streamlit as st

from app.core.skills import delete_all_skills, delete_skill, get_all_skills, skill_count


def main() -> None:
    st.title("🎯 学习技能管理")

    st.markdown(
        "系统从每次问答中自动学习可复用的回答模式。"
        "随着同类问题被反复提问，技能的置信度会逐步提升，回答质量也会随之提高。"
    )

    count = skill_count()
    st.metric("已学习技能数", count)

    if count == 0:
        st.info("暂无已学习的技能。开始对话后系统会自动从问答中提取技能。")
        return

    st.divider()

    skills = get_all_skills()
    for skill in skills:
        sid = skill.get("_id", "")
        conf = skill.get("_confidence", 0)
        use_count = skill.get("_use_count", 0)
        category = skill.get("category", "通用")
        trigger = skill.get("trigger", "未知触发条件")

        # Color confidence bar
        if conf >= 0.8:
            bar_color = "🟢"
        elif conf >= 0.5:
            bar_color = "🟡"
        else:
            bar_color = "🔴"

        with st.expander(f"{bar_color} **[{category}]** {trigger} — 置信度 {conf:.0%} | 使用 {use_count} 次"):
            col1, col2 = st.columns([4, 1])

            with col1:
                if skill.get("strategy"):
                    st.markdown(f"**检索策略:** {skill['strategy']}")
                if skill.get("template"):
                    st.markdown(f"**回答模板:** {skill['template']}")
                if skill.get("key_points"):
                    st.markdown("**关键要素:**")
                    for kp in skill["key_points"]:
                        st.markdown(f"  - {kp}")
                if skill.get("_created_at"):
                    st.caption(f"创建于: {skill['_created_at'][:19]}")

            with col2:
                if st.button("🗑️ 删除", key=f"del_skill_{sid}"):
                    delete_skill(sid)
                    st.rerun()

    st.divider()
    if st.button("🗑️ 清空所有技能", type="secondary"):
        delete_all_skills()
        st.success("已清空全部学习技能。")
        st.rerun()


main()
