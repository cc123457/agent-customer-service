"""独立构造20条合成边界题；不复用旧40题的用户、问句或事实，参考答案不进入模型输入。"""
import json
from pathlib import Path


def build():
    """五类各四题：中部、末尾、同义定位、无答案、近期200轮之外；属于内部定向验收。"""
    cases = []
    themes = ("温控探头", "供水阀门", "驱动轴承", "除尘滤网")
    for category in ("middle", "tail", "semantic", "unanswerable", "old_window"):
        for index, theme in enumerate(themes):
            identity = f"hardening-v1-{category}-{index + 1}"
            code = f"HX-{7140 + index * 13 + len(cases)}"
            background = "本次例行观察设备运行稳定，记录状态以便后续核对。" * 45
            conclusion = f"{theme}检修结论：已更换对应模块，本次维修授权码为{code}。"
            if category == "middle":
                answer = background + conclusion + background
            elif category == "tail":
                answer = background * 2 + conclusion
            elif category == "semantic":
                code = f"2027-03-{11 + index:02d} 09:30"
                conclusion = f"工程师到访日期已经确定为{code}，请提前留人在家。"
                answer = background + conclusion + background
            elif category == "unanswerable":
                code = ""
                answer = "本次检查设备运行正常，没有记录出厂序列号。"
            else:
                answer = conclusion
            question = ("那次师傅登门定在几月几日几点？" if category == "semantic" else
                        f"{theme}的出厂序列号是什么？" if category == "unanswerable" else
                        f"{theme}那次维修的授权码是什么？")
            cases.append(dict(id=identity, user_id="eval_" + identity, session_id="evaluation_new",
                              category=category, history_question=f"请记录本次{theme}检查过程。",
                              history_answer=answer, question=question, expected=code,
                              should_abstain=category == "unanswerable",
                              distractor_turns=205 if category == "old_window" else 0))
    return dict(version="hardening-v1", scope="内部合成边界验收，非外部盲测/线上准确率", cases=cases)


if __name__ == "__main__":
    Path(__file__).with_name("hardening_cases.json").write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
