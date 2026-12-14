from utils.config_handler import prompts_conf
from utils.path_tool import get_abs_path
from utils.logger_handler import logger
from memory.answer_policy import MEMORY_ANSWER_POLICY


def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompts_conf["main_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e

    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]解析系统提示词出错，{str(e)}")
        raise e


def load_report_prompts():
    try:
        report_prompt_path = get_abs_path(prompts_conf["report_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e

    try:
        return open(report_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_report_prompts]解析报告生成提示词出错，{str(e)}")
        raise e


def compose_agent_prompt(base_prompt=None, *, report=False):
    """初始化和每轮动态提示共用：选择普通/报告/显式自定义提示，再附加记忆使用规则。

    base_prompt来自服务端构造参数，不读取用户消息；加载错误继续向上传播。
    避免动态提示替换初始化提示时，把已有记忆约束或测试注入的自定义提示丢掉。
    """
    if report:
        base = load_report_prompts()
    else:
        base = load_system_prompts() if base_prompt is None else base_prompt
    return base + "\n" + MEMORY_ANSWER_POLICY


if __name__ == '__main__':
    print(load_report_prompts())

