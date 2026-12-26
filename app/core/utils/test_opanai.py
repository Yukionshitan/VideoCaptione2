from app.core.utils import openai_compat as openai

from app.core.subtitle_processor.rate_limit import normalize_llm_credentials


def test_openai(base_url, api_key, model):
    """
    这是一个测试OpenAI API的函数。
    它使用指定的API设置与OpenAI的GPT模型进行对话。

    参数:
    user_message (str): 用户输入的消息

    返回:
    bool: 是否成功
    str: 错误信息或者AI助手的回复
    """
    try:
        base_url, api_key = normalize_llm_credentials(base_url, api_key)
        with openai.OpenAI(base_url=base_url, api_key=api_key, timeout=10, max_retries=0) as client:
            response = client.chat.completions.create(
                model=(model or "").strip(),
                messages=[{"role": "user", "content": "Reply with OK."}],
            )
            return True, str(response.choices[0].message.content)
    except Exception as e:
        return False, str(e)


def get_openai_models(base_url, api_key):
    try:
        base_url, api_key = normalize_llm_credentials(base_url, api_key)
        with openai.OpenAI(base_url=base_url, api_key=api_key, timeout=5, max_retries=0) as client:
            model_ids = [model.id for model in client.models.list()]

        # 根据不同模型设置权重进行排序
        def get_model_weight(model_name):
            model_name = model_name.lower()
            if model_name.startswith(("gpt-4o", "claude-3-5")):
                return 10
            elif model_name.startswith("gpt-4"):
                return 5
            elif model_name.startswith("claude-3"):
                return 6
            elif model_name.startswith(("deepseek", "glm")):
                return 3
            return 0

        return sorted(model_ids, key=lambda model_id: (-get_model_weight(model_id), model_id))
    except Exception:
        return []
