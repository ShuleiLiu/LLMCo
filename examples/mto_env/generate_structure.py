import json
import re
import os
import csv
from openai import OpenAI
from utils.env_text import get_text

def write_token_num(home_path, response):
    file_path = home_path + "/token_usage.csv"
    file_exists = os.path.exists(file_path)

    # 打开文件（追加模式）
    with open(file_path, mode="a", newline="", encoding="utf-8-sig") as f:  # utf-8-sig 防止Excel打开中文乱码
        writer = csv.writer(f)

        # 如果文件是新建的，先写表头
        if not file_exists:
            writer.writerow(["输入Token", "输出Token", "总Token"])

        # 写入单次消耗数据
        writer.writerow([
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.total_tokens
        ])



def build_prompt(env_name, env_traj, shape = "5x5"):
    ## 1. 获取对该环境的文字描述
    env_text = get_text(env_name)

    ## 2. 拼凑提示词
    input_message = [
        {
            "role": "system",
            "content": (
                "You are an expert in evolutionary design for EvoGym soft robots. "
                "Generate NEW "+shape+" robot morphologies that are likely to outperform the current best ones, "
                "using the task environment description and the evolutionary trajectory."
            )
        },
        {
            "role": "user",
            "content": (
                "Context:\n"
                "- Morphology is a "+shape+" grid of integers in {0,1,2,3,4}: 0 empty, 1 rigid, 2 soft, 3 horizontal actuator, 4 vertical actuator.\n"
                "- Valid robot: 4-neighbor connected (all non-zero voxels in one component) AND contains at least one actuator (3 or 4).\n"
                "- Do NOT use any mirroring or left-right flips. The task is sensitive to reflection.\n"
                "- Keep the morphology size exactly "+shape+".\n\n"
                "Task Environment Brief:\n"
                f"- Environment name: {env_name}\n"
                f"- Description: {env_text}\n\n"
                "Evolutionary trajectory (JSON):\n"
                "- The trajectory is a JSON array.\n"
                "- Each item has ONLY two keys: \"fitness\" (higher is better) and \"grid\" ("+shape+" matrix values in {0,1,2,3,4}).\n"
                "- The trajectory contains a step-by-step mutation path from an initial grid to the best grid.\n"
                "- You MUST infer the typical edits from these steps (e.g., which cells tend to turn into 0, where actuators are added/removed, which material swaps improve fitness).\n"
                "Here is the trajectory JSON:\n"
                f"{json.dumps(env_traj, indent=2)}\n\n"
                "Output Format (STRICT):\n"
                "- Return ONLY a JSON object and nothing else.\n"
                "- The JSON object MUST have exactly one key: \"grids\".\n"
                "- \"grids\" MUST be an array of EXACTLY 5 items.\n"
                "- Each item in \"grids\" MUST be a "+shape+" integer matrix.\n"
                "- Values MUST be in {0,1,2,3,4}.\n"
                "- Each grid MUST be valid: 4-neighbor connected AND contains at least one actuator (3 or 4).\n"
                "- The 5 grids must be pairwise different (no duplicates).\n"
                "- Do NOT invent a completely new dense grid.\n"
                "- Do NOT output any other keys, metadata, explanations, or text.\n"
            )
        },
    ]

    return input_message


def gener_stru(env_name, env_traj, home_path, shape = "5x5"):

    client = OpenAI(
        api_key="***************",
        base_url="************"
    )

    ## 拼接送入大模型的提示词
    input_message = build_prompt(env_name, env_traj, shape=shape)


    response = client.chat.completions.create(
        model="gpt-5",
        messages=input_message
    )
    text_data = response.choices[0].message.content
    write_token_num(home_path, response)


    return text_data




