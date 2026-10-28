import json
import re
import os
import gym
import csv
from openai import OpenAI
from pathlib import Path
from utils.env_text import get_text
from evogym import sample_robot
import mto_env.register
import evogym.envs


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





def parse_json_string(raw_str: str):
    if not isinstance(raw_str, str):
        raise TypeError("输入必须是字符串类型")

    # 1️⃣ 基础清洗
    clean_str = raw_str.strip()

    # 2️⃣ 专项剥离 Markdown 代码块标记（防止反引号干扰正则）
    if clean_str.startswith("```"):
        # 移除开头的 ```json 或 ```
        if clean_str.startswith("```json"):
            clean_str = clean_str[7:]
        else:
            clean_str = clean_str[3:]
        # 移除结尾的 ```
        if clean_str.endswith("```"):
            clean_str = clean_str[:-3]
        clean_str = clean_str.strip()

    # 3️⃣ 精准提取最外层的 JSON 结构
    # 使用 [^{\[]* 确保从第一个真正的 { 或 [ 开始匹配
    # 使用 .*? 和最后的 [^}\]]* 配合，精准锁定最外层闭合
    match = re.search(r'([{\[].*[}\]])', clean_str, re.DOTALL)
    if match:
        clean_str = match.group(1)
    else:
        # 兜底：处理被单双引号整体包裹的字符串
        if (clean_str.startswith('"') and clean_str.endswith('"')) or \
                (clean_str.startswith("'") and clean_str.endswith("'")):
            clean_str = clean_str[1:-1].strip()

    # 4️⃣ 安全处理转义字符
    if '\\' in clean_str:
        try:
            # 替换字面量的 \\ 和 \"
            decoded_str = clean_str.replace('\\\\', '\\').replace('\\"', '"')
        except Exception:
            decoded_str = clean_str
    else:
        decoded_str = clean_str

    # 5️⃣ 解析并返回 Python 对象
    try:
        return json.loads(decoded_str)
    except json.JSONDecodeError as e:
        # 终极兜底：尝试 unicode_escape 解码后再次提取
        try:
            backup_str = bytes(decoded_str, "utf-8").decode("unicode_escape")
            match_backup = re.search(r'([{\[].*[}\]])', backup_str, re.DOTALL)
            if match_backup:
                return json.loads(match_backup.group(1))
        except Exception:
            pass
        raise e



def build_env_prompt(env_name):
    ## 1. 获取对该环境的文字描述
    env_text = get_text(env_name)
    rules = get_rules(env_name)

    ## 2. 读取JSON 文件
    json_file_path = "/root/autodl-tmp/SL/evogym1.0-MTO/evogym/envs/sim_files/" + env_name + ".json"
    with open(json_file_path, "r") as f:
        json_data = json.load(f)

    ## 3. 拼凑提示词
    input_message = [
        {
            "role": "system",
            "content": (
                "You are an EvoGym environment JSON generator. "
                "Return ONLY a valid JSON object that follows the schema the user specifies."
            )
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        env_name + " is a hard task in the EvoGym platform. " + env_text + "\n"
                        "This JSON file defines the " + env_name + " environment on a voxel grid.\n"
                        f"{json.dumps(json_data, indent=2)}\n\n"
                        "SCHEMA:\n"
                        "- Top-level keys: exactly `grid_width`, `grid_height`, `objects`.\n"
                        "- `grid_width`, `grid_height`: grid size.\n"
                        "- `objects`: dictionary of named objects; each object has:\n"
                        "  1) `indices` — list of voxel IDs (integers). Indexing rule: there are `grid_width * grid_height` voxels total. "
                        "The bottom-left voxel is index 0. Indices increase left-to-right within a row; the next row begins directly above.\n"
                        "  2) `types` — one-to-one with `indices`. Materials: 5 or 1 = rigid voxel (platform/ground/box/beam/peg), 2 = soft voxel.\n"
                        "The length of `types` must match the length of `indices`.\n"
                        "  3) `neighbors` — dictionary mapping stringified voxel_id -> list of directly 4-connected voxel IDs (Up/Down/Left/Right) in the SAME object.\n"
                        "  4) Connectivity rule: All voxels within the same object must form one single connected component under 4-neighborhood adjacency. Corner-touching does NOT count as connected. Different objects do NOT need to be connected.\n"
                    )
                },
                {
                    "type": "text",
                    "text":
                        "Environment image generated from JSON data is:\n"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "**********"
                    }
                },
                {
                    "type": "text",
                    "text": "In this image, Black represents rigid voxels and Gray represents soft voxels.\n"
                    "The JSON and the environment image together define the true spatial geometry of the task. "
                    "Natural-language descriptions do NOT override the geometry."
                },
            ]
        },
        {
            "role": "user",
            "content": (
                "Create a new environment that is similar to " + env_name + " but easier. "
                "The purpose of generating this simplified environment is to use it as an auxiliary task for a curriculum learning.\n"
                "You may simplify the environment using general strategies, where appropriate, while preserving the core challenge of the original task. "
                "These simplifications must not change the fundamental goal, spatial ordering, or behavioral structure of the task.\n"
                "When generating a simplified environment, you MUST:\n"
                "1. The grid size (`grid_width` and `grid_height`) remain the same as in the given JSON data.\n"
                "2. If the `objects` dictionary contains a `beam` object and/or a `package` object, their initial positions (all voxel indices belonging to these objects) must remain unchanged compared to the given JSON.\n"
                "3. Output ONLY a valid JSON object with top-level keys `grid_width`, `grid_height`, and `objects`.\n"
            )
        }
    ]

    return input_message



def do_backup(orgnial_path, backup_path, easy_env, ite):
    # 转换为 Path 对象
    sim_dir = Path(orgnial_path)
    backup_dir = Path(backup_path)
    target_file = sim_dir / (easy_env + ".json")

    # 1. 判断 sim_path 下的 easy_env.json 是否存在
    if target_file.exists() and target_file.is_file():

        # 确保备份目录存在，如果不存在则自动创建
        backup_dir.mkdir(parents=True, exist_ok=True)

        # 2. 寻找可用的备份文件名
        while True:
            dest_file = backup_dir / (easy_env + "_" + str(ite) + ".json")

            # 如果这个名字的文件不存在，说明找到了可用的序号
            if not dest_file.exists():
                break
            ite += 1

        # 3. 移动并重命名文件
        target_file.rename(dest_file)
        print(f"成功将文件备份并重命名为: {dest_file}")
    else:
        print("文件不存在，无需操作。")


def check_env_loading(env_name):
    env = None
    try:
        body, connections = sample_robot((5, 5))
        env = gym.make(env_name, body=body)
        env.reset()

        for i in range(10):

            action = env.action_space.sample()
            ob, reward, done, info = env.step(action)
            if done:
                env.reset()
        print("EvoGym物理引擎成功加载并重置!")
        return True
    except Exception as e:
        print(f"物理引擎加载失败，报错信息: {e}")
        return False
    finally:
        # 无论成功还是失败，只要环境被创建了，就把它关闭释放内存
        if env is not None:
            try:
                env.close()
            except:
                pass



def get_llm_response(hard_env, home_path):

    # 拼接送入大模型的提示词
    input_message = build_env_prompt(hard_env)

    client = OpenAI(
        api_key="********",
        base_url="***********"
    )

    response = client.chat.completions.create(
        model="gpt-5",
        messages=input_message
    )


    text_data = response.choices[0].message.content
    write_token_num(home_path, response)

    json_data = parse_json_string(text_data)

    return json_data




def gener_env(hard_env, ite, home_path):

    cp = os.getcwd()
    sim_path = cp + '/mto_env/sim_files/'
    backup_path = cp + '/mto_env/backup/'
    easy_env = hard_env + '-E'

    for i in range(5):
        ## 拼接送入大模型的提示词
        json_data = get_llm_response(hard_env, home_path)
        # ## 备份之前生成的仿真文件
        do_backup(sim_path, backup_path, easy_env, ite)
        # ## 保存新的仿真文件
        with open(sim_path + easy_env + ".json", "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=4)

        ## 下一步需要判断环境是否可用
        is_via = check_env_loading('e'+hard_env)

        ## 如果生成的仿真文件有错误，则删除后重新生成
        if is_via == False:
            his_path = cp + '/mto_env/failed_files/'
            do_backup(sim_path, his_path, easy_env, ite)
        else:
            break

    if Path(sim_path + easy_env + ".json").exists():
        return True
    else:
        return False


