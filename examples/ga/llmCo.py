import os
import copy
import numpy as np
import csv
import torch
import json
import pandas as pd
from ppo.run import run_ppo
from ppo.envs import make_vec_envs
from ppo.utils import get_vec_normalize
import utils.mp_group as mp
from utils.algo_utils import get_percent_survival_evals, mutate, TerminationCondition, Structure
from evogym import hashable, get_full_connectivity, has_actuator, is_connected, sample_robot
from mto_env.generate_structure import gener_stru
from mto_env.generate_env import gener_env
from ga.sga import run_sga

## par, par_fit: 父代个体及其适应度值；record: 生成个体记录；cur_id: 当前种群个体的id; par_id_rec, 记录新生成个体的父代id
def variation(par, par_fit, record, cur_id, par_id_rec, size):
    off_stru = []
    par_size = len(par_fit)
    ## 获得当前评估次数
    cur_eva = len(np.where(par_id_rec>=-1)[0])
    i = 0
    while len(off_stru) < size:
        indx = np.random.randint(0, par_size, 2)
        if par_fit[indx[0]] > par_fit[indx[1]]:
            tmp_p = copy.deepcopy(par[indx[0]])
            sel_id = indx[0]
        else:
            tmp_p = copy.deepcopy(par[indx[1]])
            sel_id = indx[1]
        # sel_id = np.random.randint(0, par_size)
        # tmp_p = copy.deepcopy(par[sel_id])
        tmp_child = mutate(tmp_p, mutation_rate=0.1, num_attempts=20)
        if tmp_child is not None and (hashable(tmp_child) not in record):
            off_stru.append(tmp_child)
            par_id_rec[cur_eva+i] = cur_id[sel_id]
            record[hashable(tmp_child)] = 0
            i = i + 1
    return off_stru


## 获得模型的输出，训练模型用
## reward的类型是字典，把它转换成数组
########
def get_output(reward):
    output = np.zeros(len(reward))
    for i in reward.keys():
        output[int(i)] = reward[i]
    return output


# ## 根据real_fits从大到小，只拿出前pop_size个个体
# def maintain_pop(pop_genome, real_fits, ids, pop_size):
#     # 1. 拿到降序排列的索引
#     sorted_id = np.argsort(-np.array(real_fits))
#     # 2. 直接切片取出前 pop_size 个索引
#     selected_ids = sorted_id[:pop_size]
#     # 3. 提取对应的个体和适应度
#     # 注意：如果 pop_genome 是 Python 列表，需要用列表推导式；如果是 NumPy 数组，可以直接 pop_genome[selected_ids]
#     parent = [pop_genome[i] for i in selected_ids]
#     parent_fits = [real_fits[i] for i in selected_ids]
#     parent_ids = [ids[i] for i in selected_ids]
#     return parent, parent_fits, parent_ids

def maintain_pop(pop_genome, real_fits, ids, pop_size, min_difference=2):
    """
    根据适应度降序选择个体，同时保证新加入的个体与已选中个体的汉明距离（位置不同的数量）大于 min_difference
    """
    # 1. 拿到降序排列的索引
    sorted_id = np.argsort(-np.array(real_fits))

    parent = []
    parent_fits = []
    parent_ids = []

    # 将输入的列表元素转换为 numpy 数组，方便后续矩阵对比
    pop_genome_np = [np.array(g) for g in pop_genome]

    # 2. 贪心筛选：按适应度从高到低遍历
    for idx in sorted_id:
        # 如果已经集齐了足够的个体，直接结束
        if len(parent) == np.minimum(pop_size, len(sorted_id)):
            break

        current_genome = pop_genome_np[idx]

        # 如果是第一个个体（适应度最高的那个），直接放入
        if len(parent) == 0:
            parent.append(pop_genome[idx])
            parent_fits.append(real_fits[idx])
            parent_ids.append(ids[idx])
        else:
            # 计算当前矩阵与【所有已选中矩阵】的差异
            # np.sum(current_genome != np.array(p)) 可以直接计算出两个矩阵有多少个位置的值是不一样的
            differences = [np.sum(current_genome != np.array(p)) for p in parent]

            # 只有当它与目前所有已选个体的差异都严格大于阈值（如 > 2）时，才接纳它
            if min(differences) > min_difference:
                parent.append(pop_genome[idx])
                parent_fits.append(real_fits[idx])
                parent_ids.append(ids[idx])

    # 3. 兜底策略
    # 如果筛选太严格导致最终人数不够 pop_size，从未入选的个体中按适应度从高到低补齐
    if len(parent) < pop_size:
        for idx in sorted_id:
            if len(parent) >= pop_size:
                break
            if ids[idx] not in parent_ids:  # 避免重复添加
                parent.append(pop_genome[idx])
                parent_fits.append(real_fits[idx])
                parent_ids.append(ids[idx])

    return parent, parent_fits, parent_ids


def read_stru_from_npz(path, nos):
    sts = []
    for no in nos:
        file = np.load(path + str(no) + '.npz', allow_pickle=True)
        robot_data = file.f
        structure = robot_data.arr_0
        sts.append(structure)
    return np.array(sts)


def select_with_diversity_guaranteed(pop, pop_fits, select_num, w_fit=0.5, w_diff=0.5):
    ## 先根据适应度优先筛选出前50%的个体
    # num = len(pop_fits)
    # pop_fits = np.array(pop_fits)
    # sorted_ids = np.argsort(-pop_fits)
    # # 先保留前 50% 的优质个体
    # top_k = max(1, num // 2)
    # top_ids = sorted_ids[:top_k]
    #
    # # 1. 数据转换
    # pop_array = np.array([pop[i] for i in top_ids])
    # fits_array = pop_fits[top_ids]


    pop_array = np.array(pop)
    fits_array = np.array(pop_fits)

    # 2. 找到适应度最好的个体（参考标准）
    best_idx = np.argmax(fits_array)
    best_structure = pop_array[best_idx]

    # 3. 计算结构差异 (Hamming Distance)
    diff_scores = np.sum(pop_array != best_structure, axis=(1, 2))

    # 4. 归一化 (Min-Max Normalization)
    fit_min, fit_max = fits_array.min(), fits_array.max()
    norm_fits = np.zeros_like(fits_array)
    if fit_max > fit_min:
        norm_fits = (fits_array - fit_min) / (fit_max - fit_min)

    diff_min, diff_max = diff_scores.min(), diff_scores.max()
    norm_diffs = np.zeros_like(diff_scores)
    if diff_max > diff_min:
        norm_diffs = (diff_scores - diff_min) / (diff_max - diff_min)

    # 5. 计算综合得分
    final_scores = (w_fit * norm_fits) + (w_diff * norm_diffs)

    # 6. 初步排序并选择 Top K
    sorted_indices = np.argsort(final_scores)[::-1]  # 从大到小排序
    selected_indices = list(sorted_indices[:select_num])  # 转为list方便增删

    # =======================================================
    # 新增逻辑：强制保留最优个体 (Elitism Guarantee)
    # =======================================================
    if best_idx not in selected_indices:
        # 1. 找到入选名单中，综合得分最低的那个索引
        # 因为 selected_indices 已经是按分数降序排列的，所以最后一个就是分最低的
        removed_idx = selected_indices.pop()

        # 2. 将最优个体插入到列表最前面 (或者最后面都可以，这里插到前面表示尊贵)
        selected_indices.insert(0, best_idx)

    # 7. 根据最终索引提取结构
    selected_pop = [pop[i] for i in selected_indices]

    return selected_pop, selected_indices





def get_trans_data(easy_home_path, size):
    data_path = easy_home_path+'/generations.csv'
    data_file = pd.read_csv(data_path, sep=',', header=None)
    data = data_file.values
    pop_fits = data[:, 1]
    max_eva = len(pop_fits)
    st_path = easy_home_path+'/structures/'
    pop = read_stru_from_npz(st_path, np.arange(0, max_eva))
    sel_pop, sel_indx = select_with_diversity_guaranteed(pop, pop_fits, size)
    print(sel_indx)
    return sel_pop


def build_trajectory_json(pop, fits):
    traj = []
    for i, (g, fit) in enumerate(zip(pop, fits)):
        arr = np.asarray(g)

        traj.append(
            {
                "fitness": float(fit),
                "grid": arr.astype(int).tolist(),
            }
        )
    return json.dumps(traj)


# def build_trajectory_json(pop, fits):
#     traj = []
#
#     for i, (g, fit) in enumerate(zip(pop, fits)):
#         arr = np.asarray(g).astype(int)
#
#         item = {
#             "step": int(i),
#             "fitness": float(fit),
#             "grid": arr.tolist(),
#         }
#
#         if i == 0:
#             item["fitness_delta"] = None
#             item["changed_voxels"] = []
#         else:
#             parent = np.asarray(pop[i - 1]).astype(int)
#
#             item["fitness_delta"] = float(fit - fits[i - 1])
#             item["changed_voxels"] = get_changed_voxels(parent, arr)
#
#         traj.append(item)
#
#     return json.dumps(traj, ensure_ascii=False, indent=2)


def get_changed_voxels(parent, child):
    parent = np.asarray(parent).astype(int)
    child = np.asarray(child).astype(int)

    changed = []
    for r, c in np.argwhere(parent != child):
        changed.append(
            {
                "pos": [int(r), int(c)],
                "from": int(parent[r, c]),
                "to": int(child[r, c]),
            }
        )

    return changed




def get_env_traj_pre(easy_home_path):
    ## 读取所有个体的适应度值
    data_path = easy_home_path+'/generations.csv'
    data_file = pd.read_csv(data_path, sep=',', header=None)
    data = data_file.values
    pop_fits = data[0:100, 1]
    ## 找到最优个体的编号
    max_id = np.argmax(pop_fits)
    ## 读取记录的父代个体编号
    par_id_path = easy_home_path+'/par_id.csv'
    par_data_file = pd.read_csv(par_id_path, sep=',', header=None)
    par_ids = par_data_file.values[0]
    ## 记录轨迹中每个个体的id,以及它们的适应度值
    env_traj = []
    env_traj_fits = []
    ## 先把最优个体加入集合中
    env_traj.append(max_id)
    env_traj_fits.append(pop_fits[max_id])
    ## 得到最优个体的父代，
    p_id = int(par_ids[max_id])
    while p_id > 0:
        env_traj.append(p_id)
        env_traj_fits.append(pop_fits[p_id])
        p_id = int(par_ids[p_id])
    ## 把进化轨迹转置一下
    reversed_traj = env_traj[::-1]
    reversed_fits = env_traj_fits[::-1]
    st_path = easy_home_path+'/structures/'
    pop = read_stru_from_npz(st_path, reversed_traj)
    env_traj_json = build_trajectory_json(pop, reversed_fits)
    return env_traj_json

def get_env_traj_cur(stru_path, fits_rec, par_id_rec, pop_size=20):
    ## 找到最优个体的编号
    max_id = np.argmax(fits_rec)
    ## 如果最优个体在初代种群，则挑选其他优个体
    if max_id < pop_size:
        i = 1
        sorted_ids = np.argsort(100-fits_rec)
        max_id = sorted_ids[i]
        while max_id < pop_size:
            i = i + 1
            max_id = sorted_ids[i]
    ## 记录轨迹中每个个体的id,以及它们的适应度值
    env_traj = []
    env_traj_fits = []
    ## 先把最优个体加入集合中
    env_traj.append(max_id)
    env_traj_fits.append(fits_rec[max_id])
    ## 得到最优个体的父代，
    p_id = int(par_id_rec[max_id])
    while p_id > 0:
        env_traj.append(p_id)
        env_traj_fits.append(fits_rec[p_id])
        p_id = int(par_id_rec[p_id])
    pop = read_stru_from_npz(stru_path+'/', env_traj)
    env_traj_json = build_trajectory_json(pop, env_traj_fits)
    return env_traj_json


def grids_str_to_tuple_set(text_data, recd):
    try:
        # ---- 1. 清洗前后空格和换行 ----
        if not text_data or not isinstance(text_data, str):
            return []
        text_data = text_data.strip()

        # ---- 2. 彻底剥离大模型爱加的 ```json 和 ``` 标记 ----
        if text_data.startswith("```"):
            # 找到第一个换行符，切掉 ```json 或 ``` 这一行
            first_newline = text_data.find('\n')
            if first_newline != -1:
                text_data = text_data[first_newline:].strip()
            else:
                text_data = text_data.replace("```json", "").replace("```", "").strip()

        if text_data.endswith("```"):
            text_data = text_data[:-3].strip()

        # ---- 3. 执行核心解析 ----
        obj = json.loads(text_data)
        out = []
        for g in obj["grids"]:
            t = tuple(tuple(int(x) for x in row) for row in g)
            out.append(np.array(t))

        new_stru = []
        for s in out:
            if has_actuator(s) and is_connected(s) and (hashable(s) not in recd):
                new_stru.append(s)
                recd[hashable(s)] = 0
                print(s)

        return new_stru

    except Exception as e:
        # 如果依然报错，打印出到底清洗成了什么样子，方便排查
        print(f"[LLM Parser Error] 解析失败: {e}")
        print(f"[LLM Parser Error] 清洗后的文本片段为: {repr(text_data[:100])}")
        return []




## 根据简单任务上出现的高频子结构去变异
def run_llmCo(env_name, train_iters, ind_run, max_evaluations, num_cores):
    ## 定义一些基本参数
    shape = (5, 5)
    ## 定义种群大小
    pop_size = 20
    ## 任务的仿真步长
    tc = TerminationCondition(train_iters)
    ## 迭代次数、当前评估次数
    gen = 0
    num_evaluations = 0
    need_llm = False
    ## 优化过程中需要保存的数据
    ## 1. 记录优化过程中所有生成的个体，避免重复个体
    population_hashes = {}
    ## 2. 记录所有个体的适应度值，用于构建进化轨迹，初始值为-10
    fits_rec = np.zeros(max_evaluations) - 10
    ## 3. 记录所有个体的父代个体，用于构建进化轨迹，初始值为-10
    par_id_rec = np.zeros(max_evaluations) - 10
    ## 4. 记录当前种群个体的id，用于构建进化轨迹
    cur_pop_id = []

    ## 设置优化辅助任务的一些基本参数
    ## 简单任务的名字
    easy_env_name = 'e' + env_name
    cp = os.getcwd()
    ga_path = cp + '/saved_data_ga/GA_' + easy_env_name + '_' + str(ind_run)
    llmco_path = cp + '/saved_data_llmco/LLMCo_' + env_name + '_' + str(ind_run)

    print(ga_path)

    try:
        os.makedirs(ga_path)
        os.makedirs(llmco_path)
    except:
        pass
    ## 生成辅助任务
    is_success = gener_env(env_name, ind_run, llmco_path)
    if is_success:
        run_sga(
            home_path=ga_path,
            shape=(5, 5),
            max_evaluations=100,
            train_iters=int(0.8 * train_iters),
            num_cores=20,
            env_name=easy_env_name
        )

    # 创建文件夹
    controler_path = os.path.join(llmco_path, 'controllers')
    structure_path = os.path.join(llmco_path, 'structures')
    try:
        os.makedirs(controler_path)
        os.makedirs(structure_path)
    except:
        pass


    ## 从简单任务中迁移一半
    translated_pop = get_trans_data(ga_path, size = int(pop_size/4))
    parent = translated_pop

    for pi in parent:
        population_hashes[hashable(pi)] = 0

    ## 大语言模型生成5个候选结构
    ## 1. 先从简单任务中获得进化轨迹
    traj = get_env_traj_pre(ga_path)
    # print(traj)
    ## 2. 使用LLM生成候选结构
    llm_stru_str = gener_stru(env_name, traj, llmco_path, shape = "5x5")
    ## 3. 数据处理
    llm_stru = grids_str_to_tuple_set(llm_stru_str, population_hashes)
    ## 4. 将生成的结构添加到当前种群中
    parent = parent + llm_stru
    ## 随机生成剩余的个体


    left_size = pop_size - len(parent)
    for i in range(left_size):
        structure, _ = sample_robot(shape)
        while (hashable(structure) in population_hashes):
            structure, _ = sample_robot(shape)
        parent.append(structure)
        population_hashes[hashable(structure)] = i

    ## 真实评估初代种群
    group = mp.Group()
    for i in range(len(parent)):
        tmp_s = parent[i]
        ppo_args = ((tmp_s, get_full_connectivity(tmp_s)), tc, (controler_path, num_evaluations+i), env_name)
        group.add_job(run_ppo, ppo_args)
    group.run_jobs(num_cores)
    rewards = group.reward
    parent_fits = get_output(rewards)

    ## 根据初代个体的适应度值更新一些参数
    num_evaluations = len(parent_fits)
    cur_optimal = np.max(parent_fits)
    fits_rec[0:num_evaluations] = parent_fits
    ## 因为是初代个体，所有初代个体的父代个体都标记为-1
    par_id_rec[0:num_evaluations] = -1
    cur_pop_id = np.arange(0, num_evaluations)

    ## 保存初代种群
    for i in range(len(parent)):
        temp_path = os.path.join(structure_path, str(i))
        np.savez(temp_path, parent[i])


    ## 写入所有真实评估的个体的适应度值，随时保存结果
    optima_path = os.path.join(llmco_path, 'generations.csv')
    with open(optima_path, 'w', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        for pfi in range(len(parent_fits)):
            writer.writerow([pfi, parent_fits[pfi]])


    while num_evaluations < max_evaluations:

        gen = gen + 1

        print('Gen', gen)

        if need_llm == True and gen >= 2:
            ## neded_llm如果是真，表示上一代交叉变异中没有生成更好的个体，下一代就使用LLM生成一部分个体
            ## 1. 拿到轨迹数据
            traj = get_env_traj_cur(structure_path, fits_rec, par_id_rec)
            ## 2. 使用LLM生成候选结构
            llm_stru_str = gener_stru(env_name, traj, llmco_path)
            ## 3. 数据处理
            llm_stru = grids_str_to_tuple_set(llm_stru_str, population_hashes)
            var_size = pop_size - len(llm_stru)
            var_structure = variation(parent, parent_fits, population_hashes, cur_pop_id, par_id_rec, var_size)
            off_structure = llm_stru + var_structure
        else:
            off_structure = variation(parent, parent_fits, population_hashes, cur_pop_id, par_id_rec, pop_size)



        off_size = len(off_structure)
        group = mp.Group()
        for j in range(off_size):
            ppo_args = ((off_structure[j], get_full_connectivity(off_structure[j])), tc, (controler_path, num_evaluations+j), env_name)
            group.add_job(run_ppo, ppo_args)
            temp_path = os.path.join(structure_path, str(num_evaluations+j))
            np.savez(temp_path, off_structure[j])
        group.run_jobs(num_cores)
        rewards = group.reward
        off_fits = get_output(rewards)
        group.jobs.clear()
        group.return_data.clear()
        group.callback.clear()


        ## 更新适应度记录
        fits_rec[num_evaluations:num_evaluations+off_size] = off_fits
        ## 子代个体的编号
        off_ids = np.arange(num_evaluations, num_evaluations+off_size)
        ## 4. 判断需不需要使用LLM生成新的个体
        if np.max(off_fits) > cur_optimal:
            need_llm = False
        else:
            need_llm = True


        # 准备在环境选择中需要用到的数据
        combined_off = parent+off_structure
        combined_fits = np.append(parent_fits, off_fits)
        combined_ids = np.append(cur_pop_id, off_ids)

        ## 环境选择
        parent, parent_fits, cur_pop_id = maintain_pop(combined_off, combined_fits, combined_ids, pop_size)

        num_evaluations = num_evaluations + off_size

        cur_optimal = np.max(parent_fits)


        ## 写入所有真实评估的个体的适应度值，随时保存结果
        optima_path = os.path.join(llmco_path, 'generations.csv')
        with open(optima_path, 'a+', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            for pfi in range(off_size):
                writer.writerow([pfi, off_fits[pfi]])