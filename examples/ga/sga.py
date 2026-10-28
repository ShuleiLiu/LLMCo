import os
import copy
import numpy as np
import csv
from ppo.run import run_ppo
import utils.mp_group as mp
from utils.algo_utils import get_percent_survival_evals, mutate, TerminationCondition, Structure
from evogym import hashable, get_full_connectivity, sample_robot


## 获得模型的输出，训练模型用
## reward的类型是字典，把它转换成数组
########
def get_output(reward):
    output = np.zeros(len(reward))
    for i in reward.keys():
        output[int(i)] = reward[i]
    return output


## 根据real_fits从大到小，只拿出前pop_size个个体
def maintain_pop(pop_genome, real_fits, pop_size):
    # 1. 拿到降序排列的索引
    sorted_id = np.argsort(-np.array(real_fits))
    # 2. 直接切片取出前 pop_size 个索引
    selected_ids = sorted_id[:pop_size]
    # 3. 提取对应的个体和适应度
    # 注意：如果 pop_genome 是 Python 列表，需要用列表推导式；如果是 NumPy 数组，可以直接 pop_genome[selected_ids]
    parent = [pop_genome[i] for i in selected_ids]
    parent_fits = [real_fits[i] for i in selected_ids]
    return parent, parent_fits



def variation(par, par_fit, size, record, par_id):
    off_stru = []
    par_size = len(par_fit)
    cur_fes = len(record)
    tmp = 0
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
            ## 记录子代个体的id
            record[hashable(tmp_child)] = cur_fes+tmp
            ## 获取父代个体的id
            pid = record[hashable(par[sel_id])]
            par_id[cur_fes+tmp] = int(pid)
            tmp = tmp + 1
    return off_stru




def run_sga(home_path, shape, max_evaluations, train_iters, num_cores, env_name):

    pop_size = 20

    # root_dir = os.getcwd()

    # home_path = os.path.join(root_dir, "saved_data_ga", experiment_name)

    ## 强化学习的终止条件
    tc = TerminationCondition(train_iters)
    ## 迭代次数
    gen = 0
    ## 优化中所有个体的哈希表
    population_hashes = {}

    # 创建文件夹
    controler_path = os.path.join(home_path, 'controllers')
    structure_path = os.path.join(home_path, 'structures')


    try:
        os.makedirs(controler_path)
        os.makedirs(structure_path)
    except:
        pass

    ##  随机初始化初代种群
    parent = []
    for i in range(pop_size):
        structure, _ = sample_robot(shape)
        while (hashable(structure) in population_hashes):
            structure, _ = sample_robot(shape)
        parent.append(structure)
        population_hashes[hashable(structure)] = i
    # 评价初代种群
    group = mp.Group()
    for i in range(len(parent)):
        ppo_args = ((parent[i], get_full_connectivity(parent[i])), tc, (controler_path, i), env_name, True)
        group.add_job(run_ppo, ppo_args)
        temp_path = os.path.join(structure_path, str(i))
        np.savez(temp_path, parent[i])
    group.run_jobs(num_cores)

    rewards = group.reward
    parent_fits = get_output(rewards)
    num_evaluations = len(parent_fits)
    par_id = np.zeros(max_evaluations) - 1

    ## 写入所有真实评估的个体的适应度值，随时保存结果
    optima_path = os.path.join(home_path, 'generations.csv')
    with open(optima_path, 'w', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        for pfi in range(len(parent_fits)):
            writer.writerow([pfi, parent_fits[pfi]])


    while num_evaluations < max_evaluations:

        off_structure = variation(parent, parent_fits, pop_size, population_hashes, par_id)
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

        # 环境选择
        combined_off = parent+off_structure
        combined_fits = np.append(parent_fits, off_fits)

        ## 环境选择
        parent, parent_fits = maintain_pop(combined_off, combined_fits, pop_size)

        num_evaluations = num_evaluations + off_size
        gen = gen + 1


        ## 写入所有真实评估的个体的适应度值，随时保存结果
        optima_path = os.path.join(home_path, 'generations.csv')
        with open(optima_path, 'a+', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            for pfi in range(off_size):
                writer.writerow([pfi, off_fits[pfi]])

    # ## 把每个个体的父代ID存入外部文档
    pid_path = os.path.join(home_path, 'par_id.csv')
    with open(pid_path, 'w', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(par_id)



    ## 输出进化轨迹
    ## 1. 找到最优个体，因为是从小到大排序，所以最后一个是最优个体
    # optima_id = np.argsort(parent_fits)[-1]
    # optima_stc = parent[optima_id]
    # ## 2. 获取最优个体的编号
    # optima_no = int(population_hashes[hashable(optima_stc)])
    # ## 3. 读取进化轨迹
    # trajectory = []
    # trajectory.append(optima_no)
    # pid = par_id[optima_no]
    # while pid >= 0:
    #     trajectory.append(int(pid))
    #     tmp_id = par_id[int(pid)]
    #     pid = tmp_id
    # print(trajectory)

    ## 把进化轨迹存入外部文档
    # optima_path = os.path.join(home_path, 'traj.csv')
    # with open(optima_path, 'w', encoding='utf-8') as fp:
    #     writer = csv.writer(fp)
    #     writer.writerow(trajectory)



