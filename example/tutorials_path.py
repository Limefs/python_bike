import random
random.seed(0)

import numpy as np
np.random.seed(0)

from python_motion_planning.common import *
from python_motion_planning.path_planner import *
from python_motion_planning.controller import *

map_ = Grid(bounds=[[0, 51], [0, 31]])

map_.fill_boundary_with_obstacles()
map_.type_map[10:21, 15] = TYPES.OBSTACLE
map_.type_map[20, :15] = TYPES.OBSTACLE
map_.type_map[30, 15:] = TYPES.OBSTACLE
map_.type_map[40, :16] = TYPES.OBSTACLE

map_.inflate_obstacles(radius=3)

start = (5, 5)
goal = (45, 25)

map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

# 初始化 传入地图、起点、终点
planner = AStar(map_=map_, start=start, goal=goal)
# plan() 方法返回规划结果，path为网格坐标下的路径点列表，path_info包含规划细节(如拓展点、路径长度等)
path, path_info = planner.plan()
# print(path)
# print(path_info)
# 将 A * 算法搜索过程中扩展的节点（path_info["expand"]）标记到地图上，用于后续可视化（展示搜索过程）
map_.fill_expands(path_info["expand"])  # for visualizing the expanded nodes
# 将A*路径从网格坐标转换为世界坐标
path_world = map_.path_map_to_world(path)
print(path_world)

dim = 2 # 2d 环境
# obstacle_grid 关联创建地图,用于碰撞检测 关闭机器人之间的碰撞
env = ToySimulator(dim=dim, obstacle_grid=map_, robot_collisions=False)

robots = {
    # 全向移动机器人
    "1": CircularRobot(dim=dim, radius=1, pose=np.array([5.5, 5.5, 0]), vel=np.zeros(3),
                action_min=np.array([-2, -2, -3.14]), action_max=np.array([2, 2, 3.14]), color="C0", text="1"),
    # 差速驱动机器人
    "2": DiffDriveRobot(dim=dim, radius=1, pose=np.array([5.5, 5.5, 0]), vel=np.zeros(3),
                action_min=np.array([-2.82, 0, -6.28]), action_max=np.array([2.82, 0, 6.28]), color="C1", text="2")
}

# 为每个机器人创建纯追踪控制器
controllers = {}
for rid, robot in robots.items():
    # 构建机器人的观测空间（obs_space）和动作空间（act_space）（定义状态和控制量的范围）；
    obs_space, act_space = env.build_robot_spaces(robot) 
    # PurePursuit控制器，根据世界坐标路径path_world 计算控制指令，限制最大线速度 3、最大角速度 3.14；
    controllers[rid] = PurePursuit(obs_space, act_space, env.dt, path_world, max_lin_speed=3, max_ang_speed=3.14)
    # 添加机器人到模拟器
    env.add_robot(rid, robot)
# 重置模拟器，返回初始观测obs（机器人的初始状态）。
obs, _ = env.reset()


# 创建可视化工具
vis = Visualizer("Path Visualizer")
# 渲染模拟器 运行300步模拟，显示机器人轨迹 显示环境信息（步数、时间） 不显示欧式符号距离场地图
vis.render_toy_simulator(env, controllers, steps=300, show_traj=True, show_env_info=True, grid_kwargs={"show_esdf": False})
# 可视化中绘制 A*规划原始路径 虚线
vis.plot_path(path, style="--", color="C4")
# 显示
vis.show()
# 输出轨迹信息 打印每个机器人的轨迹统计信息（如轨迹长度、是否成功到达终点、到达时间等）
for rid in robots:
    ctrl = controllers[rid]
    print(rid, ":", vis.get_traj_info(rid, ctrl.goal, ctrl.goal_dist_tol, ctrl.goal_orient_tol))
vis.close()