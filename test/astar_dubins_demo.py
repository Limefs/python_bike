"""
@file: astar_dubins_demo.py
@brief: Demo of A* algorithm fused with Dubins curve (non-holonomic path planning)
@author: Your Name
@update: 2025.11.25
"""
# 所有导入统一放在文件开头（符合Python规范，避免函数内导入）
import math
import numpy as np
import random

# 1. 导入仓库核心模块（严格匹配文件路径，指向具体py文件）
from python_motion_planning.common.env.map.dubins_grid import DubinsGrid  # 修正：指向具体py文件
from python_motion_planning.common.env.map.grid import Grid  # 显式导入Grid（冗余但增强可读性）
from python_motion_planning.common.env.types import TYPES  # 障碍物/起点/终点类型定义
from python_motion_planning.path_planner.graph_search.a_star_with_dubins import AStarWithDubins  # 修正：直接导入目标类
from python_motion_planning.common.visualizer import Visualizer  # 可视化工具
from python_motion_planning.common.utils.geometry import Geometry  # 工具类（备用）

def main():
    # 初始化随机种子（确保结果可复现，放在函数开头）
    random.seed(0)
    np.random.seed(0)

    # 2. 创建地图（严格遵循Grid类初始化规范）
    map_bounds = [[0, 51], [0, 31]]  # 地图边界：x∈[0,51), y∈[0,31)（对应type_map形状(51,31)）
    resolution = 1.0  # 网格分辨率：1m/格
    map_ = DubinsGrid(bounds=map_bounds, resolution=resolution)  # 初始化扩展网格类

    # 3. 设置地图障碍物（确保索引不越界，符合numpy数组操作规范）
    map_.fill_boundary_with_obstacles()  # 填充边界障碍物（仓库Grid类自带方法）
    # 手动添加障碍物（基于type_map的numpy数组索引，左闭右开）
    map_.type_map[10:21, 15] = TYPES.OBSTACLE  # 竖直线障碍：x=10~20，y=15
    map_.type_map[20, :15] = TYPES.OBSTACLE    # 水平线障碍：x=20，y=0~14
    map_.type_map[30, 15:] = TYPES.OBSTACLE    # 水平线障碍：x=30，y=15~30
    map_.type_map[40, :16] = TYPES.OBSTACLE    # 水平线障碍：x=40，y=0~15
    map_.inflate_obstacles(radius=3)  # 障碍物膨胀（避障安全距离，仓库自带方法）

    # 4. 定义起点和终点（含朝向，确保坐标在地图内且非障碍物）
    start_pose = (5.0, 5.0, 0.0)           # (x=5, y=5, 朝向0弧度)：整数坐标避免浮点数索引问题
    goal_pose = (45.0, 25.0, math.pi/2)    # (x=45, y=25, 朝向90度)：在地图内且远离障碍

    # 标记起点和终点（转换为整数索引，避免numpy数组浮点数索引错误）
    start_x, start_y = int(start_pose[0]), int(start_pose[1])
    goal_x, goal_y = int(goal_pose[0]), int(goal_pose[1])
    # 双重检查：确保起点终点非障碍物
    if map_.is_obstacle((start_x, start_y)):
        raise ValueError("起点在障碍物内，请调整起点位置")
    if map_.is_obstacle((goal_x, goal_y)):
        raise ValueError("终点在障碍物内，请调整终点位置")
    # 标记类型（符合仓库TYPES枚举规范）
    map_.type_map[start_x, start_y] = TYPES.START
    map_.type_map[goal_x, goal_y] = TYPES.GOAL

    # 5. 初始化规划器（参数符合AStarWithDubins类构造函数）
    planner = AStarWithDubins(
        map_=map_,          # 传入扩展后的网格地图
        start=start_pose,   # 起点位姿（x,y,yaw）
        goal=goal_pose,     # 终点位姿（x,y,yaw）
        max_curv=0.8,       # 杜宾曲线最大曲率（1/转弯半径，适配差分驱动机器人）
        step=0.5            # 杜宾曲线插值步长（0.5m/点，平衡平滑度和效率）
    )

    # 6. 执行路径规划（匹配基础A*类的plan方法返回格式）
    print("开始路径规划...")
    path, path_info = planner.plan()  # path：位姿列表[(x,y,yaw), ...]；path_info：字典包含规划信息

    # 7. 输出规划结果（键名匹配基础A*类的返回，避免不存在的键）
    success = path_info.get("success", False)
    print(f"规划结果: {'成功' if success else '失败'}")
    if success:
        total_cost = path_info.get("cost", 0.0)  # 基础A*返回"cost"而非"length"，修正键名
        expand_nodes = path_info.get("expand", [])
        print(f"路径总代价（杜宾曲线总长度）: {total_cost:.2f}m")
        print(f"扩展节点数: {len(expand_nodes)}")
        print(f"路径位姿点数: {len(path)}")
    else:
        print("规划失败原因:", path_info.get("reason", "未知错误"))
        return  # 规划失败直接退出，避免后续可视化报错

    # 8. 可视化（严格使用仓库Visualizer的现有API）
    vis = Visualizer("A* + Dubins Curve Demo")  # 初始化可视化工具
    vis.plot_grid_map(map_)  # 绘制网格地图（仓库支持的核心方法）
    # 绘制规划路径（仅取x,y坐标，符合plot_path的输入要求）
    path_xy = [(pose[0], pose[1]) for pose in path]
    vis.plot_path(path_xy, color="red", linewidth=2)  # 指定线宽增强可读性
    # 绘制扩展节点（path_info["expand"]为扩展节点列表，符合plot_expand_tree要求）
    vis.plot_expand_tree(path_info["expand"], color="lightblue", alpha=0.5)  # 透明化避免遮挡
    # 显示窗口（block=True确保窗口持续显示）
    vis.show(block=True)
    vis.close()  # 关闭窗口释放资源

if __name__ == "__main__":
    main()