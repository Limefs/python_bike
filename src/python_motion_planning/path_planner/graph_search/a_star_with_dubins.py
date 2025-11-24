"""
@file: a_star_with_dubins.py
@brief: A* algorithm fused with Dubins curve for non-holonomic path planning
@author: Your Name
@update: 2025.10.3
"""
import math
from typing import Union, List, Dict
import numpy as np

from python_motion_planning.path_planner.graph_search.a_star import AStar
from python_motion_planning.common.env.node import Node
from python_motion_planning.curve_generator.dubins_curve import Dubins
from python_motion_planning.common.env.map.grid import Grid
from python_motion_planning.common.utils.geometry import Geometry


class AStarWithDubins(AStar):
    """
    A* algorithm fused with Dubins curve for non-holonomic path planning.
    Suitable for robots with motion constraints (e.g., car-like robots).
    """
    def __init__(self, *args, max_curv: float = 1.0, step: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        # 初始化杜宾曲线生成器（使用代码库中的Dubins类）
        self.dubins = Dubins(step=step, max_curv=max_curv)

    def get_cost(self, current_node: Node, next_node: Node) -> float:
        """
        重写代价计算：使用杜宾曲线长度作为两节点（含位姿）的代价
        """
        start_pose = current_node.current  # 格式：(x, y, yaw)
        goal_pose = next_node.current

        # 检查位姿是否包含朝向信息
        if len(start_pose) != 3 or len(goal_pose) != 3:
            return float('inf')

        # 调用杜宾曲线生成方法（代码库中Dubins类的generation接口）
        cost, mode, x_list, y_list, yaw_list = self.dubins.generation(start_pose, goal_pose)

        # 曲线生成失败或路径过短
        if cost is None or len(x_list) < 2:
            return float('inf')

        # 检查曲线是否与障碍物碰撞（使用Grid类的碰撞检测）
        for i in range(len(x_list) - 1):
            p1 = (x_list[i], y_list[i])
            p2 = (x_list[i+1], y_list[i+1])
            if self.map_.in_collision(p1, p2):
                return float('inf')

        return cost  # 代价为曲线长度

    def get_heuristic(self, node: Node) -> float:
        """启发式函数：欧氏距离（忽略朝向，加速搜索）"""
        x, y, _ = node.current
        gx, gy, _ = self.goal
        return math.hypot(x - gx, y - gy)