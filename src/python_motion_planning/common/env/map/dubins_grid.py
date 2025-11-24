"""
@file: dubins_grid.py
@brief: Grid map with pose (x, y, yaw) support for Dubins curve planning
@author: Your Name
@update: 2025.10.3
"""
import math
from typing import List
import numpy as np

from python_motion_planning.common.env.map.grid import Grid
from python_motion_planning.common.env.node import Node
from python_motion_planning.common.utils.geometry import Geometry


class DubinsGrid(Grid):
    """
    带位姿信息的网格地图，生成包含(x, y, yaw)的邻居节点
    """
    def get_neighbors(self, node: Node) -> List[Node]:
        """生成包含(x, y, yaw)的邻居节点"""
        x, y, yaw = node.current
        neighbors = []

        # 8方向坐标增量（网格移动）
        dirs = [(-1, -1), (-1, 0), (-1, 1),
                (0, -1),          (0, 1),
                (1, -1),  (1, 0), (1, 1)]
        # 朝向增量（±30°，单位弧度）
        yaw_incs = [-math.pi/6, 0, math.pi/6]

        for dx, dy in dirs:
            nx = x + dx
            ny = y + dy
            # 检查是否在地图边界内（复用Grid类的within_bounds方法，原is_inside_bounds为命名错误）
            if not self.within_bounds((nx, ny)):
                continue
            # 检查是否为可通行区域（复用Grid类方法）
            if not self.is_expandable((nx, ny)):
                continue
            # 生成不同朝向的邻居
            for dyaw in yaw_incs:
                # 角度标准化（使用Geometry.regularize_orient，原mod2pi为方法名错误）
                # 注意：regularize_orient接收np.ndarray，返回标准化后的数组
                new_yaw = Geometry.regularize_orient(np.array([yaw + dyaw]))[0]
                neighbor = Node(
                    current=(nx, ny, new_yaw),
                    parent=node.current,
                    g=0.0,
                    h=0.0
                )
                neighbors.append(neighbor)
        return neighbors