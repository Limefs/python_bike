# 导入必要的模块
import random
import numpy as np

# 固定随机种子，保证结果可复现
random.seed(0)
np.random.seed(0)

# 从库中导入核心组件
from python_motion_planning.common.env import Grid, TYPES  # 环境与地图
from python_motion_planning.path_planner import RRT  # RRT规划器
from python_motion_planning.common.visualizer import Visualizer  # 可视化工具

# 1. 创建地图环境（2D网格）
# 定义地图边界：x∈[0, 50], y∈[0, 50]
map_bounds = [[0, 50], [0, 50]]
map_ = Grid(bounds=map_bounds)

# 在地图中添加障碍物（可选）
# 例如：在(20,20)到(30,30)区域设置障碍物
map_.type_map[20:30, 20:30] = TYPES.OBSTACLE

# 2. 定义起点和终点
start = (5, 5)
goal = (45, 45)

# 3. 初始化RRT规划器并规划路径
planner = RRT(map_=map_, start=start, goal=goal, max_dist=5.0)  # 可调整参数
path, path_info = planner.plan()

# 4. 打印规划结果
if path_info["success"]:
    print("规划成功！路径点：", path)
else:
    print("规划失败！")

# 5. 可视化结果
vis = Visualizer("我的RRT路径规划示例")
vis.plot_grid_map(map_)  # 绘制地图
vis.plot_path(path, color="green", linewidth=2)  # 绘制路径
vis.plot_expand_tree(path_info["expand"])  # 绘制探索树（RRT特色）
vis.show()  # 显示图像
vis.close()