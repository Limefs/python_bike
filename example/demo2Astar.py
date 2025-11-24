import numpy as np

from python_motion_planning.common.env.map.grid import Grid
from python_motion_planning.common.env.types import TYPES
from python_motion_planning.path_planner.graph_search import AStar
from python_motion_planning.common.visualizer import Visualizer

# 1. 创建网格地图（边界[0,50]x[0,30]，保持不变）
map_ = Grid(bounds=[[0, 50], [0, 30]])
map_.fill_boundary_with_obstacles()  # 填充边界障碍物

# 2. 调整障碍物位置和范围（避免膨胀后堵死通道）
map_.type_map[12:18, 15] = TYPES.OBSTACLE  # 缩小垂直障碍物范围（原10-20→12-18）
map_.type_map[25, 8:22] = TYPES.OBSTACLE   # 缩小水平障碍物范围（原5-25→8-22）
map_.type_map[37:43, 20] = TYPES.OBSTACLE  # 缩小另一垂直障碍物范围（原35-45→37-43）

# 3. 降低膨胀半径（关键修正：从2→1，避免障碍物过度扩展）
map_.inflate_obstacles(radius=1)

# 4. 起点和终点（保持不变，确保未被障碍物覆盖）
start = (5, 5)
goal = (45, 25)
map_.type_map[start] = TYPES.START
map_.type_map[goal] = TYPES.GOAL

# 5. A*规划（添加失败处理）
planner = AStar(map_=map_, start=start, goal=goal)
path, path_info = planner.plan()

# 打印关键信息（明确是否成功）
print(f"规划成功: {path_info.get('success', False)}")
print(f"路径点数量: {len(path)}" if path else "无可行路径")
print(f"路径总成本: {path_info.get('cost', 'N/A')}")

# 6. 可视化（确保路径绘制逻辑正确）
if path:
    map_.fill_expands(path_info["expand"])  # 显示搜索过程的扩展节点
    vis = Visualizer("A* Path Planning Demo（已成功）")
    vis.plot_grid_map(map_)  # 绘制地图、障碍物、起止点
    vis.plot_path(path, style="-", color="red", linewidth=2)  # 路径用红色实线，更醒目
    vis.show()
    vis.close()
else:
    print("规划失败！原因：起点和终点被障碍物阻隔，无可行路径")