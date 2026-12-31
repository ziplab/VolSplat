"""
Depth Anything 3 module - integrated into VolSplat 2
"""

# 添加当前模块到 sys.path，使得内部的绝对导入可以工作
import sys
from pathlib import Path

# 获取 src 目录的路径
_src_path = Path(__file__).parent.parent
if str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))
