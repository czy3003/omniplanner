# core/__init__.py
"""
OmniPlanner 核心模块
"""

from pathlib import Path

from dotenv import load_dotenv

# 找到项目根目录（假设 core/ 在根目录下）
root_dir = Path(__file__).parent.parent
env_path = root_dir / ".env"

# 加载 .env 文件
load_dotenv(dotenv_path=env_path)
