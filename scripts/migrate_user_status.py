"""仅为已有用户表增加账号状态，绝不调用重建示例数据的init_db。"""
from db.repository import migrate_user_status


if __name__ == "__main__":
    changed = migrate_user_status()
    print("已增加账号状态列，原数据保留" if changed else "账号状态列已存在，无需修改")
