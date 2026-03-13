import os
import ast


def list_classes(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        try:
            tree = ast.parse(f.read())
            classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
            return classes
        except Exception as e:
            return [f"无法读取: {e}"]


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(current_dir, 'models')

    print(f"🔍 正在扫描目录: {models_dir}")

    if not os.path.exists(models_dir):
        print("❌ 找不到 models 文件夹！")
        return

    files = [f for f in os.listdir(models_dir) if f.endswith('.py') and not f.startswith('__')]

    for file in files:
        path = os.path.join(models_dir, file)
        classes = list_classes(path)
        print(f"\n📂 文件: {file}")
        print(f"   └── 发现类: {classes}")


if __name__ == "__main__":
    main()