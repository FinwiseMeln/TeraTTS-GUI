"""Статическая проверка: обращения к tkinter-переменным из фоновых потоков."""
import ast
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[2] / "app" / "teratts_gui.py"
source = TARGET.read_text(encoding="utf-8")
tree = ast.parse(source)

# Функции, которые выполняются в фоновом потоке
BACKGROUND_MARKERS = ("_do", "run", "run_synthesis_worker", "_process_task", "_process_single_file",
                      "_process_directory", "worker", "_worker")


def is_tk_var_get(node) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "get":
        return False
    if not isinstance(func.value, ast.Attribute):
        return False
    return func.value.attr.endswith("_var") or func.value.attr in ("processing_mode", "selected_speaker_name")


class Visitor(ast.NodeVisitor):
    def __init__(self):
        self.stack = []
        self.hits = []

    def visit_FunctionDef(self, node):
        self.stack.append(node)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node):
        if self.stack and is_tk_var_get(node):
            fn = self.stack[-1]
            # поток создаётся в родителе?
            background = any(s.name in BACKGROUND_MARKERS for s in self.stack)
            if background:
                self.hits.append((node.lineno, fn.name, ast.unparse(node)))
        self.generic_visit(node)


Visitor().visit(tree)

v = Visitor()
v.visit(tree)
if v.hits:
    print("ОБНАРУЖЕНЫ обращения к tkinter-переменным в фоновых функциях:")
    for lineno, fname, call in v.hits:
        print(f"  L{lineno}  в {fname}():  {call}")
    sys.exit(1)
print("OK: в фоновых функциях обращений к tkinter-переменным нет")
