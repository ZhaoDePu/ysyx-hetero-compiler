"""Run the six frozen fib cases on a restricted Python function definition."""
import ast
import re
import resource
import sys
from pathlib import Path

cases = (0, 1, 2, 5, 10, 15)
expected = (0, 1, 1, 5, 55, 610)
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
text = Path(sys.argv[1]).read_text()
allowed = {
    ast.FunctionDef, ast.arguments, ast.arg, ast.Assign, ast.AugAssign,
    ast.Tuple, ast.If, ast.For, ast.While, ast.Compare, ast.Call, ast.Name,
    ast.Constant, ast.Return, ast.BinOp, ast.Add, ast.Sub, ast.Eq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Load, ast.Store, ast.Expr,
}
for block in re.findall(r"\x60\x60\x60python\s*\n(.*?)\x60\x60\x60", text, re.S | re.I):
    try:
        tree = ast.parse(block)
    except SyntaxError:
        continue
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "fib"]
    if len(functions) != 1:
        continue
    fn = functions[0]
    if fn.decorator_list or fn.returns or any(node.annotation for node in fn.args.args):
        continue
    if any(type(node) not in allowed for node in ast.walk(fn)):
        continue
    if any(node.func.id not in ("range", "fib") for node in ast.walk(fn)
           if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        continue
    if any(not isinstance(node.func, ast.Name) for node in ast.walk(fn) if isinstance(node, ast.Call)):
        continue
    namespace = {"__builtins__": {}, "range": range}
    try:
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "<candidate-fib>", "exec"), namespace)
        results = tuple(namespace["fib"](n) for n in cases)
    except (NameError, TypeError, ValueError, RecursionError):
        continue
    print("cases =", cases)
    print("expected =", expected)
    print("actual =", results)
    ok = sum(x == y for x, y in zip(results, expected))
    print(f"{ok}/6")
    sys.exit(0 if ok == 6 else 1)
print("0/6 (no complete supported fib definition)")
sys.exit(1)
