"""Interpret a small, typed Qwen3MLP forward-body language. Never execute generated Python."""
import ast
from functools import lru_cache

# Values describe the mathematical expression, independent of local variable names.
OPS = {
    'gate': (('x',), ('g',)), 'up': (('x',), ('u',)),
    'gate_up': (('x',), ('g', 'u')),
    'silu': (('g',), ('s',)), 'mul': (('s', 'u'), ('h',)),
    'swiglu': (('g', 'u'), ('h',)), 'down': (('h',), ('y',)),
}
SPEC = """可选 mlp 字段为替换全部 Qwen3MLP.forward 的函数体字符串。原始数学定义 down(silu(gate(x))*up(x))。
只允许一行一条局部变量赋值，最后 return 一个变量。每项只计算一次，参数必须是已有变量，使用每个投影一次。
gate(x) 输出 g、up(x) 输出 u，或双变量解包 gate_up(x) 合并投影。silu(g) 输出 s、mul(s,u) 输出 h，
或 swiglu(g,u) 融合输出 h。down(h) 输出 y，必须返回 y。局部变量名自选。不可重复赋值、嵌套、导入或写注释。
只改变量名或照抄原顺序不构成新补丁。省略 mlp 表示使用原生前馈层。"""

@lru_cache(maxsize=64)
def compile_body(source):
    if not isinstance(source, str) or not 1 <= len(source) <= 512 or not source.isascii() or '#' in source:
        raise ValueError('invalid MLP source')
    try:
        body = ast.parse(source.strip()).body
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError('invalid MLP syntax') from None
    if not 4 <= len(body) <= 6 or not isinstance(body[-1], ast.Return):
        raise ValueError('MLP requires 3..5 assignments and return')
    names, ops = {'x': 'x'}, []
    for stmt in body[:-1]:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.value, ast.Call):
            raise ValueError('expected one assignment per MLP operation')
        call = stmt.value
        if not isinstance(call.func, ast.Name) or call.func.id not in OPS or call.keywords:
            raise ValueError('unsupported MLP operator')
        key = call.func.id
        inputs, outputs = OPS[key]
        if (any(not isinstance(arg, ast.Name) for arg in call.args)
                or tuple(names.get(arg.id) for arg in call.args) != inputs):
            raise ValueError('invalid MLP inputs')
        lhs = stmt.targets[0]
        dest = lhs.elts if isinstance(lhs, ast.Tuple) else [lhs]
        if len(dest) != len(outputs):
            raise ValueError('invalid MLP output arity')
        for var, tag in zip(dest, outputs, strict=True):
            if (not isinstance(var, ast.Name) or var.id in names or var.id in OPS
                    or tag in names.values() or var.id.startswith('_')):
                raise ValueError('duplicate or invalid MLP value')
            names[var.id] = tag
        ops.append(key)
    ret = body[-1].value
    if (not isinstance(ret, ast.Name) or names.get(ret.id) != 'y'
            or ('silu' in ops and 'swiglu' in ops)):
        raise ValueError('MLP must return exactly one complete projection')
    if ops == ['gate','silu','up','mul','down']:
        raise ValueError('identical to original MLP')
    return tuple(ops)


def make_forward(module, ops):
    import torch
    from torch.nn.functional import linear
    if any(getattr(module, k).bias is not None for k in ('gate_proj','up_proj','down_proj')):
        raise ValueError('requires bias-free Qwen3 projections')
    paired = 'gate_up' in ops and 'swiglu' in ops
    if 'swiglu' in ops:
        from torch_npu import npu_swiglu

    def forward(x):
        for op in ops:
            if op == 'gate':
                g = module.gate_proj(x)
            elif op == 'up':
                u = module.up_proj(x)
            elif op == 'gate_up':
                w = torch.cat((module.gate_proj.weight, module.up_proj.weight), dim=0)
                packed = linear(x, w)
                if not paired:
                    g, u = packed.chunk(2, dim=-1)
            elif op == 'silu':
                s = module.act_fn(g)
            elif op == 'mul':
                h = s * u
            elif op == 'swiglu':
                h = npu_swiglu(packed if paired else torch.cat((g, u), dim=-1), dim=-1)
            elif op == 'down':
                return module.down_proj(h)
        raise RuntimeError('incomplete MLP')
    return forward


def install_mlp(layer, source):
    mlp = getattr(layer, 'mlp', None)
    if mlp is None and source is None:
        return
    if getattr(mlp, '_infra_patched', False):
        del mlp.forward, mlp._infra_patched
    if source is not None:
        if 'forward' in vars(mlp):
            raise RuntimeError('refusing to overwrite a pre-existing instance method')
        mlp.forward = make_forward(mlp, compile_body(source))
        mlp._infra_patched = True
