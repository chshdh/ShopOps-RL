"""Read-only per-task tools. Model text is never passed to eval."""

import ast
import operator
from copy import deepcopy
from decimal import Decimal, localcontext
from inspect import signature

TOOLS = ("find_user", "list_orders", "get_order_details", "get_policy", "calculate")
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = Decimal(str(node.value))
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        x = _number(node.operand)
        value = -x if isinstance(node.op, ast.USub) else x
    elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
        x, y = _number(node.left), _number(node.right)
        if isinstance(node.op, ast.Pow) and abs(y) > 10:
            raise ValueError
        value = OPS[type(node.op)](x, y)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and not node.keywords
    ):
        name = node.func.id
        args = [_number(a) for a in node.args]
        if name in ("min", "max") and args:
            value = (min if name == "min" else max)(args)
        elif name == "abs" and len(args) == 1:
            value = abs(args[0])
        elif name == "round" and len(args) in (1, 2):
            n = args[1] if len(args) == 2 else 0
            if n != int(n) or abs(n) > 12:
                raise ValueError
            value = round(args[0], int(n))
        else:
            raise ValueError
    else:
        raise ValueError
    if not value.is_finite() or abs(value) > 10**18:
        raise ValueError
    return value


def calculate(expression):
    try:
        if not isinstance(expression, str) or len(expression) > 1024:
            raise ValueError
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 384:
            raise ValueError
        with localcontext() as ctx:
            ctx.prec = 40
            return {"result": float(round(_number(tree.body), 4))}
    except (SyntaxError, ArithmeticError, RecursionError, ValueError, TypeError):
        return {"error": "INVALID_EXPRESSION"}


class ShopOpsEnv:
    calculate = staticmethod(calculate)

    def __init__(self, task):
        self.users = {u["user_id"]: u for u in task.users}
        self.orders = {o["order_id"]: o for o in task.orders}
        self.policies = task.policies

    def find_user(self, query):
        q = query.strip().casefold()
        candidates = []
        for user in self.users.values():
            keys = (user["name"].casefold(), user["email"].casefold())
            if q in keys:
                return user.copy()
            if q and any(q in key for key in keys):
                candidates.append(user)
        return candidates[0].copy() if candidates else {"error": "USER_NOT_FOUND"}

    def list_orders(self, user_id, status="all"):
        if user_id not in self.users:
            return {"error": "INVALID_USER_ID"}
        if status not in ("all", "delivered", "delayed", "cancelled", "returned"):
            return {"error": "INVALID_STATUS"}
        return [
            {
                "order_id": o["order_id"],
                "date": o["date"],
                "status": o["status"],
                "total_items": sum(i["qty"] for i in o["items"]),
            }
            for o in self.orders.values()
            if o["user_id"] == user_id and status in ("all", o["status"])
        ]

    def get_order_details(self, order_id):
        order = self.orders.get(order_id)
        return (
            deepcopy({k: v for k, v in order.items() if k != "date"})
            if order
            else {"error": "INVALID_ORDER_ID"}
        )

    def get_policy(self, policy_name):
        return deepcopy(
            self.policies.get(
                policy_name, {"error": "INVALID_POLICY", "valid": sorted(self.policies)}
            )
        )

    def execute(self, name, arguments):
        if name not in TOOLS:
            return {"error": "UNKNOWN_TOOL"}
        fn = getattr(self, name)
        try:
            if not isinstance(arguments, dict) or not all(
                isinstance(v, str) for v in arguments.values()
            ):
                raise TypeError
            signature(fn).bind(**arguments)
        except TypeError:
            return {"error": "INVALID_ARGUMENTS"}
        return fn(**arguments)


def retrieved_facts(name, args, obs):
    """Return canonical identifiers only when the observation supplies the fact."""
    if isinstance(obs, dict) and "error" in obs:
        return []
    if name == "list_orders":
        return [
            (name, args["user_id"] + ":" + s)
            for s in sorted({o["status"] for o in obs})
        ]
    if name == "calculate":
        return []
    key = {
        "find_user": "user_id",
        "get_order_details": "order_id",
        "get_policy": "policy_name",
    }[name]
    return [(name, args[key] if name == "get_policy" else obs[key])]
