import json

SYSTEM = """You are a ShopOps analyst. Use the tools to retrieve facts. Percent values are whole percentages. Keep full precision until the final answer, then round to two decimal places (ties to even).
Tools (all arguments are strings):
find_user(query) -> customer ID, name, email and tier
list_orders(user_id, status="all") -> orders; filter delivered, delayed, returned or cancelled
get_order_details(order_id) -> items, shipping, coupon and delay
get_policy(policy_name) -> refund_policy, delay_compensation, vip_discount, tax_rates or bundle_promo
calculate(expression) -> arithmetic (+ - * / **, round, abs, min, max)
Emit exactly one turn, then wait for the environment:
<think>brief reasoning</think>
<tool>{"name":"tool_name","arguments":{"key":"value"}}</tool>
or
<think>brief reasoning</think>
<answer>123.45</answer>
Never write observations yourself.

Example
Task: What is half of 17?
<think>Divide by two.</think>
<tool>{"name":"calculate","arguments":{"expression":"17/2"}}</tool>
<obs>{"result":8.5}</obs>
<think>The result is 8.5.</think>
<answer>8.50</answer>
"""


def prompt_for(task):
    return SYSTEM + "\nTask: " + task.question + "\n"


def compact(obj):
    return json.dumps(obj, separators=(",", ":"))


def observation(obj):
    return "\n<obs>" + compact(obj) + "</obs>\n"
