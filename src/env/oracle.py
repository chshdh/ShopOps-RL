"""Expert demonstrations. Read only task instructions and actual tool results."""

from decimal import Decimal

from src.agent.prompt import compact, observation, prompt_for
from src.env.shopops_env import ShopOpsEnv, retrieved_facts
from src.env.task_generator import TEMPLATES


def solve(task):
    env = ShopOpsEnv(task)
    turns = []
    facts = set()

    def call(reason, name, **args):
        action = {"name": name, "arguments": args}
        obs = env.execute(name, args)
        assert "error" not in obs, (task.task_id, action, obs)
        facts.update(retrieved_facts(name, args, obs))
        turns.append(
            {
                "assistant": f"<think>{reason}</think>\n<tool>{compact(action)}</tool>",
                "obs": observation(obs),
            }
        )
        return obs

    def policy(key):
        return call("Check the applicable rules.", "get_policy", policy_name=key)

    n = TEMPLATES.index(task.template) + 1
    u = call("Identify the customer and tier.", "find_user", query=task.query)
    tier = u["tier"]
    orders = []
    if n != 2:
        rows = call(
            "Filter by order status.",
            "list_orders",
            user_id=u["user_id"],
            status=task.status,
        )
        orders = [
            call(
                "Inspect charges and items.",
                "get_order_details",
                order_id=r["order_id"],
            )
            for r in rows
        ]
    if n in (2, 5):
        vip = policy("vip_discount")[tier]
    if n in (4, 7):
        refund = policy("refund_policy")
    if n in (3, 7):
        delay = policy("delay_compensation")
    if n == 6:
        tax, promo = policy("tax_rates"), policy("bundle_promo")

    terms = []
    if n == 2:
        terms.append(f"{task.quoted}*(100-{vip})/100")
    for o in orders:
        lines = [(f"{i['qty']}*{i['unit_price']}", i["category"]) for i in o["items"]]
        coupon = 100 - o["coupon_pct"]
        net = "(" + "+".join(line for line, _ in lines) + f")*{coupon}/100"
        shipping = str(o["shipping_fee"])
        if n == 1:
            terms.append(net)
            if task.shipping:
                terms.append(shipping)
        if n == 7:
            # A line-by-line expansion for ten items can exceed the turn budget.
            # Combine exact decimal line amounts before asking for caps and totals.
            gross = Decimal(0)
            refundable = Decimal(0)
            for item in o["items"]:
                line_total = Decimal(str(item["unit_price"])) * item["qty"]
                gross += line_total
                fee = (
                    0
                    if tier in refund["waived_tiers"]
                    else refund["restocking_pct"][item["category"]]
                )
                refundable += line_total * (100 - fee) / 100
            net = str(gross * coupon / 100)
            terms.append(f"{refundable}*{coupon}/100")
            if refund["refund_shipping"]:
                terms.append(shipping)
        if n == 4:
            for line, cat in lines:
                fee = (
                    0
                    if tier in refund["waived_tiers"]
                    else refund["restocking_pct"][cat]
                )
                terms.append(f"{line}*{coupon}*{100 - fee}/10000")
            if refund["refund_shipping"]:
                terms.append(shipping)
        if n in (3, 7):
            days = o["delay_days"]
            terms.append(
                f"min({delay['per_day'][tier]}*{days},{net}*{delay['cap_pct']}/100)"
                if days >= delay["min_days"]
                else "0"
            )
        if n == 5:
            terms.extend([net + f"*{100 - vip}/100", shipping])
        if n == 6:
            units = sum(i["qty"] for i in o["items"])
            bundle = 100 - (promo["discount_pct"] if units >= promo["min_units"] else 0)
            terms.extend(
                f"{line}*{coupon}*{bundle}*{100 + tax[cat]}/1000000"
                for line, cat in lines
            )
            terms.append(shipping)
    if terms:
        answer = call(
            "Compute the amount and round once.",
            "calculate",
            expression="round(" + "+".join(terms) + ",2)",
        )["result"]
    assert len(turns) == task.oracle_steps and facts == set(task.required_facts)
    assert abs(answer - task.gold_answer) <= 0.01, (
        task.task_id,
        answer,
        task.gold_answer,
    )
    turns.append(
        {
            "assistant": f"<think>The final amount is ready.</think>\n<answer>{answer:.2f}</answer>",
            "obs": "",
        }
    )
    return {
        "task_id": task.task_id,
        "template": task.template,
        "prompt": prompt_for(task),
        "turns": turns,
        "gold_answer": answer,
    }
