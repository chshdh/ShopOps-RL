"""Seed-local task generation with independent decimal ground truth."""

from dataclasses import dataclass
from decimal import Decimal as D
from random import Random

from src.utils.io import load_jsonl

TEMPLATES = (
    "T1_order_subtotal",
    "T2_vip_price",
    "T3_delay_comp",
    "T4_refund_net",
    "T5_multi_order_reconcile",
    "T6_full_invoice_settlement",
    "T7_ood_complex",
)
TIERS = ("standard", "silver", "gold", "platinum")
CATEGORIES = ("home", "tech", "office")
PRODUCTS = {
    "home": ["Lamp", "Rug", "Vase", "Mug"],
    "tech": ["Cable", "Hub", "Mouse", "Fan"],
    "office": ["Pen", "Pad", "Binder", "Tape"],
}


@dataclass
class Task:
    task_id: str
    template: str
    difficulty: str
    question: str
    query: str
    status: str
    quoted: float
    shipping: bool
    users: list
    orders: list
    policies: dict
    gold_answer: float
    oracle_steps: int
    required_tools: list
    required_facts: list

    def __post_init__(self):
        self.required_facts = [tuple(f) for f in self.required_facts]


def load_tasks(path):
    return [Task(**row) for row in load_jsonl(path)]


def _gold(n, user, orders, p, quoted, shipping):
    tier = user["tier"]
    vip = 100 - p["vip_discount"][tier]
    if n == 2:
        return D(str(quoted)) * vip / 100
    total = D(0)
    for o in orders:
        lines = [
            (
                D(str(i["unit_price"])) * i["qty"] * (100 - o["coupon_pct"]) / 100,
                i["category"],
            )
            for i in o["items"]
        ]
        net = sum(a for a, _ in lines)
        fee = D(str(o["shipping_fee"]))
        if n == 1:
            total += net + (fee if shipping else 0)
        if n in (3, 7):
            delay = p["delay_compensation"]
            if o["delay_days"] >= delay["min_days"]:
                total += min(
                    o["delay_days"] * delay["per_day"][tier],
                    net * delay["cap_pct"] / 100,
                )
        if n in (4, 7):
            r = p["refund_policy"]
            waived = tier in r["waived_tiers"]
            total += sum(
                a if waived else a * (100 - r["restocking_pct"][cat]) / 100
                for a, cat in lines
            )
            if r["refund_shipping"]:
                total += fee
        if n == 5:
            total += net * vip / 100 + fee
        if n == 6:
            promo = p["bundle_promo"]
            pct = (
                promo["discount_pct"]
                if sum(i["qty"] for i in o["items"]) >= promo["min_units"]
                else 0
            )
            total += (
                sum(
                    a * (100 - pct) * (100 + p["tax_rates"][cat]) / 10000
                    for a, cat in lines
                )
                + fee
            )
    return total


def generate_task(seed: int, template: str | None = None):
    rng = Random(seed)
    template = template or rng.choice(TEMPLATES[:6])
    n = TEMPLATES.index(template) + 1
    ood = n == 7
    status = (
        "delivered",
        "",
        "delayed",
        "returned",
        "delivered",
        "delivered",
        "delayed",
    )[n - 1]
    pick = rng.randint

    def rates(keys, a, b):
        return {k: pick(a, b) for k in keys}

    p = {
        "vip_discount": dict(
            zip(TIERS, sorted(rng.sample(range(20, 46) if ood else range(1, 20), 4)))
        ),
        "tax_rates": rates(CATEGORIES, 18, 30) if ood else rates(CATEGORIES, 2, 15),
        "bundle_promo": {"min_units": pick(3, 8), "discount_pct": pick(4, 20)},
        "delay_compensation": {
            "min_days": pick(2, 5),
            "cap_pct": pick(31, 55) if ood else pick(8, 25),
            "per_day": rates(TIERS, 25, 80) if ood else rates(TIERS, 2, 15),
        },
        "refund_policy": {
            "restocking_pct": rates(CATEGORIES, 21, 40)
            if ood
            else rates(CATEGORIES, 3, 18),
            "waived_tiers": list(TIERS[pick(2, 3) :]),
            "refund_shipping": rng.choice([True, False]),
        },
    }
    names = [
        a + " " + b
        for a in [
            "Ira",
            "Mia",
            "Leo",
            "Kai",
            "Ava",
            "Mei",
            "Zoe",
            "Ali",
            "Sam",
            "Yuki",
            "Nia",
            "Ben",
        ]
        for b in [
            "Kim",
            "Chen",
            "Park",
            "Ives",
            "Reed",
            "Shah",
            "Hall",
            "Cruz",
            "Fox",
            "Ray",
        ]
    ]
    users = [
        {
            "user_id": f"U{uid}",
            "name": name,
            "email": name.lower().replace(" ", ".") + f"{pick(10, 999)}@example.org",
            "tier": rng.choice(TIERS),
        }
        for uid, name in zip(rng.sample(range(100000, 999999), 4), rng.sample(names, 4))
    ]
    user = users[0]
    query = user[rng.choice(["name", "email"])]
    quoted, shipping = pick(2000, 90000) / 100, rng.choice([True, False])
    orders = []
    ids = iter(rng.sample(range(1000000, 9999999), 25))

    def add_order(u, s):
        items = []
        products = [(name, cat) for cat, names in PRODUCTS.items() for name in names]
        for name, cat in rng.sample(products, pick(4, 5) if ood else pick(1, 3)):
            items.append(
                {
                    "name": name,
                    "category": cat,
                    "qty": pick(5, 9) if ood else pick(1, 4),
                    "unit_price": pick(250, 18000) / 100,
                }
            )
        orders.append(
            {
                "order_id": f"O{next(ids)}",
                "date": f"2025-{pick(1, 12):02}-{pick(1, 28):02}",
                "user_id": u["user_id"],
                "status": s,
                "items": items,
                "shipping_fee": pick(100, 1800) / 100,
                "delay_days": (pick(12, 30) if ood else pick(1, 10))
                if s == "delayed"
                else 0,
                "coupon_pct": pick(26, 45) if ood else pick(0, 20),
            }
        )

    if n != 2:
        for _ in range(2 if n in (5, 7) else 1):
            add_order(user, status)
    target = orders.copy()
    statuses = ["delivered", "delayed", "cancelled", "returned"]
    for _ in range(pick(4, 5) if ood else pick(1, 3)):
        add_order(user, rng.choice([s for s in statuses if s != status]))
    for u in users[1:]:
        add_order(u, rng.choice(statuses))
    rng.shuffle(orders)
    rng.shuffle(users)
    delay_rule = "At min_days or more, credit all delay days at the tier rate, capped per order at cap_pct of post-coupon items. Otherwise credit zero."
    refund_rule = "Apply category restocking fees after coupon unless the tier is waived. Include shipping only if refundable."
    questions = [
        f"Find the delivered order's item subtotal after coupon. {'Add' if shipping else 'Exclude'} shipping.",
        f"Apply the VIP discount to a cart of ${quoted:.2f}. What is the discounted price?",
        "Compute delayed order compensation. " + delay_rule,
        "Compute the returned order's refund. " + refund_rule,
        "Sum the payable amounts for both delivered orders. Apply coupon then VIP discount to items, then add each shipping fee.",
        "Settle the delivered invoice. Apply coupon, then bundle discount if total units reach min_units, then category tax. Add untaxed shipping.",
        "Both delayed orders will be refunded. Sum refunds and delay credits. "
        + refund_rule
        + " "
        + delay_rule,
    ]
    policies = [
        [],
        ["vip_discount"],
        ["delay_compensation"],
        ["refund_policy"],
        ["vip_discount"],
        ["tax_rates", "bundle_promo"],
        ["refund_policy", "delay_compensation"],
    ][n - 1]
    uid = user["user_id"]
    facts = [("find_user", uid)]
    if target:
        facts.append(("list_orders", uid + ":" + status))
        facts.extend(("get_order_details", o["order_id"]) for o in target)
    facts.extend(("get_policy", key) for key in policies)
    tools = list(dict.fromkeys(k for k, _ in facts))
    tools.append("calculate")
    gold = _gold(n, user, target, p, quoted, shipping)
    return Task(
        f"{template}-{seed}",
        template,
        ("easy", "medium", "hard", "ood")[(n - 1) // 2],
        f"Customer: {query}. " + questions[n - 1],
        query,
        status,
        quoted,
        shipping,
        users,
        orders,
        p,
        float(round(gold, 2)),
        len(facts) + 1,
        tools,
        facts,
    )
