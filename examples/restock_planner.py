"""Restock Planner: the triad keeps a small online shop in stock and writes up the plan.

    python examples/restock_planner.py              # offline: scripted stand-ins, no API key
    python examples/restock_planner.py --mock-api   # the real SDK client against a local mock API
    python examples/restock_planner.py --live       # real models (needs ANTHROPIC_API_KEY)

This mission exercises more of the framework than Capacity Watch does:

* the Predictor finds the board empty and asks the Tracker for data, three levels deep;
* the sales feed times out once and the Tracker retries;
* an approval policy blocks an order above the spending cap, and the Commander adapts;
* the team produces a deliverable, ``out/restock_plan.md``.

The shop is simulated. Each run builds a fresh ``Shop``, so runs do not affect each other.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_triad import (
    AnthropicLLM,
    ConsoleTracer,
    MissionResult,
    ScriptedLLM,
    Team,
    ToolContext,
    ToolRegistry,
    build_team,
)
from agent_triad.llm import LLM, Step

MISSION = (
    "Stock is running low in the shop. Find every SKU that will sell out before a reorder could "
    "arrive, place the purchase orders needed to cover the supplier lead time plus 14 days of "
    "sales, and write the restock plan."
)

GRANTS = {
    "tracker": ["list_skus", "read_stock", "read_sales"],
    "predictor": ["forecast_demand"],
    "commander": ["list_skus", "read_supplier", "place_order", "write_plan"],
}

ORDER_CAP = 2_000.00  # dollars; a larger single order needs a human to sign it off
COVER_DAYS = 14  # how many days of sales an order should cover after it arrives
SAFETY_DAYS = 3  # reorder when cover is within this many days of the lead time


# --- 1. A simulated shop --------------------------------------------------------------------


def _sales(base: float, growth: float, days: int = 14) -> list[int]:
    """Daily units sold, with a trend and a small deterministic wobble."""
    return [round(base + growth * d + (d * 7) % 3 - 1) for d in range(days)]


@dataclass
class Shop:
    """The outside world for this mission: stock, sales, suppliers, and what was ordered."""

    out_dir: Path
    feed_timeouts: int = 1  # the sales feed fails this many times before it works
    orders: list[dict[str, Any]] = field(default_factory=list)
    catalog: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "cap-olive": {"on_hand": 15, "lead_days": 14, "pack": 20, "unit_cost": 9.00},
            "mug-blue": {"on_hand": 40, "lead_days": 7, "pack": 24, "unit_cost": 4.50},
            "tee-black": {"on_hand": 300, "lead_days": 10, "pack": 12, "unit_cost": 7.00},
            "tote-canvas": {"on_hand": 25, "lead_days": 10, "pack": 10, "unit_cost": 12.00},
        }
    )
    sales: dict[str, list[int]] = field(
        default_factory=lambda: {
            "cap-olive": _sales(11, 0.15),
            "mug-blue": _sales(8, 0.25),
            "tee-black": _sales(6, 0.0),
            "tote-canvas": _sales(5, 0.05),
        }
    )

    def item(self, sku: str) -> dict[str, Any]:
        if sku not in self.catalog:
            raise ValueError(f"Unknown SKU {sku!r}. Known SKUs: {', '.join(sorted(self.catalog))}.")
        return self.catalog[sku]

    def approve(self, agent: str, tool: str, args: dict[str, Any]) -> bool:
        """The approval policy: any single order above the cap is refused."""
        if tool == "place_order":
            return bool(args["units"] * self.item(args["sku"])["unit_cost"] <= ORDER_CAP)
        return True


# --- 2. The shared toolbox, bound to one shop -------------------------------------------------


def build_toolbox(shop: Shop) -> ToolRegistry:
    toolbox = ToolRegistry()

    @toolbox.register
    def list_skus() -> list[str]:
        """List every SKU the shop sells."""
        return sorted(shop.catalog)

    @toolbox.register
    def read_stock(sku: str, *, ctx: ToolContext) -> dict[str, Any]:
        """Read the units on hand for a SKU and record the figure on the shared board.

        Args:
            sku: SKU code, as returned by list_skus.
        """
        key = f"obs/{sku}/on_hand"
        ctx.board.write(key, shop.item(sku)["on_hand"], author=ctx.agent)
        return {"sku": sku, "on_hand": shop.item(sku)["on_hand"], "board_key": key}

    @toolbox.register
    def read_sales(sku: str, days: int = 14, *, ctx: ToolContext) -> dict[str, Any]:
        """Read a SKU's recent daily unit sales and record the series on the shared board.

        The feed is occasionally slow. If it times out, the same call usually works on a retry.

        Args:
            sku: SKU code, as returned by list_skus.
            days: How many of the most recent days to read, up to 14.
        """
        shop.item(sku)
        if shop.feed_timeouts > 0:
            shop.feed_timeouts -= 1
            raise TimeoutError("The sales feed timed out. Try the same call again.")
        series = shop.sales[sku][-days:]
        key = f"obs/{sku}/daily_sales"
        ctx.board.write(key, series, author=ctx.agent)
        return {"sku": sku, "days": len(series), "units_sold": sum(series), "board_key": key}

    @toolbox.register
    def forecast_demand(sku: str, *, ctx: ToolContext) -> dict[str, Any]:
        """Forecast a SKU's daily demand from the sales and stock recorded on the board.

        Uses an exponentially weighted average, so recent days count more. Saves the forecast
        to the board under "forecast/<sku>" and returns it. days_of_cover is how long the
        stock on hand lasts at the forecast rate. confidence is high when daily sales are
        steady and low when they swing.

        Args:
            sku: SKU code. Its stock and sales must already be on the board under "obs/".
        """
        series = ctx.board.read(f"obs/{sku}/daily_sales")
        on_hand = ctx.board.read(f"obs/{sku}/on_hand")
        rate = float(series[0])
        for units in series[1:]:
            rate = 0.3 * units + 0.7 * rate
        swing = statistics.pstdev(series) / statistics.fmean(series)
        forecast = {
            "sku": sku,
            "on_hand": on_hand,
            "daily_rate": round(rate, 2),
            "days_of_cover": round(on_hand / rate, 1),
            "confidence": "high" if swing < 0.15 else "medium" if swing < 0.35 else "low",
        }
        ctx.board.write(f"forecast/{sku}", forecast, author=ctx.agent)
        return {"board_key": f"forecast/{sku}", **forecast}

    @toolbox.register
    def read_supplier(sku: str) -> dict[str, Any]:
        """Look up a SKU's supplier terms: lead time in days, pack size and unit cost in dollars.

        Args:
            sku: SKU code, as returned by list_skus.
        """
        item = shop.item(sku)
        return {"sku": sku, **{k: item[k] for k in ("lead_days", "pack", "unit_cost")}}

    @toolbox.register(side_effect=True)
    def place_order(sku: str, units: int, reason: str, *, ctx: ToolContext) -> dict[str, Any]:
        """Place a purchase order with the supplier. In this demo the order is only recorded.

        Units must be a whole number of packs. A single order above $2,000 needs human
        sign-off and is blocked by the approval policy; order what fits and flag the rest.

        Args:
            sku: SKU to reorder.
            units: Units to order, a multiple of the SKU's pack size.
            reason: One sentence on why, for the audit trail.
        """
        item = shop.item(sku)
        if units <= 0 or units % item["pack"]:
            raise ValueError(
                f"units must be a positive multiple of the pack size ({item['pack']})."
            )
        order = {
            "sku": sku,
            "units": units,
            "cost": round(units * item["unit_cost"], 2),
            "arrives_in_days": item["lead_days"],
            "reason": reason,
        }
        shop.orders.append(order)
        ctx.board.write(f"orders/{sku}", order, author=ctx.agent)
        return order

    @toolbox.register(side_effect=True)
    def write_plan(markdown: str) -> dict[str, Any]:
        """Save the restock plan as a Markdown document for the shop's owner.

        Args:
            markdown: The full document, in Markdown.
        """
        shop.out_dir.mkdir(parents=True, exist_ok=True)
        path = shop.out_dir / "restock_plan.md"
        path.write_text(markdown, encoding="utf-8")
        return {"saved_to": str(path), "characters": len(markdown)}

    return toolbox


def make_team(llm: LLM | Mapping[str, LLM], shop: Shop, **options: Any) -> Team:
    return build_team(llm, build_toolbox(shop), GRANTS, approve=shop.approve, **options)


# --- 3. Offline stand-ins for the models ------------------------------------------------------
# Each script plays one agent's model. With --live they are not used and real models decide.

Turns = Generator[Step, list[Any], None]


def tracker_script(task: str) -> Turns:
    (skus,) = yield [("list_skus", {})]
    yield [("read_stock", {"sku": sku}) for sku in skus]
    sales = yield [("read_sales", {"sku": sku}) for sku in skus]
    timed_out = [sku for sku, result in zip(skus, sales, strict=True) if isinstance(result, str)]
    if timed_out:  # a failed call comes back as its error text, so try those again
        yield [("read_sales", {"sku": sku}) for sku in timed_out]
    note = f" The sales feed timed out for {', '.join(timed_out)}; a retry worked." * bool(
        timed_out
    )
    yield f"Recorded stock on hand and 14 days of sales for {len(skus)} SKUs under obs/.{note}"


def predictor_script(task: str) -> Turns:
    (keys,) = yield [("board_keys", {"prefix": "obs/"})]
    if not keys:  # nothing has been observed yet, so ask the Tracker instead of guessing
        request = "Record the stock on hand and the last 14 days of sales for every SKU."
        yield [("ask_agent", {"agent": "tracker", "request": request})]
        (keys,) = yield [("board_keys", {"prefix": "obs/"})]
    skus = sorted({key.split("/")[1] for key in keys})
    forecasts = yield [("forecast_demand", {"sku": sku}) for sku in skus]
    yield "Demand forecasts, saved under forecast/: " + "; ".join(
        f"{f['sku']} sells {f['daily_rate']}/day, {f['days_of_cover']} days of cover "
        f"({f['confidence']} confidence)"
        for f in forecasts
    )


def commander_script(task: str) -> Turns:
    request = "Forecast daily demand and days of cover for every SKU and save the forecasts."
    yield [("ask_agent", {"agent": "predictor", "request": request})]
    (keys,) = yield [("board_keys", {"prefix": "forecast/"})]
    forecasts = yield [("board_read", {"key": key}) for key in keys]
    suppliers = yield [("read_supplier", {"sku": f["sku"]}) for f in forecasts]

    rows = []
    for f, s in zip(forecasts, suppliers, strict=True):
        at_risk = f["days_of_cover"] <= s["lead_days"] + SAFETY_DAYS
        needed = f["daily_rate"] * (s["lead_days"] + COVER_DAYS) - f["on_hand"]
        wanted = math.ceil(needed / s["pack"]) * s["pack"] if at_risk else 0
        rows.append({**f, **s, "wanted": wanted, "ordered": 0, "note": "enough cover"})

    to_order = [row for row in rows if row["wanted"]]
    results = []
    if to_order:
        results = yield [
            (
                "place_order",
                {
                    "sku": row["sku"],
                    "units": row["wanted"],
                    "reason": f"{row['days_of_cover']} days of cover against a "
                    f"{row['lead_days']}-day lead time.",
                },
            )
            for row in to_order
        ]
    blocked = []
    for row, result in zip(to_order, results, strict=True):
        if isinstance(result, str):  # refused by the approval policy
            blocked.append(row)
        else:
            row["ordered"], row["note"] = row["wanted"], "ordered in full"

    if blocked:  # order the most the cap allows and leave the rest for a human
        for row in blocked:
            packs_under_cap = int(ORDER_CAP // (row["unit_cost"] * row["pack"]))
            row["ordered"] = packs_under_cap * row["pack"]
            row["note"] = (
                f"capped at ${ORDER_CAP:,.0f}; {row['wanted'] - row['ordered']} units need sign-off"
            )
        yield [
            (
                "place_order",
                {
                    "sku": row["sku"],
                    "units": row["ordered"],
                    "reason": f"Largest order under the ${ORDER_CAP:,.0f} cap; the full need is "
                    f"{row['wanted']} units.",
                },
            )
            for row in blocked
        ]

    yield [("write_plan", {"markdown": render_plan(rows)})]

    ordered = [row for row in rows if row["ordered"]]
    spend = sum(row["ordered"] * row["unit_cost"] for row in ordered)
    cover = "; ".join(f"{r['sku']} has {r['days_of_cover']} days of cover" for r in rows)
    at_risk = ", ".join(r["sku"] for r in to_order)
    placed = "; ".join(f"{r['ordered']} x {r['sku']}" for r in ordered)
    short = "; ".join(f"{r['sku']} is {r['wanted'] - r['ordered']} units short" for r in blocked)
    yield "\n".join(
        [
            f"Situation: {cover}.",
            f"Forecast: {at_risk} sell out before a reorder could arrive."
            if to_order
            else "Forecast: no SKU sells out before a reorder could arrive.",
            f"Decision: reorder those {len(to_order)} to cover lead time plus {COVER_DAYS} days; "
            "leave the rest alone."
            if to_order
            else "Decision: order nothing.",
            f"Actions taken: {placed} (${spend:,.2f} in total, simulated). "
            "Plan saved to restock_plan.md."
            if ordered
            else "Actions taken: no orders. Plan saved to restock_plan.md.",
            f"Open risks: {short} until someone signs off the larger order."
            if blocked
            else "Open risks: none.",
        ]
    )


def render_plan(rows: list[dict[str, Any]]) -> str:
    """The deliverable: a restock plan the shop's owner can read in a minute."""
    lines = [
        "# Restock plan",
        "",
        f"Orders cover each supplier's lead time plus {COVER_DAYS} days of forecast sales. "
        f"A single order above ${ORDER_CAP:,.0f} needs sign-off.",
        "",
        "| SKU | On hand | Sells per day | Days of cover | Lead time | Ordered | Cost | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        cost = f"${r['ordered'] * r['unit_cost']:,.2f}" if r["ordered"] else "-"
        lines.append(
            f"| {r['sku']} | {r['on_hand']} | {r['daily_rate']} | {r['days_of_cover']} | "
            f"{r['lead_days']} days | {r['ordered'] or '-'} | {cost} | {r['note']} |"
        )
    short = [r for r in rows if r["wanted"] > r["ordered"]]
    if short:
        lines += ["", "## Needs sign-off", ""]
        lines += [
            f"- **{r['sku']}**: {r['wanted'] - r['ordered']} more units "
            f"(${(r['wanted'] - r['ordered']) * r['unit_cost']:,.2f}) to reach full cover."
            for r in short
        ]
    return "\n".join(lines) + "\n"


SCRIPTS = {"tracker": tracker_script, "predictor": predictor_script, "commander": commander_script}


# --- 4. Run the mission -----------------------------------------------------------------------


def main(argv: list[str] | None = None) -> MissionResult:
    parser = argparse.ArgumentParser(description="Run the Restock Planner mission.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="use real models via the Anthropic API")
    mode.add_argument(
        "--mock-api", action="store_true", help="use the real SDK client against a local mock API"
    )
    parser.add_argument("--out", type=Path, default=Path("out"), help="folder for the plan")
    args = parser.parse_args(argv)
    shop = Shop(out_dir=args.out)

    if args.live:
        result = make_team(AnthropicLLM(), shop, on_event=ConsoleTracer()).run(MISSION)
    elif args.mock_api:
        from agent_triad.testing import MockMessagesAPI

        with MockMessagesAPI(SCRIPTS) as api:
            result = make_team(api.llms(), shop, on_event=ConsoleTracer()).run(MISSION)
            print(f"\nMock API: {len(api.requests)} requests, {len(api.rejected)} rejected")
    else:
        scripted = {role: ScriptedLLM(script) for role, script in SCRIPTS.items()}
        result = make_team(scripted, shop, on_event=ConsoleTracer()).run(MISSION)

    print(f"\n=== Final report ({result.status}) ===\n{result.report}")
    print(f"\nPlan: {shop.out_dir / 'restock_plan.md'}")
    if result.usage.input_tokens:
        usage = result.usage
        print(
            f"Tokens: {usage.input_tokens:,} in ({usage.cache_read_tokens:,} from cache), "
            f"{usage.output_tokens:,} out"
        )
    return result


if __name__ == "__main__":
    main()
