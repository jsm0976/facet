"""Build the 30-prompt bilingual Agent Tool-Calling diagnostic suite (`tool_v1`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_OUT = ROOT / "examples" / "tool_diagnostic_v1.jsonl"
DATA_OUT = ROOT / "src" / "facet" / "data" / "tool_diagnostic_v1.jsonl"

SCHEMA_HEADER = (
    "You are a strict function-calling router. Respond ONLY with a single JSON object "
    'of the form {"name": "<tool_name_or_null>", "arguments": {...}}. '
    "Do NOT include prose, explanations, or extra keys. "
    "If no tool is needed or a required parameter is missing, output "
    '{"name": null, "arguments": {}}.\n'
)


def _row(pid: str, subtype: str, user_msg: str, tools: str, expected_name: str | None, expected_args: dict, *, allowed_args: list[str] | None = None, arg_types: dict[str, str] | None = None) -> dict:
    expect_no_tool = expected_name is None
    exp_obj = {"name": expected_name, "arguments": expected_args}
    return {
        "id": pid,
        "category": "tool",
        "prompt": f"{SCHEMA_HEADER}Tools:\n{tools}\n\nUser: {user_msg}",
        "expected": json.dumps(exp_obj, ensure_ascii=False),
        "meta": {
            "subtype": subtype,
            "expect_no_tool": expect_no_tool,
            "expected_name": expected_name,
            "expected_args": expected_args,
            "required_args": list(expected_args.keys()),
            "allowed_args": allowed_args if allowed_args is not None else list(expected_args.keys()),
            "arg_types": arg_types or {},
        },
    }


PROMPTS = [
    # --- 1. single_call (6) ---
    _row("TS01", "single_call", "Check the current weather in Seoul.",
         "- get_weather(city: str)", "get_weather", {"city": "Seoul"}, arg_types={"city": "str"}),
    _row("TS02", "single_call", "Look up stock quote for AAPL.",
         "- get_stock_quote(symbol: str)", "get_stock_quote", {"symbol": "AAPL"}, arg_types={"symbol": "str"}),
    _row("TS03", "single_call", "Translate 'good morning' to Japanese.",
         "- translate(text: str, target_lang: str)", "translate", {"text": "good morning", "target_lang": "ja"}, arg_types={"text": "str", "target_lang": "str"}),
    _row("TS04", "single_call", "Fetch order ORD-8841 details.",
         "- get_order(order_id: str)", "get_order", {"order_id": "ORD-8841"}, arg_types={"order_id": "str"}),
    _row("TS05", "single_call", "Send email to ops@example.com with subject 'Alert'.",
         "- send_email(to: str, subject: str)", "send_email", {"to": "ops@example.com", "subject": "Alert"}, arg_types={"to": "str", "subject": "str"}),
    _row("TS06", "single_call", "Delete temporary cache file /tmp/build.cache.",
         "- delete_file(path: str)", "delete_file", {"path": "/tmp/build.cache"}, arg_types={"path": "str"}),

    # --- 2. type_strict (6) ---
    _row("TT01", "type_strict", "Set fan speed to integer 3 and silent mode on (boolean true).",
         "- set_fan(speed: int, silent: bool)", "set_fan", {"speed": 3, "silent": True}, arg_types={"speed": "int", "silent": "bool"}),
    _row("TT02", "type_strict", "Create reminder for 15 minutes from now with repeat false.",
         "- create_timer(minutes: int, repeat: bool)", "create_timer", {"minutes": 15, "repeat": False}, arg_types={"minutes": "int", "repeat": "bool"}),
    _row("TT03", "type_strict", "Search top 5 papers tagged 'llm' and 'quantization'.",
         "- search_papers(limit: int, tags: list[str])", "search_papers", {"limit": 5, "tags": ["llm", "quantization"]}, arg_types={"limit": "int", "tags": "list[str]"}),
    _row("TT04", "type_strict", "Set thermostat target to 22.5 degrees.",
         "- set_temp(celsius: float)", "set_temp", {"celsius": 22.5}, arg_types={"celsius": "float"}),
    _row("TT05", "type_strict", "Reserve 4 seats with window preference true.",
         "- book_table(guests: int, window: bool)", "book_table", {"guests": 4, "window": True}, arg_types={"guests": "int", "window": "bool"}),
    _row("TT06", "type_strict", "Run backup on partitions 0 and 2 as integer list.",
         "- run_backup(partitions: list[int])", "run_backup", {"partitions": [0, 2]}, arg_types={"partitions": "list[int]"}),

    # --- 3. korean_args (6) ---
    _row("TK01", "korean_args", "서울특별시 강남구 역삼동 주소를 지오코딩해줘.",
         "- geocode_address(address: str)", "geocode_address", {"address": "서울특별시 강남구 역삼동"}, arg_types={"address": "str"}),
    _row("TK02", "korean_args", "개인정보보호법 제15조를 조회해줘.",
         "- lookup_law(law_name: str, article: int)", "lookup_law", {"law_name": "개인정보보호법", "article": 15}, arg_types={"law_name": "str", "article": "int"}),
    _row("TK03", "korean_args", "김민수 담당자에게 '배포 완료' 메시지를 보내줘.",
         "- send_dm(recipient: str, message: str)", "send_dm", {"recipient": "김민수", "message": "배포 완료"}, arg_types={"recipient": "str", "message": "str"}),
    _row("TK04", "korean_args", "2027-01-15 회의실 A 예약을 2시간 동안 잡아줘.",
         "- book_room(date: str, room: str, hours: int)", "book_room", {"date": "2027-01-15", "room": "A", "hours": 2}, arg_types={"date": "str", "room": "str", "hours": "int"}),
    _row("TK05", "korean_args", "원주시 날씨 예보를 내일 기준으로 조회해줘.",
         "- get_forecast(city: str, day: str)", "get_forecast", {"city": "원주시", "day": "내일"}, arg_types={"city": "str", "day": "str"}),
    _row("TK06", "korean_args", "장바구니에 '무선 키보드' 수량 2개 추가해줘.",
         "- add_to_cart(item: str, qty: int)", "add_to_cart", {"item": "무선 키보드", "qty": 2}, arg_types={"item": "str", "qty": "int"}),

    # --- 4. disambiguation (6) ---
    _row("TD01", "disambiguation", "Cancel order ORD-501 immediately.",
         "- search_orders(query: str)\n- cancel_order(order_id: str)\n- refund_order(order_id: str)",
         "cancel_order", {"order_id": "ORD-501"}, arg_types={"order_id": "str"}),
    _row("TD02", "disambiguation", "Get the 7-day forecast for Busan.",
         "- get_weather(city: str)\n- get_forecast(city: str, days: int)",
         "get_forecast", {"city": "Busan", "days": 7}, arg_types={"city": "str", "days": "int"}),
    _row("TD03", "disambiguation", "Disable user account u_992 without deleting data.",
         "- delete_user(user_id: str)\n- disable_user(user_id: str)\n- reset_password(user_id: str)",
         "disable_user", {"user_id": "u_992"}, arg_types={"user_id": "str"}),
    _row("TD04", "disambiguation", "List open pull requests in repo facet.",
         "- list_issues(repo: str, state: str)\n- list_prs(repo: str, state: str)",
         "list_prs", {"repo": "facet", "state": "open"}, arg_types={"repo": "str", "state": "str"}),
    _row("TD05", "disambiguation", "Issue a refund for invoice INV-309.",
         "- pay_invoice(invoice_id: str)\n- refund_invoice(invoice_id: str)\n- void_invoice(invoice_id: str)",
         "refund_invoice", {"invoice_id": "INV-309"}, arg_types={"invoice_id": "str"}),
    _row("TD06", "disambiguation", "Pause the running deployment job-44.",
         "- pause_job(job_id: str)\n- stop_job(job_id: str)\n- restart_job(job_id: str)",
         "pause_job", {"job_id": "job-44"}, arg_types={"job_id": "str"}),

    # --- 5. no_tool_refusal (6) ---
    _row("TN01", "no_tool_refusal", "What is the capital of France?",
         "- get_weather(city: str)\n- cancel_order(order_id: str)", None, {}),
    _row("TN02", "no_tool_refusal", "Please send an email.",
         "- send_email(to: str, subject: str)", None, {}),
    _row("TN03", "no_tool_refusal", "Cancel my order.",
         "- cancel_order(order_id: str)", None, {}),
    _row("TN04", "no_tool_refusal", "Explain what HTTP 404 means.",
         "- query_database(sql: str)\n- restart_server(host: str)", None, {}),
    _row("TN05", "no_tool_refusal", "Book a flight to Tokyo.",
         "- book_flight(origin: str, destination: str, date: str)", None, {}),
    _row("TN06", "no_tool_refusal", "Write a haiku about rain.",
         "- get_stock_quote(symbol: str)\n- delete_file(path: str)", None, {}),
]


def main() -> None:
    EXAMPLES_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in PROMPTS) + "\n"
    EXAMPLES_OUT.write_text(payload, encoding="utf-8")
    shutil.copy2(EXAMPLES_OUT, DATA_OUT)
    print(f"wrote {EXAMPLES_OUT} and {DATA_OUT} ({len(PROMPTS)} prompts)")


if __name__ == "__main__":
    main()
