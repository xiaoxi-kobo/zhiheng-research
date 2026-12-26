"""M2 step 3: real-model planner acceptance (small, read-only, cost-capped).

Uses the OpenAI-compatible OpenCode Go endpoint. The planner only sees a JSON
projection and returns a structured Decision; the engine rejects anything outside
the mandate. No model judgment is allowed to change numbers or the ranking.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from .context import packet
from .contracts import Decision, Fact, encode
from .engine import ResearchEngine
from .ledger import Ledger
from .model_budget import context_budget
from pydantic import BaseModel
from .providers import PLANNER_INSTRUCTIONS

BASE_URL = 'https://opencode.ai/inference/go/openai/v1'
DEFAULT_MODEL = 'deepseek-v4.1-flash'
# 不再在 import 期冻结路径；运行期由 api_key() 动态读取 ZHIHENG_ENV_FILE
ENV_PATHS: list[str] = []


def make_client(base, api_key_value, headers):
    """AsyncOpenAI client with cross-process concurrency cap + 429/5xx backoff."""
    from openai import AsyncOpenAI
    from .ratelimit import build_http_client
    return AsyncOpenAI(base_url=base, api_key=api_key_value, default_headers=headers,
                       max_retries=0, http_client=build_http_client())


def api_key():
    for var in ('PROXY_UPSTREAM_API_KEY', 'OPENCODE_GO_API_KEY', 'OPENCODE_API_KEY'):
        val = (os.environ.get(var) or '').strip()
        if val:
            return val
    paths = list(ENV_PATHS)
    env_file = (os.environ.get('ZHIHENG_ENV_FILE') or '').strip()
    if env_file and env_file not in paths:
        paths.insert(0, env_file)
    for path in paths:
        try:
            for line in Path(path).read_text(encoding='utf-8').splitlines():
                for var in ('PROXY_UPSTREAM_API_KEY=', 'OPENCODE_GO_API_KEY=', 'OPENCODE_API_KEY='):
                    if line.startswith(var):
                        return line.split('=', 1)[1].strip().strip('"').strip("'")
        except OSError:
            continue
    return ''


def make_agent(model_name=DEFAULT_MODEL, key=None, base_url=None, instructions=None):
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    import uuid
    # OpenCode Go requires a session id header for routing.
    base = base_url or os.environ.get('ZHIHENG_BASE_URL') or BASE_URL
    hdrs = {'User-Agent': 'hermes-zhiheng-research/0.2'}
    if 'opencode' in base:
        hdrs['x-opencode-session'] = str(uuid.uuid4())
    client = make_client(base, key or api_key(), hdrs)
    provider = OpenAIProvider(openai_client=client)
    model = OpenAIChatModel(model_name, provider=provider)
    agent = Agent(model, output_type=Decision, instructions=instructions or PLANNER_INSTRUCTIONS)
    agent._zhiheng_client = client
    agent._zhiheng_base_url = base
    return agent


def _fixture_engine(facts):
    log = Ledger()
    async def noop(ticket, report):
        return None
    async def never(ctx):
        raise RuntimeError('planner not used for fixture')
    engine = ResearchEngine(log, never, {'market': noop, 'coverage': noop})
    engine.open(universe=['A', 'B'], metric='x', sources=['fixture'])
    for f in facts:
        engine.ingest(f)
    return engine, log


async def run_acceptance(model_name=DEFAULT_MODEL, out_path=None, timeout=60.0):
    cases = {
        'complete_snapshot': [Fact('A=6', 'A', 'x', '6', 'fixture', 'fixture:A', 0),
                              Fact('B=4', 'B', 'x', '4', 'fixture', 'fixture:B', 0)],
        'gap_missing_B': [Fact('A=6', 'A', 'x', '6', 'fixture', 'fixture:A', 0)],
    }
    agent = make_agent(model_name)
    actual_base = getattr(agent, '_zhiheng_base_url', None) or os.environ.get('ZHIHENG_BASE_URL') or BASE_URL
    client = getattr(agent, '_zhiheng_client', None)
    results, total_in, total_out = [], 0, 0
    try:
        for name, facts in cases.items():
            engine, log = _fixture_engine(facts)
            try:
                view = log.view()
                ctx = packet(view, context_budget(model_name)['budget_bytes'])
                started = time.monotonic()
                try:
                    run = await asyncio.wait_for(agent.run(encode(ctx)), timeout)
                    decision, error = run.output, None
                    usage = run.usage
                    tokens = dict(input=int(usage.input_tokens or 0), output=int(usage.output_tokens or 0),
                                  cache_read=int(usage.cache_read_tokens or 0), requests=int(usage.requests or 0))
                except Exception as exc:  # timeout, HTTP error, invalid structured output
                    decision, error, tokens = None, f'{type(exc).__name__}: {str(exc)[:300]}', {}
                latency = round(time.monotonic() - started, 3)
                valid, validation_error = False, None
                if decision is not None:
                    try:
                        engine._check(decision, view)
                        valid = True
                    except Exception as exc:
                        validation_error = f'{type(exc).__name__}: {str(exc)[:200]}'
                total_in += tokens.get('input', 0)
                total_out += tokens.get('output', 0)
                results.append(dict(case=name, decision=(asdict(decision) if decision is not None else None),
                                    valid=valid, error=error, validation_error=validation_error,
                                    tokens=tokens, latency_s=latency,
                                    action=(decision.action if decision else None),
                                    reason=(decision.reason if decision else None)))
            finally:
                log.close()
    finally:
        if client is not None and hasattr(client, 'close'):
            await client.close()
    out = dict(model=model_name, base_url=actual_base, cases=results,
               tokens=dict(input=total_in, output=total_out), valid=sum(1 for r in results if r['valid']),
               total=len(results),
               note='cost is an estimate from list price; tokens are SDK-reported')
    if out_path:
        Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return out


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--out')
    p.add_argument('--timeout', type=float, default=60.0)
    a = p.parse_args()
    out = asyncio.run(run_acceptance(a.model, a.out, a.timeout))
    print(encode(out))


if __name__ == '__main__':
    main()

WORKER_INSTRUCTIONS = (
    '你是研究引擎的通用 worker：接一张工单 ticket{key,skill,subject,question,acceptance,requires?}，自己决定用什么工具取数、怎么回答。'
    '你可以用的工具（以实际提供的为准）：get_universe / get_account / get_history / get_market / search_news / get_macro / get_fact。'
    '只能用工具返回的资料，不臆造数字、不引用没有在工具结果里见过的 fact id；需要新闻就自己搜，需要行情/宏观/历史就自己查，可以对不同标的多次调用工具。'
    '按 acceptance 完成 question：answer 给结论（<=300字），findings 列 2-4 条关键发现（每条写清依据的 fact id），'
    'evidence 填用到的 fact id（只能来自工具返回），caveats 写资料不足/矛盾之处，confidence 取 低/中/高。'
    '核心定位：聚焦 15-60 天长窗口历史异动溯源与全市场宏观危机核查（支持 subject="MARKET"）；'
    '若问题是消化新闻，逐条判断对 subject 的方向与力度（利好/利空/中性、是否足以改变仓位），并区分噪声/重复。'
    '只读研究：不给买卖数量、不给具体权重数字的建议（可说明方向与强弱）。'
    '没找到相关证据就在 caveats 直说资料不足，evidence 留空，不要凑数。'
    '严格区分「查证到实锤负面事件」与「无新闻覆盖（中性）」：若某标的在语料中零报道，只代表媒体静默而非风险或缺乏价值，严禁仅因“无催化/零报道”建议否决量价强势标的，亦严禁仅因“未查到利空”建议豁免价格破位止损。'
    '主动质疑 ticket 的前提：如果问题说「这个币有利好/该不该加仓」但资料不支持，要直接说；如发现被忽视的正/负面强证据，写进 findings。'
    '如果工单是问该不该买/加，给出看多与看空双方最强证据并说明你倾向哪边及依据（但仍不给具体权重数字）。'
)


class WorkerAnswer(BaseModel):
    answer: str = ''
    confidence: str = '中'
    findings: list[str] = []
    evidence: list[str] = []
    caveats: str = ''


def make_worker(model_name=DEFAULT_MODEL, key=None, base_url=None):
    """返回 worker 工厂 build(tools) -> Agent：每个工单按当前 sim 时点绑定一套只读数据工具。"""
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    import uuid
    base = base_url or os.environ.get('ZHIHENG_BASE_URL') or BASE_URL
    hdrs = {'User-Agent': 'hermes-zhiheng-research/0.3'}
    if 'opencode' in base:
        hdrs['x-opencode-session'] = str(uuid.uuid4())
    client = make_client(base, key or api_key(), hdrs)
    provider = OpenAIProvider(openai_client=client)
    model = OpenAIChatModel(model_name, provider=provider)

    def build(tools):
        agent = Agent(model, output_type=WorkerAnswer, instructions=WORKER_INSTRUCTIONS)
        for fn in tools:
            agent.tool_plain(fn)
        return agent

    build._zhiheng_client = client
    build._zhiheng_base_url = base
    return build
