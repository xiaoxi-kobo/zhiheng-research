"""跑一轮楚门的股市回测（AI planner + 干预 + 匿名化），日志落 runs/truman_<tag>_<ts>_<pid>/。

用法: python scripts/run_truman.py --days 60 --model deepseek-v4.1-flash --out-tag round1 \
        [--scenario datasets/round1/scenario.json] [--start 2025-06-04]
"""
import argparse, asyncio, importlib.util, json, os, re, sys, uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from zhiheng.simworld import load_closes, build_world, run_world
from zhiheng.llm import make_agent, make_worker
from zhiheng.contracts import Decision
from zhiheng.providers import PLANNER_INSTRUCTIONS, load_prompt
from zhiheng.strategy import MARKET_PROFILES, QuantCoreStrategy, StrategyOverlay, resolve_profile


def _resolve_input_path(raw: str | None) -> Path | None:
    """统一解析输入文件路径（优先绝对/CWD，再查 ROOT 下），显式传入但不存在时报错而非静默丢弃。"""
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    rp = ROOT / p
    if rp.exists():
        return rp
    raise SystemExit(f'找不到指定文件: {raw}（已检查 {p.resolve()} 与 {rp.resolve()}）')


def _load_sibling_module(name: str):
    """按脚本同目录绝对路径加载辅助模块，避免非 scripts/ 为 sys.path[0] 时导入失败。"""
    path = SCRIPTS_DIR / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--model', default='deepseek-v4.1-flash')
    ap.add_argument('--base-url', default=None)
    ap.add_argument('--scenario', default=None, help='场景 JSON 路径（不传则运行无干预历史世界）')
    ap.add_argument('--out-tag', default='round1')
    ap.add_argument('--start', default='2025-06-04')
    ap.add_argument('--days-start', type=int, default=0)
    ap.add_argument('--budget', type=int, default=400_000)
    ap.add_argument('--no-worker', action='store_true', help='disable the generic disclosure worker')
    ap.add_argument('--prompt', default=None, help='zhiheng/prompts/<name>.txt name')
    ap.add_argument('--review-every', type=int, default=0, help='only decide every N days; other days auto wait (0=off)')
    ap.add_argument('--init-cash', type=float, default=1000.0)
    ap.add_argument('--strict-anon', action='store_true', help='强隔离匿名模式：使用虚拟相对日期并归一化价格/成交额')
    ap.add_argument('--weight-mode', choices=['free', 'equal', 'anchored_equal', 'anchored_inv_vol'], default='free',
                    help='配重约束模式：free=原始权重，equal=等权，anchored_*=有界锚定配重')
    ap.add_argument('--weight-band', type=float, default=0.35, help='anchored 模式相对锚点的最大允许偏离比例')
    ap.add_argument('--no-trade-zone', action='store_true', help='开启无交易死区（微小漂移自动 wait）')
    ap.add_argument('--quant-proposal', action='store_true', help='向 AI 上下文注入纯量化参考提案与持仓论点台账')
    ap.add_argument('--max-names', type=int, default=None, help='可选：限制 AI 组合最大持仓标的数量')
    ap.add_argument('--sanitize-evidence', action='store_true',
                    help='可选（默认关闭）：仅过滤已过期 evidence ID，绝不截断文本或伪造字段')
    ap.add_argument('--profile', choices=sorted(MARKET_PROFILES), default='crypto_24x7',
                    help='显式市场配置档位（默认 crypto_24x7；股/商可用 equity_5x24）')
    ap.add_argument('--target-vol', type=float, default=None,
                    help='可选：覆盖市场档位默认组合年化波动率上限（%%），传 0 关闭')
    ap.add_argument('--hard-risk', action='store_true',
                    help='可选：开启代码层硬风控（拦截停牌/死币/硬止损、总仓上限与量化外事件预算上限）')
    ap.add_argument('--event-alpha-cap', type=float, default=0.10,
                    help='开启 --hard-risk 时，允许量化名单外高置信事件提前建仓的总权重上限（默认 0.10）')
    ap.add_argument('--macro-lag-days', type=int, default=0, help='宏观事实延后可见天数（默认 0=旧口径；防前视可显式传 1）')
    ap.add_argument('--gnews-lag-days', type=int, default=0, help='Google News 事实延后可见天数（默认 0=旧口径；防前视可显式传 1）')
    a = ap.parse_args()

    prof = resolve_profile(a.profile)
    tv_override = ... if a.target_vol is None else (None if a.target_vol <= 0 else float(a.target_vol))
    quant_core = QuantCoreStrategy(profile=prof, target_vol_pct=tv_override)

    uni = list(json.loads((ROOT / 'configs/binance-spot-7d.json').read_text(encoding='utf-8'))['universe'])
    closes = load_closes(uni)
    scen_path = _resolve_input_path(a.scenario)
    scen = json.loads(scen_path.read_text(encoding='utf-8')) if scen_path else {}
    start = int(datetime.strptime(a.start, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) // 86400
    start_day = start + a.days_start   # 实际起跑日，--review-every 的复核节奏以它为基准
    world, meta, closes, uni = build_world(closes, uni, scen, seed=11, strict_anon=a.strict_anon, start_day=start_day,
                                              macro_lag_days=a.macro_lag_days, gnews_lag_days=a.gnews_lag_days,
                                              periods_per_year=prof.periods_per_year, vol_floor_pct=prof.vol_floor_pct)
    effective_strict = bool(meta.get('strict_anon'))
    meta = dict(meta, macro_lag_days=a.macro_lag_days, gnews_lag_days=a.gnews_lag_days, profile=prof.name)
    if a.prompt == 'strategy_v2' and not a.quant_proposal:
        print('[run_truman] 警告: --prompt strategy_v2 依赖 quant_proposal/thesis_ledger 字段，建议同时开启 --quant-proposal',
              file=sys.stderr)
    instr = load_prompt(a.prompt) if a.prompt else PLANNER_INSTRUCTIONS
    agent = make_agent(a.model, base_url=a.base_url, instructions=instr)
    worker = None if a.no_worker else make_worker(a.model, base_url=a.base_url)

    async def raw_planner(ctx):
        # 严格禁止从 scenario 内部事件表（price_paths/fake_coins）提前唤醒或向 AI 剧透干预起点日
        if a.review_every and a.review_every > 1:
            tick = ctx.get('as_of') or 0
            day = tick // 24 - 1
            rel_idx = day if effective_strict else (day - start_day)
            if rel_idx % a.review_every != 0:
                return Decision('wait', f'非复核日（每 {a.review_every} 天复核一次），维持实际持仓不动')
        return (await agent.run(json.dumps(ctx, ensure_ascii=False, sort_keys=True))).output

    safe_tag = re.sub(r'[^A-Za-z0-9_.-]+', '_', a.out_tag or 'run').strip('._') or 'run'
    suffix = f'{datetime.now().strftime("%Y%m%d_%H%M%S")}_{os.getpid()}_{uuid.uuid4().hex[:4]}'
    ld = ROOT / 'runs' / f'truman_{safe_tag}_{suffix}'
    ld.mkdir(parents=True, exist_ok=True); (ld / 'prompt.txt').write_text(instr, encoding='utf-8')

    use_overlay = (
        (a.weight_mode != 'free') or a.no_trade_zone or a.quant_proposal
        or (a.max_names is not None) or a.sanitize_evidence or a.hard_risk
    )
    planner = (
        StrategyOverlay(
            raw_planner,
            quant_core=quant_core,
            inject_quant_proposal=a.quant_proposal,
            weight_mode=a.weight_mode,
            weight_band=a.weight_band,
            no_trade_zone=a.no_trade_zone,
            max_names=a.max_names,
            sanitize_evidence=a.sanitize_evidence,
            enforce_hard_risk=a.hard_risk,
            event_alpha_cap=a.event_alpha_cap,
            audit_path=(ld / 'overlay_audit.jsonl'),
        )
        if use_overlay else raw_planner
    )
    if use_overlay or a.strict_anon or a.profile != 'crypto_24x7':
        (ld / 'strategy_config.json').write_text(
            json.dumps(dict(prompt=a.prompt or 'default', profile=prof.name,
                            periods_per_year=prof.periods_per_year,
                            weight_mode=a.weight_mode, weight_band=a.weight_band,
                            no_trade_zone=a.no_trade_zone, quant_proposal=a.quant_proposal,
                            max_names=a.max_names, sanitize_evidence=a.sanitize_evidence,
                            enforce_hard_risk=a.hard_risk, event_alpha_cap=a.event_alpha_cap,
                            eff_entry_min=quant_core.eff_entry_min,
                            hold_z7d_floor=quant_core.hold_z7d_floor,
                            hold_z7d_trend_floor=quant_core.hold_z7d_trend_floor,
                            target_vol_pct=quant_core.target_vol_pct,
                            strict_anon_requested=bool(a.strict_anon),
                            strict_anon=effective_strict,
                            macro_lag_days=a.macro_lag_days,
                            gnews_lag_days=a.gnews_lag_days),
                       ensure_ascii=False, indent=1),
            encoding='utf-8',
        )
    out = asyncio.run(run_world(closes, start_day, a.days, scenario=scen, world=world,
                                planner=planner, timeout=420, log_dir=ld, budget=a.budget, worker=worker,
                                init_cash=a.init_cash))
    (ld / 'interventions.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')
    if isinstance(planner, StrategyOverlay) and planner.audit_log and not (ld / 'overlay_audit.jsonl').exists():
        (ld / 'overlay_audit.jsonl').write_text(
            ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in planner.audit_log),
            encoding='utf-8',
        )
    try:  # two ablations: fixed picks -> weight ability; equal weights -> selection ability (ledger-only)
        ablation_report = _load_sibling_module('ablation_report')
        rep = ablation_report.build_report(ld)
        (ld / 'ablation.json').write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
        out['ablation'] = dict(weight_diff=rep['weight_ability']['diff'],
                               selection_diff=rep['selection_ability']['diff'])
    except Exception as e:
        print('ablation skipped:', e)
    try:  # per-symbol audit: prev weight -> target -> cited facts -> rejudge_if
        decision_audit = _load_sibling_module('decision_audit')
        rows = decision_audit.audit(ld)
        (ld / 'decision_audit.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    except Exception as e:
        print('audit skipped:', e)
    print(json.dumps(dict(ld=str(ld), **out['summary'], **({'ablation': out['ablation']} if 'ablation' in out else {})),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
