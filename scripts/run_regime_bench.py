"""多市场体制 60 天离线基准评测（0 LLM 成本，严格防过拟合）。

在 6 个不同市场体制窗口（涵盖牛市主升、结构分化、震荡阴跌、急跌熊市以及既有 round1/round2）上，
用同一 simworld 执行口径（0.1% 手续费、次日收盘成交、零未来函数）横向对比：
  1. ew_hold              全池等权买入持有
  2. top7_daily           原 7 日动量前 7 等权满仓基线
  3. quant_core_equal     新通用量化底座（风险调整动量+效率+广度现金风控+持仓缓冲+死区+等权）
  4. quant_core_inv_vol   同上，采用有界逆波动率配重
  5. quant_core_no_regime 消融：关闭广度现金风控（验证体制仓位控制的独立贡献）

用法:
  python scripts/run_regime_bench.py [--days 60] [--out runs/regime_bench.json]
"""
from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from zhiheng.simworld import build_world, load_closes, run_world
from zhiheng.worlddata import WorldData
from zhiheng.contracts import Decision, Target
from zhiheng.strategy import QuantCoreStrategy

# 6 个互不重叠的跨体制 60 天窗口：含既有 round1/round2 与 4 个 2025-12 ~ 2026-11 严格样本外窗口
REGIMES = [
    dict(name='round1_bull_chop', start=20243, label='2025-06-04 (round1 偏多震荡)'),
    dict(name='round2_disp_bear', start=20376, label='2025-10-15 (round2 慢熊分化)'),
    dict(name='oos_chop_bear', start=20436, label='2025-12-14 (样本外 震荡阴跌，零重叠)'),
    dict(name='oos_dispersion', start=20538, label='2026-03-26 (样本外 结构分化)'),
    dict(name='oos_strong_bull', start=20658, label='2026-07-24 (样本外 强牛主升)'),
    dict(name='oos_crash_bear', start=20718, label='2026-09-22 (样本外 急跌熊市)'),
]


def make_ew_hold():
    done = {'built': False}

    async def planner(ctx):
        if done['built']:
            return Decision('wait', '等权买入持有：保持现仓不动')
        uni = list((ctx.get('mandate') or {}).get('universe') or [])
        if not uni:
            return Decision('wait', '无候选标的')
        # 向下取整避免 14 等分时 round(1/14, 6)*14 = 1.000006 > 1.0 被引擎拒收
        w = math.floor(1_000_000 / len(uni)) / 1_000_000
        done['built'] = True
        return Decision('publish', '等权建仓买入持有', target=[Target(s, w) for s in uni],
                        why_better='全池等权买入持有基线')

    return planner


def make_top7_daily():
    async def planner(ctx):
        latest = {}
        for e in ctx.get('evidence') or []:
            if e.get('metric') != 'ret7d_closed':
                continue
            try:
                v = float(e['value'])
            except Exception:
                continue
            s = e['subject']
            key = (int(e.get('available') or 0), str(e.get('id') or ''))
            if s not in latest or key > (latest[s][0], latest[s][1]):
                latest[s] = (key[0], key[1], v)
        ranked = [s for s, _ in sorted(((s, rec[2]) for s, rec in latest.items()), key=lambda kv: (-kv[1], kv[0]))][:7]
        if not ranked:
            return Decision('wait', '无候选')
        # 向下取整防 3/6 等除不尽币数总权超 1.0 被引擎拒收
        w = math.floor(1_000_000 / len(ranked)) / 1_000_000
        return Decision('publish', 'top7 满仓等权', target=[Target(s, w) for s in ranked],
                        why_better='7日动量前7等权满仓基线')

    return planner


def max_drawdown_pct(daily):
    peak, mdd = 0.0, 0.0
    for r in daily:
        eq = float(r['equity'])
        peak = max(peak, eq)
        if peak > 0:
            mdd = min(mdd, eq / peak - 1.0)
    return round(mdd * 100, 2)


def _is_pure_oos_window(w: int, days: int) -> bool:
    """判定 [w, w + days) 与固定 60 天的样本内 R1 [20243, 20303) / R2 [20376, 20436) 严格零重叠。"""
    return not ((w < 20243 + 60 and w + days > 20243) or (w < 20376 + 60 and w + days > 20376))


def _make_arm_planner(arm_name: str, *, profile: str = 'crypto_24x7'):
    if arm_name == 'ew_hold':
        return make_ew_hold()
    if arm_name == 'top7_daily':
        return make_top7_daily()
    if arm_name == 'quant_core_equal':
        return QuantCoreStrategy(profile=profile, weight_method='equal', use_regime_sizing=True, use_no_trade_zone=True)
    if arm_name == 'quant_core_inv_vol':
        return QuantCoreStrategy(profile=profile, weight_method='inv_vol', use_regime_sizing=True, use_no_trade_zone=True)
    if arm_name == 'quant_core_no_regime':
        return QuantCoreStrategy(profile=profile, weight_method='equal', use_regime_sizing=False, use_no_trade_zone=True)
    raise ValueError(f'unknown arm: {arm_name}')


def _run_gate_window(closes, world, start_day, days, arm_name, *, fee=0.001, profile='crypto_24x7'):
    """统一复用真实 simworld.run_world() 执行防过拟合门禁回放（零旁路口径漂移）。"""
    out = asyncio.run(run_world(
        closes, start_day, days, scenario={}, world=world,
        planner=_make_arm_planner(arm_name, profile=profile),
        timeout=60, log_dir=None, worker=None, fee=fee,
    ))
    summ = out['summary']
    mdd = max_drawdown_pct(out['daily'])
    return dict(total_pct=summ['total_pct'], sharpe=summ['sharpe'], mdd_pct=mdd, fills=summ['fills'])


_GATE_CTX: dict = {}


def _init_gate_worker(closes, qvol, uni):
    _GATE_CTX['closes'] = closes
    _GATE_CTX['world'] = WorldData(closes, uni, qvol=qvol)


def _eval_gate_task(task: tuple[str, int, int, float, str]):
    aname, start_day, days, fee_v, profile = task
    rec = _run_gate_window(_GATE_CTX['closes'], _GATE_CTX['world'], start_day, days, aname, fee=fee_v, profile=profile)
    return (aname, start_day, fee_v), rec


def _summarize_runs(recs):
    rets = [r['total_pct'] for r in recs]
    sharpes = [r['sharpe'] for r in recs if r.get('sharpe') is not None]
    mdds = [r['mdd_pct'] for r in recs]
    fills = [r['fills'] for r in recs]
    comp = 1.0
    for x in rets:
        comp *= (1.0 + x / 100.0)
    return dict(
        n_windows=len(recs),
        mean_ret_pct=round(st.mean(rets), 2) if rets else 0.0,
        compound_pct=round((comp - 1.0) * 100, 2),
        mean_sharpe=round(st.mean(sharpes), 2) if sharpes else None,
        mean_mdd_pct=round(st.mean(mdds), 2) if mdds else 0.0,
        worst_mdd_pct=min(mdds) if mdds else 0.0,
        pos_windows=f"{sum(1 for x in rets if x > 0)}/{len(rets)}",
        mean_fills=round(st.mean(fills), 1) if fills else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, default=60)
    ap.add_argument('--out', default='runs/regime_bench.json')
    ap.add_argument('--quick', action='store_true', help='仅跑 6 个标准体制切片，跳过 3 年全历史滚动与 2x 费率/平移压力门禁')
    ap.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 4), help='全历史门禁并行进程数（1=单进程）')
    ap.add_argument('--assert-gate', action='store_true', help='断言 quant_core_equal 在纯 OOS 1x/2x 费率下均优于基线，不达标返回非零退出码')
    a = ap.parse_args()

    uni0 = list(json.loads((ROOT / 'configs/binance-spot-7d.json').read_text(encoding='utf-8'))['universe'])
    closes_raw = load_closes(uni0)
    world, _, closes, uni = build_world({s: dict(v) for s, v in closes_raw.items()}, list(uni0), scenario={})
    # 纯量价基线不读新闻，使用无新闻 WorldData 避免每日打包千条文本（数值与完整 world 逐分一致）
    pure_world = WorldData(closes, uni, qvol=world.qvol)

    arms_factory = [
        ('ew_hold', make_ew_hold),
        ('top7_daily', make_top7_daily),
        ('quant_core_equal', lambda: QuantCoreStrategy(weight_method='equal', use_regime_sizing=True, use_no_trade_zone=True)),
        ('quant_core_inv_vol', lambda: QuantCoreStrategy(weight_method='inv_vol', use_regime_sizing=True, use_no_trade_zone=True)),
        ('quant_core_no_regime', lambda: QuantCoreStrategy(weight_method='equal', use_regime_sizing=False, use_no_trade_zone=True)),
    ]

    results = {}
    for reg in REGIMES:
        rname, start = reg['name'], reg['start']
        results[rname] = dict(label=reg['label'], start_day=start, arms={})
        print(f"\n=== {rname}: {reg['label']} ===", flush=True)
        for aname, factory in arms_factory:
            out = asyncio.run(run_world(closes, start, a.days, scenario={}, world=pure_world,
                                        planner=factory(), timeout=60, log_dir=None, worker=None))
            summ = out['summary']
            mdd = max_drawdown_pct(out['daily'])
            calmar = round(summ['total_pct'] / abs(mdd), 2) if mdd < -1e-6 else None
            avg_cash = round(st.mean(100.0 * r['cash'] / r['equity'] for r in out['daily'] if r['equity'] > 0), 1)
            rec = dict(total_pct=summ['total_pct'], sharpe=summ['sharpe'], mdd_pct=mdd,
                       calmar=calmar, fills=summ['fills'], avg_cash_pct=avg_cash)
            results[rname]['arms'][aname] = rec
            print(f"  {aname:22s} | ret={rec['total_pct']:+6.2f}% | sharpe={str(rec['sharpe']):>5s} | "
                  f"mdd={rec['mdd_pct']:+6.2f}% | calmar={str(rec['calmar']):>5s} | "
                  f"fills={rec['fills']:3d} | cash={rec['avg_cash_pct']:4.1f}%", flush=True)

    # 拆分汇报：避免将既有 round1/round2 混入 4 个 OOS 样本外总榜
    summary, summary_insample, summary_oos4 = {}, {}, {}
    insample_names = [r['name'] for r in REGIMES if not r['name'].startswith('oos_')]
    oos_names = [r['name'] for r in REGIMES if r['name'].startswith('oos_')]

    def _print_group(title, names, dst):
        print(f'\n=== {title} ===', flush=True)
        for aname, _ in arms_factory:
            recs = [results[rn]['arms'][aname] for rn in names]
            srec = _summarize_runs(recs)
            # 保留旧字段 compound_6win_pct 兼容历史脚本读取
            if title.startswith('CROSS-REGIME'):
                srec['compound_6win_pct'] = srec['compound_pct']
            dst[aname] = srec
            print(f"  {aname:22s} | mean={srec['mean_ret_pct']:+6.2f}% | comp={srec['compound_pct']:+7.2f}% | "
                  f"sharpe={str(srec['mean_sharpe']):>5s} | avgMDD={srec['mean_mdd_pct']:+6.2f}% | "
                  f"worstMDD={srec['worst_mdd_pct']:+6.2f}% | win={srec['pos_windows']} | fills={srec['mean_fills']:5.1f}",
                  flush=True)

    _print_group('IN-SAMPLE SUMMARY (round1 / round2)', insample_names, summary_insample)
    _print_group('STRICT OOS SUMMARY (4 non-overlapping OOS windows)', oos_names, summary_oos4)
    _print_group('CROSS-REGIME SUMMARY (6 x 60d windows)', [r['name'] for r in REGIMES], summary)

    full_gate = {}
    if not a.quick:
        min_d = min(min(c.keys()) for c in closes.values()) + 35
        max_d = max(max(c.keys()) for c in closes.values()) - a.days + 1
        w_all = list(range(min_d, max_d + 1, a.days))
        w_pure_oos = [w for w in w_all if _is_pure_oos_window(w, a.days)]
        w_shift15 = list(range(min_d + 15, max_d + 1, a.days))
        w_shift15_oos = [w for w in w_shift15 if _is_pure_oos_window(w, a.days)]
        w_shift30 = list(range(min_d + 30, max_d + 1, a.days))
        w_shift30_oos = [w for w in w_shift30 if _is_pure_oos_window(w, a.days)]
        gate_arms = ('ew_hold', 'top7_daily', 'quant_core_equal', 'quant_core_inv_vol')
        suites = [
            ('rolling_all_1x', 'FULL 3-YEAR ROLLING (1x fee, unified run_world)', w_all, 0.001),
            ('pure_oos_1x', 'PURE OOS EXCL R1/R2 (1x fee)', w_pure_oos, 0.001),
            ('pure_oos_2x_fee', 'PURE OOS STRESS (2x fee=0.2%)', w_pure_oos, 0.002),
            ('shift_plus15d', 'START SHIFT +15d ROLLING (1x fee)', w_shift15, 0.001),
            ('shift_plus15d_oos', 'START SHIFT +15d PURE OOS (1x fee)', w_shift15_oos, 0.001),
            ('shift_plus30d', 'START SHIFT +30d ROLLING (1x fee)', w_shift30, 0.001),
            ('shift_plus30d_oos', 'START SHIFT +30d PURE OOS (1x fee)', w_shift30_oos, 0.001),
        ]
        # 去重汇总全部唯一窗口任务，多进程并行跑完统一 run_world
        unique_keys = list(dict.fromkeys(
            (aname, w, fee_v) for _, _, wlist, fee_v in suites for aname in gate_arms for w in wlist
        ))
        win_cache: dict[tuple[str, int, float], dict] = {}
        n_workers = max(1, int(a.workers))
        if n_workers > 1 and len(unique_keys) > 1:
            tasks = [(aname, w, a.days, fee_v, 'crypto_24x7') for aname, w, fee_v in unique_keys]
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_gate_worker,
                                     initargs=(closes, world.qvol, uni)) as ex:
                for ck, rec in ex.map(_eval_gate_task, tasks):
                    win_cache[ck] = rec
        else:
            for aname, w, fee_v in unique_keys:
                win_cache[(aname, w, fee_v)] = _run_gate_window(closes, pure_world, w, a.days, aname, fee=fee_v)

        for skey, stitle, wlist, fee_v in suites:
            print(f'\n=== GATE: {stitle} ({len(wlist)} windows) ===', flush=True)
            full_gate[skey] = {}
            for aname in gate_arms:
                recs = [win_cache[(aname, w, fee_v)] for w in wlist]
                srec = _summarize_runs(recs)
                full_gate[skey][aname] = srec
                print(f"  {aname:22s} | mean={srec['mean_ret_pct']:+6.2f}% | comp={srec['compound_pct']:+7.2f}% | "
                      f"sharpe={str(srec['mean_sharpe']):>5s} | avgMDD={srec['mean_mdd_pct']:+6.2f}% | "
                      f"worstMDD={srec['worst_mdd_pct']:+6.2f}% | win={srec['pos_windows']} | fills={srec['mean_fills']:5.1f}",
                      flush=True)

    out_path = ROOT / a.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dict(days=a.days, regimes=results, summary=summary,
                                        summary_insample=summary_insample, summary_oos4=summary_oos4,
                                        full_gate=full_gate),
                                   ensure_ascii=False, indent=1), encoding='utf-8')
    print('\nwrote', out_path)
    if a.assert_gate:
        if not full_gate:
            raise SystemExit('assert-gate 需要完整门禁（请勿同时传 --quick）')
        for skey in ('pure_oos_1x', 'pure_oos_2x_fee'):
            qc = full_gate[skey]['quant_core_equal']
            for base in ('ew_hold', 'top7_daily'):
                b = full_gate[skey][base]
                if qc['compound_pct'] <= b['compound_pct'] or (qc['mean_sharpe'] or -99) <= (b['mean_sharpe'] or -99):
                    raise SystemExit(f'GATE FAILED [{skey}]: quant_core_equal ({qc}) 未全面跑赢 {base} ({b})')
        print('GATE ASSERTION PASSED')


if __name__ == '__main__':
    main()
