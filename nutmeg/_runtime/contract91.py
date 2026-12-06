"""Versioned K91 training and checkpoint contract."""
import json
import math
import os

DEFAULT_SCALES = dict(T0=1e-8, T0_0=1e-4, D0=1e-7, e=1e-11, m0=1e-5,
                      q0_lo=1e-9, q0_hi=1e-5, e_y=1e-11, qc0=1e-8, qc0_hi=1e-5, xs0=1e-3)
FIELDS = dict(version=1, exponents='fib1', crossover='iii', vm='cart', kmax=3000, kraw='unused')
# Union read from the g90k_W1, g90w_S1 and g76_G2 final EMA checkpoints.
ARM_KEYS = set('arm batch beta2 chunk config depth edges ema head_width k90 lr mup n_enr n_plain '
               'seed shards stag90 t59 t65 t70 t76 trunk_width updates warm_start warmup width world'.split())
# mdl65.make_arm adds the source and fixed/free-s choice to the eval arm it writes.
ARM_KEYS.update(('g65_src', 't76_s'))

OPEN_REMNANT = dict(version=1, ledger='numu_ar40_32', catalog='reachable_AZ_stock_prefix',
                    added_mass='ame2020_nonextrapolated_else_continuum_breakup',
                    identity='frozen_v12_nuclear_properties')


def scales_of(overrides, *, complete=False):
    if not isinstance(overrides, dict) or set(overrides) - DEFAULT_SCALES.keys():
        raise ValueError(f'unknown K91 scales: {overrides!r}')
    if complete and overrides.keys() != DEFAULT_SCALES.keys():
        raise ValueError('K91 checkpoint must record every scale')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
           for x in overrides.values()):
        raise ValueError('K91 scales must be finite positive numbers')
    return {**DEFAULT_SCALES, **overrides}


def az_record(mode):
    if mode == 'stag':
        return dict(mode=mode, delta=math.pi / 4)
    if mode == 'vm':
        return dict(mode=mode, components=16)
    if mode == 'none':
        return dict(mode=mode)
    raise ValueError(f'unknown az91.mode {mode!r}')


def parse_env(env=None):
    env = os.environ if env is None else env
    from night_chart import chooser, precision
    experimental = precision.parse(env)
    partner_width = precision.validate_partner_width(env.get("SC_TRAIN_PARTNER_WIDTH91", "reference"), experimental)
    chooser_record = chooser.parse(env)
    open_remnant = env.get('SC_OPEN_REMNANT91', '0')
    if open_remnant not in ('0', '1'):
        raise ValueError('SC_OPEN_REMNANT91 must be 0 or 1')
    if open_remnant == '1' and (env.get('SC_CHART91') != '1' or env.get('SC_EXACT_TOPOLOGY91') != '1'):
        raise ValueError('Open remnant support requires learned K91 and strict C76 support')
    if open_remnant == '1' and env.get('SC_AZ91') != 'vm':
        raise ValueError('This open remnant runtime loads K91 V2 (SC_AZ91=vm)')
    switch = env.get('SC_CHART91', '0')
    if switch not in ('0', '1'):
        raise ValueError('SC_CHART91 must be 0 or 1')
    if switch == '0':
        if 'SC_AZ91' in env or 'SC_CHART91_SCALES' in env or env.get('SC_EXACT_TOPOLOGY91', '0') != '0':
            raise ValueError('SC_AZ91, SC_CHART91_SCALES and SC_EXACT_TOPOLOGY91 require SC_CHART91=1')
        return None
    if env.get('SC_K90') != '1' or env.get('SC_CONFIG', 'O65B') != 'O65B':
        raise ValueError('K91 requires the O65B K90 trunk (SC_K90=1)')
    mode = env.get('SC_AZ91', 'none')
    az = az_record(mode)
    if mode == 'stag' and env.get('SC_STAG90'):
        raise ValueError('SC_AZ91=stag is incompatible with SC_STAG90')
    if mode == 'vm' and any(env.get(key) for key in ('SC_DMAX90', 'SC_WMIN90', 'SC_ATB90', 'SC_STAG90')):
        raise ValueError('SC_AZ91=vm is incompatible with flow-only controls')
    scales = scales_of(json.loads(env.get('SC_CHART91_SCALES', '{}')))
    result = dict(chart91=dict(**FIELDS, scales=scales), az91=az)
    if experimental is not None:
        result['precision91'] = experimental
    if partner_width != "reference":
        result["partner_width91"] = partner_width
    if chooser_record is not None:
        result['chooser91'] = chooser_record
    if env.get('SC_EXACT_TOPOLOGY91', '0') != '0':
        from night_draws import exact_topology
        result['topology91'] = exact_topology.env_record(env)
    if open_remnant == '1':
        result['open_remnant91'] = dict(OPEN_REMNANT)
    return result


def validate(contract):
    extra = set(contract) - ARM_KEYS - {'chart91', 'az91', 'precision91', 'chooser91', 'topology91', 'partner_width91', 'open_remnant91'}
    if extra:
        raise ValueError(f'unknown checkpoint contract keys: {sorted(extra)}')
    if 'chart91' not in contract and 'az91' not in contract:
        for option in ('precision91', 'chooser91', 'topology91', 'partner_width91', 'open_remnant91'):
            if option in contract:
                raise ValueError(f'{option} requires a learned K91 checkpoint')
        return None
    chart, az = contract.get('chart91'), contract.get('az91')
    if contract.get('config') != 'O65B' or not isinstance(contract.get('k90'), dict):
        raise ValueError('K91 requires a K90 O65B checkpoint')
    if not isinstance(chart, dict) or set(chart) != set(FIELDS) | {'scales'}:
        raise ValueError('invalid chart91 contract fields')
    if type(chart['version']) is not int or any(chart[k] != v for k, v in FIELDS.items()):
        raise ValueError(f'unsupported chart91 parameters: {chart!r}')
    scales_of(chart['scales'], complete=True)
    if not isinstance(az, dict) or az != az_record(az.get('mode')):
        raise ValueError(f'invalid az91 parameters: {az!r}')
    if az['mode'] == 'vm' and type(az['components']) is not int:
        raise ValueError('invalid az91 component count')
    if az['mode'] in ('stag', 'vm') and 'stag90' in contract:
        raise ValueError('incompatible az91 and stag90 checkpoint settings')
    result = dict(chart91=chart, az91=az)
    if 'precision91' in contract:
        from night_chart import precision
        precision.validate(contract['precision91'])
        result['precision91'] = contract['precision91']
    if 'partner_width91' in contract:
        from night_chart import precision
        mode = contract['partner_width91']
        precision.validate_partner_width(mode, result.get('precision91'))
        if mode == 'reference':
            raise ValueError("Reference K91 checkpoints omit partner_width91")
        result['partner_width91'] = mode
    if 'chooser91' in contract:
        from night_chart import chooser
        chooser.validate(contract['chooser91'])
        result['chooser91'] = contract['chooser91']
    if 'topology91' in contract:
        from night_draws import exact_topology
        exact_topology.validate(contract['topology91'])
        if not isinstance(contract.get('t76'), dict):
            raise ValueError('topology91 requires the original C76 topology model')
        result['topology91'] = contract['topology91']
    if 'open_remnant91' in contract:
        mode = contract['open_remnant91']
        if ('topology91' not in result or az['mode'] != 'vm' or not isinstance(mode, dict)
                or mode != OPEN_REMNANT or type(mode['version']) is not int):
            raise ValueError('Unknown K91 open remnant policy or missing strict C76 support')
        result['open_remnant91'] = mode
    return result
