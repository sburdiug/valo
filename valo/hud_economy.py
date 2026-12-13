"""Round economy snapshots from confirmed HUD observations, without inventing drops."""

import json
from copy import deepcopy
from pathlib import Path

from valo.hud_abilities import DEFAULT_CATALOG, load_catalog
from valo.hud_equipment import DEFAULT_WEAPONS

SIDEARMS = {'classic', 'shorty', 'frenzy', 'ghost', 'bandit', 'sheriff'}


def weapon_slot(name):
    return 'secondary' if name in SIDEARMS else 'melee' if name == 'melee' else 'primary'


def confirm(state, value, timestamp, required=2):
    """Return a fresh stable value; missing readings break the observation streak."""
    if value != state.get('candidate'):
        state['first_at_s'] = timestamp
    state['count'] = state.get('count', 0)+1 if value is not None and value == state.get('candidate') else int(value is not None)
    state['candidate'] = value
    if state['count'] < required:
        return None
    old = state.get('value')
    state['value'] = value
    return value, old, state['first_at_s']


def round_economy(frames, config):
    weapon_path = Path(config.get('weapon_catalog', DEFAULT_WEAPONS))
    weapons = json.loads(weapon_path.read_text(encoding='utf-8'))['weapons']
    armor = json.loads(weapon_path.with_name('armor.json').read_text(encoding='utf-8'))['armor']
    agents, _ = load_catalog(config.get('agent_catalog', DEFAULT_CATALOG))
    # Recover the first observations only when the later locked roster identifies a unique pair.
    roster = {}
    for frame in frames:
        epoch = frame.get('tracking', {}).get('map_epoch', 0)
        for player in frame.get('roster', []):
            roster[(epoch, player['player_id'])] = player
    rounds, states, active_round = {}, {}, None
    for frame in frames:
        tracking = frame.get('tracking', {})
        mode = frame.get('mode')
        accepted = (mode in ('pre_round_hud', 'live_hud') and frame.get('recognition_status') == 'recognized'
                    and not tracking.get('identity_suspended'))
        if not accepted:
            for state in states.values():
                state.update(candidate=None, count=0)
            continue
        number = frame.get('round_clock', {}).get('round_number') or tracking.get('round_from_score')
        if number is None:
            continue
        epoch, timestamp = tracking.get('map_epoch', 0), frame['timestamp_s']
        key = (epoch, number)
        if key != active_round:
            states.clear()
            active_round = key
        current = rounds.setdefault(key, dict(map_id=f'map{epoch}', map_name=tracking.get('map_name') or frame.get('map_name'),
                                              round_number=number, pre_round_observed=False, players={}, transfers=[]))
        if tracking.get('map_name'):
            current['map_name'] = tracking['map_name']
        seen = set()
        for player in frame['players']:
            fixed = player.get('confirmed', {})
            pid = fixed.get('player_id')
            if pid is None:
                matches = [p for (e, _), p in roster.items() if e == epoch and p['agent'] == player.get('agent') and p['name'] == player.get('name')]
                if len(matches) != 1:
                    continue
                identity = matches[0]
                pid = identity['player_id']
            else:
                identity = fixed
            entry = current['players'].setdefault(pid, dict(player_id=pid, team_id=identity['team_id'], name=identity['name'],
                                                            agent=identity['agent'], pre={}, opening={}, pre_weapons={}, end_weapons={},
                                                            pre_abilities={}, opening_abilities={}, carried_abilities={}, baselines={},
                                                            live_at_s=None, pre_at_s=None, end_alive=None, ability_at_s={},
                                                            spend_changes=[], acquisitions=[]))
            if mode == 'pre_round_hud':
                if entry['live_at_s'] is not None:
                    continue
                current['pre_round_observed'] = True
                entry['pre_at_s'] = timestamp
                phase = entry['pre']
            else:
                if entry['live_at_s'] is None:
                    entry['live_at_s'] = timestamp
                    entry['round_elapsed_s'] = frame.get('round_clock', {}).get('elapsed_s')
                entry['end_alive'] = True if player.get('state') == 'alive' else False if player.get('state') == 'dead' else None
                phase = entry['opening']
            values = {field: player.get(field) for field in ('credits', 'spent_credits', 'weapon', 'armor')}
            if mode == 'live_hud' and 'credits_locked' in fixed:
                if fixed['credits_locked']:
                    phase.setdefault('credits', dict(value=fixed['credits'], observed_at_s=fixed['credits_observed_at_s']))
                values['credits'] = None
            for field in ('credits', 'spent_credits'):
                value = values[field]
                if value is not None and (type(value) is not int or not 0 <= value <= 9000):
                    values[field] = None
            if values['weapon'] not in weapons:
                values['weapon'] = None
            if values['armor'] not in armor:
                values['armor'] = None
            values['budget'] = (values['credits']+values['spent_credits']
                                if mode == 'pre_round_hud' and values['credits'] is not None and values['spent_credits'] is not None
                                and values['credits']+values['spent_credits'] <= 9000 else None)
            for field in ('credits', 'budget', 'spent_credits', 'weapon', 'armor'):
                value = values[field]
                token = (*key, pid, mode, field)
                seen.add(token)
                state = states.setdefault(token, {})
                stable = confirm(state, value, timestamp, 4 if field == 'credits' and mode == 'live_hud' else 2)
                if stable is None:
                    continue
                value, old, at = stable
                if mode == 'pre_round_hud' or field not in phase:
                    phase[field] = dict(value=value, observed_at_s=at)
                if field == 'weapon':
                    target = entry['pre_weapons'] if mode == 'pre_round_hud' else entry['end_weapons']
                    target[weapon_slot(value)] = value
                if mode == 'pre_round_hud' and old is not None and old != value:
                    if field == 'spent_credits' and value > old:
                        money_current = all(states.get((*key, pid, mode, f), {}).get('count', 0) >= 2
                                            for f in ('credits', 'budget'))
                        if money_current:
                            entry['spend_changes'].append(dict(amount=value-old, timestamp_s=at))
                    elif field == 'weapon' and weapons[value]['cost_credits'] > 0:
                        money_current = all(states.get((*key, pid, mode, f), {}).get('count', 0) >= 2
                                            for f in ('credits', 'spent_credits', 'budget'))
                        if money_current:
                            entry['acquisitions'].append(dict(weapon=value, timestamp_s=at))
            for ability in fixed.get('abilities', []):
                slot = ability['slot']
                entry['carried_abilities'].setdefault(slot, ability.get('carried_charges'))
                entry['baselines'].setdefault(slot, ability.get('round_baseline'))
                if ability.get('current'):
                    if mode == 'pre_round_hud':
                        entry['pre_abilities'][slot] = ability['charges']
                        entry['ability_at_s'][slot] = timestamp
                    else:
                        entry['opening_abilities'].setdefault(slot, ability['charges'])
                        entry['ability_at_s'].setdefault(slot, timestamp)
        # An absent row cannot confirm a reading on its next appearance.
        for token, state in states.items():
            if token not in seen:
                state.update(candidate=None, count=0)
    result, previous = [], {}
    for key, current in rounds.items():
        entries = current['players']
        # A possible drop requires both an unpaid acquisition and a unique compatible payer in pre-round.
        edges = []
        for recipient in entries.values():
            if 'budget' not in recipient['pre'] or 'spent_credits' not in recipient['pre']:
                continue
            for acquisition in recipient['acquisitions']:
                at, weapon = acquisition['timestamp_s'], acquisition['weapon']
                if any(abs(s['timestamp_s']-at) <= 2 for s in recipient['spend_changes']):
                    continue
                for payer in entries.values():
                    if payer is recipient or payer['team_id'] != recipient['team_id']:
                        continue
                    if 'budget' not in payer['pre']:
                        continue
                    if any(abs(a['timestamp_s']-at) <= 2 for a in payer['acquisitions']):
                        continue
                    for index, spend in enumerate(payer['spend_changes']):
                        if spend['amount'] == weapons[weapon]['cost_credits'] and abs(spend['timestamp_s']-at) <= 2:
                            edges.append((recipient['player_id'], payer['player_id'], index, weapon, at))
        for receiver, payer, index, weapon, at in edges:
            if sum(e[0] == receiver for e in edges) == 1 and sum(e[1:3] == (payer, index) for e in edges) == 1:
                current['transfers'].append(dict(from_player_id=payer, to_player_id=receiver, weapon=weapon,
                                                 cost_credits=weapons[weapon]['cost_credits'], timestamp_s=at,
                                                 basis='inferred_pre_round'))
        players = []
        for pid, entry in entries.items():
            prior = previous.get((key[0], pid))
            adjacent = prior is not None and prior['round_number'] == current['round_number']-1
            reset = current['round_number'] in (1, 13) or current['round_number'] >= 25
            carried_weapons = ({'secondary': 'classic'} if reset or (adjacent and prior['alive'] is False) else
                               prior['weapons'] if adjacent and prior['alive'] is True else {})
            carried_armor = 'none' if reset or (adjacent and prior['alive'] is False) else prior['armor'] if adjacent and prior['alive'] is True else None
            opening, pre = entry['opening'], entry['pre']
            inventory = dict(entry['pre_weapons'])
            if 'weapon' in opening:
                name = opening['weapon']['value']
                inventory[weapon_slot(name)] = name
            armor_type = opening.get('armor', pre.get('armor', {})).get('value')
            ability_counts = {slot: entry['pre_abilities'].get(slot, entry['opening_abilities'].get(slot)) for slot in ('C','Q','E')}
            observed_pre = 'budget' in pre
            observed_spend = 'spent_credits' in pre
            assumptions = [] if observed_pre else ['no_teammate_transfers_assumed', 'no_unobserved_round_income', 'only_visible_inventory_priced']
            purchases, missing, value_total = [], [], 0
            for slot in ('primary', 'secondary'):
                name = inventory.get(slot)
                if name is None:
                    missing.append(slot)
                    continue
                cost = weapons[name]['cost_credits']
                value_total += cost
                received = any(t['to_player_id'] == pid and t['weapon'] == name for t in current['transfers'])
                if cost and carried_weapons.get(slot) != name and not received:
                    purchases.append(dict(item=name, kind='weapon', quantity=1, cost_credits=cost, basis='inferred_pre_round' if observed_spend else 'estimated_live'))
            if armor_type is None:
                missing.append('armor')
            else:
                cost = armor[armor_type]['cost_credits']
                value_total += cost
                if cost and armor_type != carried_armor:
                    purchases.append(dict(item=armor_type, kind='armor', quantity=1, cost_credits=cost, basis='inferred_pre_round' if observed_spend else 'estimated_live'))
            for ability in agents.get(entry['agent'], {}).get('abilities', []):
                slot, cost = ability['slot'], ability['cost_credits']
                count = ability_counts[slot]
                if cost == 0:
                    continue
                if cost is None or count is None or ability['indicator'] not in ('pips','ammo'):
                    missing.append('ability_'+slot)
                    continue
                value_total += cost*count
                baseline = entry['baselines'].get(slot)
                # shortcut: pips do not distinguish regenerated charges from paid charges.
                if ability.get('cooldown_s') and cost and baseline is not None and baseline > (ability.get('free_charges_per_round') or 0):
                    baseline = None
                    assumptions.append('regenerated_charge_carryover_unknown_'+slot)
                if baseline is None:
                    baseline = ability.get('free_charges_per_round') or 0
                    assumptions.append('unknown_ability_carryover_'+slot)
                quantity = max(0, count-baseline)
                if quantity:
                    purchases.append(dict(item=ability['name'], kind='ability', slot=slot, quantity=quantity,
                                          cost_credits=cost*quantity, basis='inferred_pre_round' if observed_spend else 'estimated_live'))
            if agents.get(entry['agent'], {}).get('resources'):
                missing.append('shared_resources')
            for transfer in current['transfers']:
                if transfer['from_player_id'] == pid:
                    purchases.append(dict(item=transfer['weapon'], kind='weapon', quantity=1, cost_credits=transfer['cost_credits'],
                                          recipient_player_id=transfer['to_player_id'], basis='inferred_pre_round'))
            estimated_spend = sum(p['cost_credits'] for p in purchases)
            spent = pre.get('spent_credits', {}).get('value')
            spent_basis = 'observed_pre_round' if spent is not None else 'estimated'
            if observed_pre and 'credits' in pre:
                final_pre_spend = pre['budget']['value']-pre['credits']['value']
                if 0 <= final_pre_spend <= 9000 and final_pre_spend != spent:
                    spent = final_pre_spend
                    spent_basis = 'derived_pre_round'
            if spent is not None and estimated_spend > spent:
                assumptions.append('item_purchase_attribution_unresolved')
                purchases = [] if spent == 0 else None
            balance = opening.get('credits', pre.get('credits', {}))
            if observed_pre:
                before = dict(value=pre['budget']['value'], basis='observed_pre_round', observed_at_s=pre['budget']['observed_at_s'])
            else:
                estimate = balance.get('value')+(spent if spent is not None else estimated_spend) if balance.get('value') is not None else None
                before = dict(value=estimate if estimate is not None and estimate <= 9000 else None,
                              basis='estimated' if estimate is not None and estimate <= 9000 else 'unknown')
            if entry.get('round_elapsed_s') is None or entry.get('round_elapsed_s', 0) > 2:
                assumptions.append('round_start_not_observed')
            live_balance = opening.get('credits')
            pre_balance = pre.get('credits')
            balance_matches = live_balance['value'] == pre_balance['value'] if live_balance and pre_balance else None
            if spent is not None and balance_matches is not True:
                assumptions.append('spend_is_last_observed_pre_round_not_final')
            if balance_matches is False:
                assumptions.append('pre_round_balance_differs_from_first_live')
            field_times = {field: row['observed_at_s'] for field, row in {**pre, **opening}.items()
                           if field in ('weapon', 'armor', 'credits')}
            field_times.update({'ability_'+slot: at for slot, at in entry['ability_at_s'].items()})
            attributed = sum(p['cost_credits'] for p in purchases) if purchases is not None else 0
            player = {field: entry[field] for field in ('player_id','team_id','name','agent')}
            player.update(credits_before_buy=before,
                          credits_at_round_start=dict(value=balance.get('value'), observed_at_s=balance.get('observed_at_s'),
                                                      basis='observed_live' if 'credits' in opening else 'last_pre_round' if balance else 'unknown'),
                          carried_abilities=entry['carried_abilities'],
                          round_start_loadout=dict(weapons=inventory, armor=armor_type, abilities=ability_counts,
                                                   source='pre_round_and_live' if pre and opening else 'pre_round' if pre else 'live',
                                                   observed_at_s=max(field_times.values()) if field_times else None,
                                                   field_observed_at_s=field_times, pre_round_balance_matches_live=balance_matches),
                          purchases=purchases,
                          spent_credits=dict(value=spent if spent is not None else estimated_spend if balance else None,
                                             basis=spent_basis if spent is not None or balance else 'unknown'),
                          unattributed_spend_credits=max(0, spent-attributed) if spent is not None else None,
                          loadout_value_credits=value_total if not missing else None,
                          known_loadout_value_credits=value_total, unknown_fields=missing, assumptions=sorted(set(assumptions)))
            players.append(player)
            previous[(key[0], pid)] = dict(round_number=current['round_number'], alive=entry['end_alive'],
                                          weapons={**deepcopy(inventory), **entry['end_weapons']}, armor=armor_type)
        current['players'] = players
        result.append(current)
    return dict(weapon_balance_patch=json.loads(weapon_path.read_text(encoding='utf-8'))['balance_patch'], rounds=result,
                note='Pre-round budgets use observed remaining credits plus spent credits. Live-only budgets and purchases are estimates. Transfers are inferred only from unique pre-round evidence.')
