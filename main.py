import os

_mask_cache = {}


def _masks(fields, width):
    key = (fields << 7) | width
    got = _mask_cache.get(key)
    if got is None:
        total = fields * width
        full = (1 << total) - 1
        if total > 4096:
            ones = 1
            block = width
            while block < total:
                ones |= ones << block
                block *= 2
            ones &= full
        else:
            ones = full // ((1 << width) - 1)
        got = (ones, ones << (width - 1), full)
        _mask_cache[key] = got
    return got


def _packed_capacity(items, cap, width):
    ones, high, full = _masks(cap + 1, width)
    half = width - 1
    dp = 0
    for weight, value in items:
        cand = ((dp + value * ones) << (weight * width)) & full
        ge = ((cand | high) - dp) & high
        mask = ge | (ge - (ge >> half))
        dp = dp ^ ((dp ^ cand) & mask)
    return (dp >> (cap * width)) & ((1 << width) - 1)


def _packed_value(items, cap, bound, bias):
    width = (cap + 1 + bias).bit_length() + 1
    ones, high, full = _masks(bound + 1, width)
    half = width - 1
    dp = bias * ones + cap + 1
    for weight, value in items:
        if value > bound:
            continue
        cand = ((dp - weight * ones) << (value * width)) & full
        ge = ((cand | high) - dp) & high
        mask = ge | (ge - (ge >> half))
        dp = dp ^ ((dp ^ cand) & mask)
    feasible = ((dp | high) - (bias + 1) * ones) & high
    return (feasible.bit_length() - 1) // width if feasible else 0


def _core_solve(items, cap, total_value):
    # Exact reduced-cost core: lambda = vb/wb (break item), R_i = v_i*wb -
    # vb*w_i.  Feasible S: wb*value(S) = vb*weight(S) + sum R_i <=
    # vb*cap + sum_{R_i>0} R_i =: U, so value <= U/wb.  With feasible LB
    # (greedy/best single) and gap = U - LB*wb, excluding R_i >= gap or
    # including R_i <= -gap caps value at LB; hence any better solution
    # fixes those items in/out and only the core |R_i| < gap is free:
    # answer = max(LB, fixed-in + exact core optimum in leftover cap).
    # Integer-exact; float ratio order affects only core size.  None =
    # core not clearly cheaper than full DP, caller keeps original path.
    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    room = cap
    frac_room = cap
    greedy = 0
    max_value = 0
    wb = vb = None
    for weight, value in ordered:
        if value > max_value:
            max_value = value
        if weight <= room:
            room -= weight
            greedy += value
        if wb is None:
            if weight <= frac_room:
                frac_room -= weight
            else:
                wb, vb = weight, value
    if wb is None:
        return total_value
    lb = greedy if greedy >= max_value else max_value
    reduced = [value * wb - vb * weight for weight, value in items]
    upper = vb * cap
    for gain in reduced:
        if gain > 0:
            upper += gain
    gap = upper - lb * wb
    if gap <= 0 or upper // wb == lb:
        return lb
    core = []
    append = core.append
    fixed_weight = 0
    fixed_value = 0
    for (weight, value), gain in zip(items, reduced):
        if gain >= gap:
            fixed_weight += weight
            fixed_value += value
        elif gain > -gap:
            append((weight, value))
    if fixed_weight > cap:
        return lb
    room = cap - fixed_weight
    # Core value still available under the Lagrangian bound.
    bound = upper // wb - fixed_value
    if bound <= 0 or not core or room == 0:
        return lb if lb >= fixed_value else fixed_value
    if max(w for w, _ in core) > room:
        core = [(w, v) for w, v in core if w <= room]
        if not core:
            return lb if lb >= fixed_value else fixed_value
    core_weight = sum(w for w, _ in core)
    core_value = sum(v for _, v in core)
    core_max_weight = max(w for w, _ in core)
    core_max_value = max(v for _, v in core)
    if core_weight <= room:
        total = fixed_value + core_value
        return lb if lb >= total else total
    if bound > core_value:
        bound = core_value
    count = len(items)
    core_count = len(core)
    cap_width = (bound + core_max_value).bit_length() + 1
    cap_cost = core_count * (room + 1) * cap_width
    value_cost = core_count * (bound + 1) * \
        ((room + 1 + core_max_weight).bit_length() + 1)
    mitm_cost = (1 << (core_count // 2 + 1)) * 4096 \
        if core_count <= 34 else None
    best = cap_cost if cap_cost <= value_cost else value_cost
    if mitm_cost is not None and mitm_cost < best:
        best = mitm_cost
    original = count * min(
        (cap + 1) * (total_value.bit_length() + 1),
        (total_value + 1) * ((2 * cap + 1).bit_length() + 1))
    if best * 2 >= original:
        return None
    if mitm_cost is not None and mitm_cost == best:
        answer = _meet_in_middle(core, room, core_value)
    elif cap_cost <= value_cost:
        if core_count >= 40:
            core = sorted(core)
        answer = _packed_capacity(core, room, cap_width)
    else:
        if core_count >= 40:
            core = sorted(core, key=lambda item: item[1])
        answer = _packed_value(core, room, bound, core_max_weight)
    total = fixed_value + answer
    return lb if lb >= total else total


def _capacity_dp(items, cap, total_value):
    width = total_value.bit_length() + 1
    if len(items) >= 40:
        answer = _core_solve(items, cap, total_value)
        if answer is not None:
            return answer
        bound, greedy = _bound_and_greedy(items, cap)
        if bound == greedy:
            return greedy
        width = min(
            width,
            (min(total_value, bound)
             + max(value for _, value in items)).bit_length() + 1)
        # Light items first: the packed integer grows gradually, so the
        # early transitions run on shorter big ints.
        items = sorted(items)
    return _packed_capacity(items, cap, width)


def _bound_and_greedy(items, cap):
    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    frac_room = cap
    greedy_room = cap
    greedy = 0
    marginal_w, marginal_v = ordered[-1]
    marginal_found = False
    for weight, value in ordered:
        if weight <= greedy_room:
            greedy_room -= weight
            greedy += value
        if not marginal_found:
            if weight <= frac_room:
                frac_room -= weight
            else:
                marginal_w, marginal_v = weight, value
                marginal_found = True
    total = cap * marginal_v
    for weight, value in items:
        gain = value * marginal_w - marginal_v * weight
        if gain > 0:
            total += gain
    return total // marginal_w, greedy


def _value_dp(items, cap, total_value):
    bound = total_value
    if len(items) >= 40:
        answer = _core_solve(items, cap, total_value)
        if answer is not None:
            return answer
        if total_value > 400:
            bound, greedy = _bound_and_greedy(items, cap)
            if bound == greedy:
                return greedy
            bound = min(bound, total_value)
    bias = max(weight for weight, _ in items)
    if len(items) >= 40:
        items = sorted(items, key=lambda item: item[1])
    return _packed_value(items, cap, bound, bias)


def _pareto_limited(items, cap, limit=1200):
    # Frontier as packed ints (weight << shift | value): merging the
    # frontier with its shifted copy is one C-level sort per item.
    total = sum(value for _, value in items)
    shift = total.bit_length()
    value_mask = (1 << shift) - 1
    cap_packed = (cap + 1) << shift
    front = [0]
    for weight, value in items:
        delta = (weight << shift) | value
        merged = front + [x + delta for x in front if x + delta < cap_packed]
        merged.sort()
        new = []
        best = -1
        for x in merged:
            val = x & value_mask
            if val > best:
                new.append(x)
                best = val
                if len(new) > limit:
                    return None
        front = new
    return front[-1] & value_mask


def _meet_in_middle(items, cap, total_value):
    shift = total_value.bit_length()
    value_mask = (1 << shift) - 1
    split = len(items) // 2
    limit = (cap + 1) << shift

    def frontier(part):
        packed = [0]
        for weight, value in part:
            delta = (weight << shift) | value
            packed += [old + delta for old in packed]
        packed.sort()
        weights = []
        values = []
        best = -1
        for x in packed:
            if x >= limit:
                break
            val = x & value_mask
            if val > best:
                weights.append(x >> shift)
                values.append(val)
                best = val
        return weights, values

    left_w, left_v = frontier(items[:split])
    right_w, right_v = frontier(items[split:])
    best = 0
    j = len(right_w) - 1
    for i in range(len(left_w)):
        room = cap - left_w[i]
        while right_w[j] > room:
            j -= 1
        total = left_v[i] + right_v[j]
        if total > best:
            best = total
    return best


def _solve_case(n, cap, weights, values):
    if n == 0:
        return 0

    if n <= 16 and cap <= 128:
        items = [(w, v) for w, v in zip(weights, values)
                 if 0 < w <= cap and v > 0]
        base = 0
        if 0 in weights:
            base = sum(v for w, v in zip(weights, values)
                       if w == 0 and v > 0)
        if not items:
            return base
        item_weights, item_values = zip(*items)
        total_value = sum(item_values)
        if sum(item_weights) <= cap:
            return base + total_value
        return base + _capacity_dp(items, cap, total_value)

    if cap >= sum(weights):
        return sum(values) if min(values) >= 0 else sum(
            v for v in values if v > 0)

    if cap <= 128 and n > 1000:
        base = 0
        if 0 in weights:
            base = sum(v for w, v in zip(weights, values)
                       if w == 0 and v > 0)
        buckets = [[] for _ in range(cap + 1)]
        usable_weight = 0
        usable_value = 0
        for weight, value in zip(weights, values):
            if 0 < weight <= cap and value > 0:
                buckets[weight].append(value)
                usable_weight += weight
                usable_value += value
        if usable_weight <= cap:
            return base + usable_value
        items = []
        for weight in range(1, cap + 1):
            vals = buckets[weight]
            keep = cap // weight
            if len(vals) > keep:
                if keep == 1:
                    vals = [max(vals)]
                else:
                    vals.sort(reverse=True)
                    del vals[keep:]
            items.extend((weight, value) for value in vals)
        return base + _capacity_dp(
            items, cap, sum(value for _, value in items))

    items = []
    append = items.append
    total_weight = 0
    total_value = 0
    max_weight = 0
    base = 0
    for w, v in zip(weights, values):
        if 0 < w <= cap and v > 0:
            append((w, v))
            total_weight += w
            total_value += v
            if w > max_weight:
                max_weight = w
        elif w == 0 and v > 0:
            base += v
    if not items:
        return base
    if total_weight <= cap:
        return base + total_value

    count = len(items)
    cap_width = total_value.bit_length() + 1
    value_width = (cap + 1 + max_weight).bit_length() + 1
    cap_cost = count * (cap + 1) * cap_width
    value_cost = count * (total_value + 1) * value_width
    mitm_cost = (1 << (count // 2 + 1)) * 32 if count <= 40 else None

    if mitm_cost is not None and mitm_cost <= cap_cost \
            and mitm_cost <= value_cost:
        answer = _pareto_limited(items, cap, 2048 if count <= 26 else 1200)
        if answer is None:
            answer = _meet_in_middle(items, cap, total_value)
    elif cap_cost <= value_cost:
        answer = _capacity_dp(items, cap, total_value)
    else:
        answer = _value_dp(items, cap, total_value)
    return base + answer


def main():
    for name in os.listdir("/input"):
        if not name.endswith(".in"):
            continue
        with open("/input/" + name, "rb") as handle:
            numbers = list(map(int, handle.read().split()))
        answers = []
        if numbers:
            pos = 1
            for _ in range(numbers[0]):
                n = numbers[pos]
                cap = numbers[pos + 1]
                pos += 2
                end = pos + 2 * n
                if n <= 16 and cap <= 128:
                    # Flat small-case path: no slice copies, no zip, one
                    # pass over the raw numbers to collect usable items.
                    items = []
                    total_weight = 0
                    total_value = 0
                    base = 0
                    for i in range(pos, end, 2):
                        weight = numbers[i]
                        value = numbers[i + 1]
                        if 0 < weight <= cap and value > 0:
                            items.append((weight, value))
                            total_weight += weight
                            total_value += value
                        elif weight == 0 and value > 0:
                            base += value
                    if not items or total_weight <= cap:
                        answers.append(str(base + total_value))
                    else:
                        answers.append(str(
                            base + _capacity_dp(items, cap, total_value)))
                else:
                    weights = numbers[pos:end:2]
                    values = numbers[pos + 1:end:2]
                    answers.append(str(_solve_case(n, cap, weights, values)))
                pos = end
        with open("/output/" + name[:-3] + ".out", "w") as handle:
            handle.write("\n".join(answers))
            if answers:
                handle.write("\n")


if __name__ == "__main__":
    main()
