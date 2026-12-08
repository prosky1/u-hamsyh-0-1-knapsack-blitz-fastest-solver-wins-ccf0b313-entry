import os
from bisect import bisect_right

_mask_cache = {}


def _masks(fields, width):
    key = (fields << 7) | width
    got = _mask_cache.get(key)
    if got is None:
        ones = ((1 << (fields * width)) - 1) // ((1 << width) - 1)
        got = (ones, ones << (width - 1), (1 << (fields * width)) - 1)
        _mask_cache[key] = got
    return got


def _capacity_dp(items, cap, total_value):
    width = total_value.bit_length() + 1
    if len(items) >= 40:
        bound, greedy = _bound_and_greedy(items, cap)
        if bound == greedy:
            return greedy
        width = min(
            width,
            (min(total_value, bound)
             + max(value for _, value in items)).bit_length() + 1)
    ones, high, full = _masks(cap + 1, width)
    half = width - 1
    dp = 0
    for weight, value in items:
        cand = ((dp + value * ones) << (weight * width)) & full
        ge = ((cand | high) - dp) & high
        mask = ge | (ge - (ge >> half))
        dp = dp ^ ((dp ^ cand) & mask)
    return (dp >> (cap * width)) & ((1 << width) - 1)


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
    if total_value > 400 and len(items) >= 40:
        bound, greedy = _bound_and_greedy(items, cap)
        if bound == greedy:
            return greedy
        bound = min(bound, total_value)
    bias = max(weight for weight, _ in items)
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


def _pareto_limited(items, cap, limit=4096):
    weights = [0]
    values = [0]
    for weight, value in items:
        merged_w = []
        merged_v = []
        i = j = 0
        best = -1
        size = len(weights)
        while i < size or j < size:
            if j >= size or (i < size and weights[i] < weights[j] + weight):
                w = weights[i]
                v = values[i]
                i += 1
            elif i >= size or weights[j] + weight < weights[i]:
                w = weights[j] + weight
                v = values[j] + value
                j += 1
                if w > cap:
                    continue
            else:
                w = weights[i]
                v = values[i] if values[i] >= values[j] + value \
                    else values[j] + value
                i += 1
                j += 1
            if v > best:
                merged_w.append(w)
                merged_v.append(v)
                best = v
                if len(merged_w) > limit:
                    return None
        weights, values = merged_w, merged_v
    return values[-1]


def _meet_in_middle(items, cap, total_value):
    shift = total_value.bit_length()
    value_mask = (1 << shift) - 1
    split = len(items) // 2

    def subsets(part):
        packed = [0]
        for weight, value in part:
            delta = (weight << shift) | value
            packed += [old + delta for old in packed]
        return packed

    limit = (cap + 1) << shift
    right = sorted(x for x in subsets(items[split:]) if x < limit)
    right_weights = [x >> shift for x in right]
    right_best = []
    best = 0
    for x in right:
        value = x & value_mask
        if value > best:
            best = value
        right_best.append(best)

    left = subsets(items[:split])
    return max(
        (x & value_mask)
        + right_best[bisect_right(right_weights, cap - (x >> shift)) - 1]
        for x in left if x < limit
    )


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

    base = 0
    if 0 in weights:
        base = sum(v for w, v in zip(weights, values) if w == 0 and v > 0)

    if cap <= 128 and n > 1000:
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

    items = [(w, v) for w, v in zip(weights, values)
             if 0 < w <= cap and v > 0]
    if not items:
        return base
    item_weights, item_values = zip(*items)
    total_weight = sum(item_weights)
    total_value = sum(item_values)
    if total_weight <= cap:
        return base + total_value

    count = len(items)
    cap_width = total_value.bit_length() + 1
    value_width = (cap + 1 + max(item_weights)).bit_length() + 1
    cap_cost = count * (cap + 1) * cap_width
    value_cost = count * (total_value + 1) * value_width
    mitm_cost = (1 << (count // 2 + 1)) * 32 if count <= 40 else None

    if mitm_cost is not None and mitm_cost <= cap_cost \
            and mitm_cost <= value_cost:
        answer = _pareto_limited(items, cap)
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
                weights = numbers[pos:pos + 2 * n:2]
                values = numbers[pos + 1:pos + 2 * n:2]
                pos += 2 * n
                answers.append(str(_solve_case(n, cap, weights, values)))
        with open("/output/" + name[:-3] + ".out", "w") as handle:
            handle.write("\n".join(answers))
            if answers:
                handle.write("\n")


if __name__ == "__main__":
    main()
