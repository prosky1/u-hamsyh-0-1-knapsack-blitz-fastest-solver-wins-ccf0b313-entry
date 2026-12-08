from os import listdir
from bisect import bisect_right

_patterns = {}


def patterns(fields, bits):
    key = (fields, bits)
    got = _patterns.get(key)
    if got is None:
        field_mask = (1 << bits) - 1
        rep = ((1 << (fields * bits)) - 1) // field_mask
        got = (rep, rep << (bits - 1), field_mask)
        _patterns[key] = got
    return got


def field_bits(bound):
    return bound.bit_length() + 1


def packed_capacity(items, cap, total_value):
    if cap <= 2000 and len(items) > cap * 8:
        by_weight = {}
        for w, v in items:
            bucket = by_weight.get(w)
            if bucket is None:
                by_weight[w] = [v]
            else:
                bucket.append(v)
        kept = []
        for w, values in by_weight.items():
            values.sort(reverse=True)
            for v in values[: cap // w]:
                kept.append((w, v))
        items = kept
        total_value = sum(v for _, v in items)
    if cap >= 200 and len(items) >= 32:
        weight_sum = 0
        bound = 0.0
        for w, v in sorted(items, key=lambda item: item[1] / item[0],
                           reverse=True):
            if weight_sum + w <= cap:
                weight_sum += w
                bound += v
            else:
                bound += v * (cap - weight_sum) / w
                break
        total_value = min(total_value, int(bound * 1.0000001) + 2)
    bits = field_bits(total_value)
    rep, high, field_mask = patterns(cap + 1, bits)
    guard = bits - 1
    dp = 0
    for w, v in items:
        cand = (dp + v * rep) >> (w * bits)
        diff = (dp | high) - cand
        mark = diff & high
        expand = (mark >> guard) * field_mask
        dp = cand ^ ((dp ^ cand) & expand)
    return dp & field_mask


def packed_value(items, cap, total_value, max_weight):
    bits = field_bits(cap + 1 + max_weight)
    rep, high, field_mask = patterns(total_value + 1, bits)
    guard = bits - 1
    dp = (cap + 1) * (rep - (1 << (total_value * bits)))
    for w, v in items:
        cand = (dp >> (v * bits)) + w * rep
        diff = (dp | high) - cand
        mark = diff & high
        expand = (mark >> guard) * field_mask
        dp = dp ^ ((dp ^ cand) & expand)
    low = 0
    high_value = total_value
    mask = (1 << guard) - 1
    while low < high_value:
        mid = (low + high_value + 1) // 2
        if ((dp >> ((total_value - mid) * bits)) & mask) <= cap:
            low = mid
        else:
            high_value = mid - 1
    return low


def frontier(part, cap):
    codes = [0]
    for w, v in part:
        delta = (w << 40) | v
        codes += [code + delta for code in codes]
    codes.sort()
    weights = []
    values = []
    best = -1
    for code in codes:
        w = code >> 40
        if w > cap:
            break
        v = code & 1099511627775
        if v > best:
            weights.append(w)
            values.append(v)
            best = v
    return weights, values


def meet_middle(items, cap):
    half = len(items) // 2
    left_w, left_v = frontier(items[:half], cap)
    right_w, right_v = frontier(items[half:], cap)
    best = 0
    for w, v in zip(left_w, left_v):
        idx = bisect_right(right_w, cap - w) - 1
        total = v + right_v[idx]
        if total > best:
            best = total
    return best


def pareto(items, cap, limit=0):
    front = [(0, 0)]
    for wi, vi in items:
        shifted = [(w + wi, v + vi) for w, v in front if w + wi <= cap]
        merged = []
        i = j = 0
        best = -1
        while i < len(front) or j < len(shifted):
            if j >= len(shifted) or (i < len(front) and front[i][0] <= shifted[j][0]):
                w, v = front[i]
                i += 1
            else:
                w, v = shifted[j]
                j += 1
            if v > best:
                merged.append((w, v))
                best = v
        front = merged
        if limit and len(front) > limit:
            return -1
    return front[-1][1]


def solve(items, cap, total_weight, total_value, max_weight):
    if not items:
        return 0
    if total_weight <= cap:
        return total_value
    n = len(items)
    cap_cost = n * (cap + 1) * field_bits(total_value)
    val_cost = n * (total_value + 1) * field_bits(cap + 1 + max_weight)
    if n <= 30:
        mitm_cost = (1 << ((n + 1) // 2)) * 600
        if mitm_cost <= cap_cost and mitm_cost <= val_cost:
            ans = pareto(items, cap, 1200)
            return ans if ans >= 0 else meet_middle(items, cap)
    if cap_cost <= val_cost:
        if cap_cost > 160000000:
            return pareto(items, cap)
        return packed_capacity(items, cap, total_value)
    if val_cost > 160000000:
        return pareto(items, cap)
    return packed_value(items, cap, total_value, max_weight)


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        nums = list(map(int, handle.read().split()))
    pos = 1
    out = []
    for _ in range(nums[0]):
        count = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * count
        weights = nums[pos:end:2]
        values = nums[pos + 1:end:2]
        pos = end
        if count:
            max_weight = max(weights)
            if max_weight <= cap:
                total_weight = sum(weights)
                if total_weight <= cap:
                    out.append(str(sum(values)))
                    continue
                if min(values) > 0:
                    items = list(zip(weights, values))
                    out.append(str(solve(items, cap, total_weight,
                                         sum(values), max_weight)))
                    continue
        items = []
        total_weight = 0
        total_value = 0
        max_weight = 0
        for w, v in zip(weights, values):
            if v and w <= cap:
                items.append((w, v))
                total_weight += w
                total_value += v
                if w > max_weight:
                    max_weight = w
        out.append(str(solve(items, cap, total_weight, total_value, max_weight)))
    target = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + target, "w") as handle:
        handle.write("\n".join(out) + "\n")


main()
