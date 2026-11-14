"""Capped province balancing applied to the configured source mixture."""

from collections import Counter, defaultdict


def province_balanced_weights(records, probabilities, power=1., cap=5.):
    counts = Counter(r['source'] for r in records)
    if set(counts)-set(probabilities):
        raise ValueError('Training source missing from configured mixture')
    base = [probabilities[r['source']]/counts[r['source']] for r in records]
    mass = Counter()
    for r, weight in zip(records, base):
        for obj in r['objects']:
            if obj.get('text_valid') and obj.get('text') and '\u4e00' <= obj['text'][0] <= '\u9fff':
                mass[obj['text'][0]] += weight
    total = sum(mass.values())
    factors = {p:max(1/cap,min(cap,(total/len(mass)/value)**power)) for p,value in mass.items()}
    weights = []
    for r,b in zip(records,base):
        provinces = [o['text'][0] for o in r['objects'] if o.get('text_valid') and o.get('text') and o['text'][0] in factors]
        # A rare secondary label must not boost a co-occurring common province.
        weights.append(b*(min(factors[p] for p in provinces) if provinces else 1.))
    source_mass, province_mass = defaultdict(float), Counter()
    norm = sum(weights)
    for r,weight in zip(records,weights):
        source_mass[r['source']] += weight/norm
        for obj in r['objects']:
            if obj.get('text_valid') and obj.get('text') and obj['text'][0] in factors:
                province_mass[obj['text'][0]] += weight/norm
    pnorm = sum(province_mass.values())
    return weights, {'power':power,'cap':cap,'aggregation':'Minimum factor across readable provinces in an image',
                     'baseline_readable_province_probabilities':{p:v/total for p,v in mass.items()},
                     'province_factors':factors,
                     'expected_source_probabilities':dict(source_mass),
                     'expected_readable_province_probabilities':{p:v/pnorm for p,v in province_mass.items()}}
