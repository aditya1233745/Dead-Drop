"""Resolution for propositional clauses represented as iterables of literals."""
def resolve(c1, c2):
    """Return all non-tautological resolvents of two clauses."""
    a, b = set(c1), set(c2)
    out = set()
    for lit in a:
        if (lit[0], lit[1], not lit[2]) in b:
            resolvent = (a - {lit}) | (b - {(lit[0], lit[1], not lit[2])})
            if not any((x[0], x[1], not x[2]) in resolvent for x in resolvent):
                out.add(frozenset(resolvent))
    return out

def refute(clauses, negated_goal):
    """Return a resolution proof ending in the empty clause, or None."""
    known = {frozenset(c) for c in clauses}
    if isinstance(negated_goal, tuple) and len(negated_goal) == 3:
        known.add(frozenset({negated_goal}))
    else:
        known.add(frozenset(negated_goal))
    proof = [{"clause": c, "parents": None} for c in known]
    indices = {c: i for i, c in enumerate(known)}
    if frozenset() in known: return proof
    agenda = list(known)
    while agenda:
        current = agenda.pop(0)
        for other in tuple(known):
            if current == other: continue
            for resolvent in resolve(current, other):
                if resolvent in known: continue
                idx = len(proof); known.add(resolvent); agenda.append(resolvent)
                proof.append({"clause": resolvent, "parents": (indices[current], indices[other])})
                indices[resolvent] = idx
                if not resolvent: return proof
    return None
