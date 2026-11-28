"""LEVEL 2 - First-order Horn clauses, unification, forward + backward chaining. OWN code.
Facts as tuples: ("Visited",(3,4)), ("NoTremor",(3,4)), ("Adjacent",x,y) ...
Variables: strings starting with '?'.
Rules:
  Safe(x)       <= Adjacent(x,y) & Visited(y) & NoTremor(y)
  Eliminated(x) <= Visited(y) & NoSignal(y) & Within2(x,y)
"""
def is_var(t): return isinstance(t, str) and t.startswith("?")

def _walk(theta, term):
    while is_var(term) and term in theta and theta[term] != term:
        term = theta[term]
    if isinstance(term, tuple): return tuple(_walk(theta, x) for x in term)
    return term

def _occurs(var, term, theta):
    term = _walk(theta, term)
    return term == var or (isinstance(term, tuple) and any(_occurs(var, x, theta) for x in term))

def unify(x, y, theta):
    """Unify two facts/terms, returning a new substitution or None."""
    theta = dict(theta or {})
    x, y = _walk(theta, x), _walk(theta, y)
    if x == y: return theta
    if is_var(x):
        if _occurs(x, y, theta): return None
        theta[x] = y; return theta
    if is_var(y):
        if _occurs(y, x, theta): return None
        theta[y] = x; return theta
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = unify(a, b, theta)
            if theta is None: return None
        return theta
    return None

def subst(theta, t):
    return _walk(theta or {}, t)

class Rule:
    def __init__(self, head, body): self.head, self.body = head, body

class FOLKB:
    def __init__(self): self.facts, self.rules = set(), []
    def add_fact(self, f): self.facts.add(f)
    def forward_chain(self):
        """Apply Horn rules to a fixpoint; return all facts derived this call."""
        derived = set()
        changed = True
        while changed:
            changed = False
            snapshot = tuple(self.facts)
            for rule in self.rules:
                for theta, _proof in self._solve_body(rule.body, {}, snapshot):
                    fact = subst(theta, rule.head)
                    if fact not in self.facts:
                        self.facts.add(fact); derived.add(fact); changed = True
        return derived

    def _solve_body(self, body, theta, facts):
        if not body:
            yield theta, []
            return
        goal = subst(theta, body[0])
        for fact in facts:
            extension = unify(goal, fact, theta)
            if extension is None: continue
            for final, proofs in self._solve_body(body[1:], extension, facts):
                yield final, [fact] + proofs

    def backward_chain(self, goal, theta=None):
        """Yield (substitution, proof tree) answers for a goal."""
        theta = dict(theta or {})
        yield from self._prove(goal, theta, frozenset())

    def _prove(self, goal, theta, trail):
        goal = subst(theta, goal)
        if goal in trail: return
        trail = trail | {goal}
        for fact in tuple(self.facts):
            answer = unify(goal, fact, theta)
            if answer is not None:
                yield answer, {"fact": fact}
        for rule in self.rules:
            answer = unify(goal, rule.head, theta)
            if answer is None: continue
            for final, children in self._prove_body(rule.body, answer, trail):
                yield final, {"rule": (rule.head, tuple(rule.body)), "proof": children}

    def _prove_body(self, body, theta, trail):
        if not body:
            yield theta, []
            return
        goal = subst(theta, body[0])
        for answer, proof in self._prove(goal, theta, trail):
            for final, rest in self._prove_body(body[1:], answer, trail):
                yield final, [proof] + rest

def install_world_rules(kb):
    """Install the task's reusable Horn rules; seed percept facts separately."""
    kb.rules.extend([
        Rule(("Safe", "?x"), [("Adjacent", "?x", "?y"), ("Visited", "?y"), ("NoTremor", "?y")]),
        Rule(("Eliminated", "?x"), [("Visited", "?y"), ("NoSignal", "?y"), ("Within2", "?x", "?y")]),
        Rule(("Retrievable",), [("HasFile",), ("ReachableMP",)]),
    ])

def add_grid_facts(kb, visited=(), no_tremor=(), no_signal=(), has_file=False, reachable_mp=False):
    """Add grid geometry and the current percept-derived facts to a FOLKB."""
    from grid import all_cells, neighbours, manhattan
    for cell in all_cells():
        for other in neighbours(cell): kb.add_fact(("Adjacent", cell, other))
        for other in all_cells():
            if manhattan(cell, other) <= 2: kb.add_fact(("Within2", cell, other))
    for cell in visited: kb.add_fact(("Visited", cell))
    for cell in no_tremor: kb.add_fact(("NoTremor", cell))
    for cell in no_signal: kb.add_fact(("NoSignal", cell))
    if has_file: kb.add_fact(("HasFile",))
    if reachable_mp: kb.add_fact(("ReachableMP",))
