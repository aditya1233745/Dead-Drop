"""LEVEL 1 - propositional KB with OWN inference (unit propagation over CNF clauses).
Symbols: ("Mine", cell) and ("File", cell). A literal is (symbol_name, cell, sign).
Percept rules encoded:
  Tremor_c  <=> OR(Mine_n for n in neighbours(c))   (no tremor -> each neighbour clear)
  STRONG at c : File at distance exactly 1 ; WEAK : exactly 2 ; NONE : none within 2 (if not carrying)
  Exactly one File, never Mine and File in same cell, MP+(1,2)+(2,1) have no mine.
"""
from grid import *

def L(name, cell, sign=True): return (name, cell, sign)
def neg(l): return (l[0], l[1], not l[2])

class PropKB:
    def __init__(self):
        self.clauses = []
        self.visited = set()
        self.file_known = None   # cell where we picked the file up
        self.told = []           # human readable TELL log for trace
        self.no_tremor = set()
        self.tremor = set()
        for c in ALWAYS_CLEAR: self._add([L("Mine", c, False)], f"always clear {c}")
        cells = all_cells()
        self._add([L("File", c) for c in cells], "at least one File")
        for i, a in enumerate(cells):                  # at most one File
            for b in cells[i+1:]:
                self.clauses.append(frozenset([L("File", a, False), L("File", b, False)]))
        for c in cells:                                # no cell holds both
            self.clauses.append(frozenset([L("Mine", c, False), L("File", c, False)]))
        self._cache = None

    def _add(self, lits, why=""):
        self.clauses.append(frozenset(lits)); self._cache = None
        if why: self.told.append(why)

    def tell(self, pos, tremor, signal, has_file):
        self.told = []
        self.visited.add(pos)
        self._add([L("Mine", pos, False)], f"Mine{pos} false (alive here)")
        if has_file and self.file_known is None:
            self.file_known = pos
            self._add([L("File", pos)], f"File{pos} true (picked up)")
        if tremor:
            self._add([L("Mine", n) for n in neighbours(pos)], f"Tremor{pos}: OR Mine in {neighbours(pos)}")
        else:
            for n in neighbours(pos): self._add([L("Mine", n, False)], f"NoTremor{pos} -> Mine{n} false")
        if not has_file and self.file_known is None:
            want = {"STRONG": 1, "WEAK": 2}.get(signal)
            if want is not None:
                self._add([L("File", c) for c in all_cells() if manhattan(c, pos) == want], f"{signal}{pos}: File at dist {want}")
                for c in all_cells():
                    if manhattan(c, pos) != want: self._add([L("File", c, False)], f"{signal}{pos} -> File{c} false")
            else:
                for c in within(pos, 2): self._add([L("File", c, False)], f"NONE{pos} -> File{c} false")

    # ---- own inference: unit propagation to fixpoint ----
    def propagate(self):
        if self._cache is not None: return self._cache
        val = {}
        changed = True
        while changed:
            changed = False
            for cl in self.clauses:
                open_lits, sat = [], False
                for (n, c, s) in cl:
                    v = val.get((n, c))
                    if v is None: open_lits.append((n, c, s))
                    elif v == s: sat = True; break
                if sat: continue
                if not open_lits: raise ValueError(f"Contradiction in KB at clause {set(cl)}")
                if len(open_lits) == 1:
                    n, c, s = open_lits[0]; val[(n, c)] = s; changed = True
        self._cache = val
        return val

    def proven_safe(self):  v = self.propagate(); return {c for c in all_cells() if v.get(("Mine", c)) is False}
    def proven_mines(self): v = self.propagate(); return {c for c in all_cells() if v.get(("Mine", c)) is True}
    def file_candidates(self):
        if self.file_known: return {self.file_known}
        v = self.propagate(); return {c for c in all_cells() if v.get(("File", c)) is not False}

    def justify_safe(self, cell):
        """Short human-readable proof that cell is safe (for trace.log)."""
        if cell in ALWAYS_CLEAR: return "rule: MP and its neighbours are always clear"
        if cell in self.visited: return "already visited (agent survived)"
        nb = [n for n in neighbours(cell) if n in self.no_tremor]
        return f"no tremor at visited neighbour(s) {nb}" if nb else "derived by unit propagation"
    def note_tremor(self, pos, tremor):
        (self.tremor if tremor else self.no_tremor).add(pos)

    def entails(self, literal):
        """Return whether the KB entails a literal by DPLL model checking."""
        if not (isinstance(literal, tuple) and len(literal) == 3):
            raise ValueError("literal must be (symbol_name, cell, sign)")
        clauses = [set(c) for c in self.clauses]
        clauses.append({neg(literal)})

        def simplify(current, assignment):
            out = []
            for clause in current:
                reduced = set()
                satisfied = False
                for name, cell, sign in clause:
                    value = assignment.get((name, cell))
                    if value is None: reduced.add((name, cell, sign))
                    elif value == sign: satisfied = True; break
                if not satisfied:
                    if not reduced: return None
                    out.append(reduced)
            return out

        def search(current, assignment):
            while True:
                current = simplify(current, assignment)
                if current is None: return False
                if not current: return True
                units = [next(iter(c)) for c in current if len(c) == 1]
                if not units: break
                changed = False
                for name, cell, sign in units:
                    key = (name, cell)
                    if key in assignment and assignment[key] != sign: return False
                    if key not in assignment: assignment[key] = sign; changed = True
                if not changed: break
            # Branch on a variable from the shortest unresolved clause.
            clause = min(current, key=len)
            name, cell, _ = next(iter(clause))
            for value in (True, False):
                branch = dict(assignment); branch[(name, cell)] = value
                if search(current, branch): return True
            return False

        return not search(clauses, {})
