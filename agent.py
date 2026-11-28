"""Entry point: run(sim). Loop: percept -> TELL -> ASK -> plan -> act -> trace."""
from collections import deque
from grid import *
from kb.propositional import PropKB
from intel.fuse import fused_beliefs

def bfs(start, goals, allowed):
    """Shortest path over `allowed` cells; returns list of cells (excl. start) or None."""
    q, prev = deque([start]), {start: None}
    while q:
        u = q.popleft()
        if u in goals and u != start:
            path = []
            while u != start: path.append(u); u = prev[u]
            return path[::-1]
        for v in neighbours(u):
            if v in allowed and v not in prev: prev[v] = u; q.append(v)
    return None

def choose_target(pos, safe, visited, cands):
    """Unvisited proven-safe cell that would rule out the most file candidates (cands within 2 of it)."""
    best, best_key = None, None
    for c in safe - visited:
        path = bfs(pos, {c}, safe)
        if path is None: continue
        gain = sum(1 for f in cands if manhattan(f, c) <= 2)
        key = (-gain, len(path))
        if best_key is None or key < best_key: best, best_key = (c, path), key
    return best

def choose_risk(pos, safe, visited, cands, beliefs, actions_left):
    """Choose a single low-risk frontier move only when a return path fits the budget."""
    options = []
    for frontier in safe:
        route = bfs(pos, {frontier}, safe)
        if route is None: continue
        for cell in neighbours(frontier):
            if cell in safe or cell in visited: continue
            p_mine = beliefs.get(cell, {}).get("mine", 1.0)
            p_file = beliefs.get(cell, {}).get("file", 0.0)
            return_path = bfs(cell, {MP}, set(visited) | set(route) | {frontier, cell})
            if return_path is None: continue
            cost = len(route) + 1 + len(return_path) + 1  # move out, step, return, extract
            if actions_left < cost: continue
            expected = (1 - p_mine) * (8 + 25 * p_file) - 50 * p_mine
            if expected <= 0: continue
            options.append((expected, -p_mine, p_file, cell, route, frontier))
    if not options: return None
    _score, _risk, _file, cell, route, frontier = max(options)
    return cell, route, frontier

def run(sim, trace_path="trace.log"):
    tr = open(trace_path, "w")
    def T(*a): print(*a, file=tr, flush=True)
    def sim_path(method, name, fallback):
        resolver = getattr(sim, method, None)
        return resolver(name) if callable(resolver) else fallback
    history_csv = sim_path("data_path", "intel_history.csv", "data/intel_history.csv")
    calibration_csv = sim_path("data_path", "ping_calibration.csv", "data/ping_calibration.csv")
    live_csv = sim_path("map_path", "intel_live.csv", "data/intel_live.csv")
    pings_csv = sim_path("map_path", "sigint_pings.csv", "data/sigint_pings.csv")
    posts_csv = sim_path("map_path", "listening_posts.csv", "data/listening_posts.csv")
    kb = PropKB()
    p = sim.reset()
    step = 0
    while not p["mission_over"]:
        kb.note_tremor(p["pos"], p["tremor"])
        kb.tell(p["pos"], p["tremor"], p["signal"], p["has_file"])
        safe, mines, cands = kb.proven_safe(), kb.proven_mines(), kb.file_candidates()
        T(f"--- step {step} ---")
        T(f"PERCEPT pos={p['pos']} tremor={p['tremor']} signal={p['signal']} has_file={p['has_file']} left={p['actions_left']}")
        T("TELL   ", "; ".join(kb.told[:6]) + (" ..." if len(kb.told) > 6 else ""))
        T(f"ASK     safe={len(safe)} mines={sorted(mines)} file_candidates={len(cands)}{sorted(cands) if len(cands)<=6 else ''}")
        step += 1
        if p["has_file"] and p["pos"] == MP:
            T("ACTION  EXTRACT (carrying file, at MP)"); p = sim.step(("EXTRACT",)); continue
        if p["has_file"]:
            path = bfs(p["pos"], {MP}, kb.visited)           # carry home along visited cells
            why = "carry file home along visited cells"
        else:
            tgt = choose_target(p["pos"], safe, kb.visited, cands)
            path = tgt[1] if tgt else None
            why = f"go to {tgt[0]}: {kb.justify_safe(tgt[0])}" if tgt else ""
            if not path:
                reports = {}
                try:
                    from intel.classifier import train, score_reports
                    model, _metrics = train(history_csv=history_csv)
                    reports = score_reports(model, live_csv=live_csv)
                except (FileNotFoundError, ValueError, KeyError, ImportError):
                    pass
                beliefs = fused_beliefs(kb, reports, live_csv=live_csv,
                                        pings_csv=pings_csv, calibration_csv=calibration_csv,
                                        posts_csv=posts_csv)
                risky = choose_risk(p["pos"], safe, kb.visited, cands, beliefs, p["actions_left"])
                if risky:
                    cell, route, frontier = risky
                    path = route + [cell]
                    why = (f"calculated-risk move to {cell}; frontier={frontier}; "
                           f"P(mine)={beliefs[cell]['mine']:.3f}, P(file)={beliefs[cell]['file']:.3f}; "
                           "sensors/KB facts retained as hard constraints")
                    T(f"RISK    {cell} expected-utility justification: {why}")
        if not path:
            T("ACTION  none - no safe or budget-feasible positive-value risk move"); break
        nxt = path[0]
        if nxt in safe:
            T(f"PROOF   {nxt} is safe: {kb.justify_safe(nxt)}")
        else:
            T(f"PROOF   {nxt} is unproven; selected as the minimum-risk frontier action with budgeted return path")
        T(f"ACTION  MOVE {direction(p['pos'], nxt)}  ({why})")
        p = sim.step(("MOVE", direction(p["pos"], nxt)))
    T(f"END alive={p['agent_alive']} has_file={p['has_file']} last={p['last_result']} actions_left={p['actions_left']}")
    tr.close()
    return p
