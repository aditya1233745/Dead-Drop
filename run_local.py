"""Run on the standalone mock or an organizer practice map A/B."""
import sys
from pathlib import Path
from agent import run
mode = (sys.argv[1].strip().lower() if len(sys.argv) > 1 else "mock")
if mode in {"real", "map_a", "map_b", "a", "b"}:
    if not Path("sim.py").is_file():
        raise SystemExit("Organizer kit is missing sim.py; place it in the project root.")
    from sim import Sim
    map_name = {"real": "map_B", "map_a": "map_A", "a": "map_A",
                "map_b": "map_B", "b": "map_B"}[mode]
    sim = Sim.practice(map_name, kit_dir=str(Path(__file__).resolve().parent))
    trace_path = "trace.log" if map_name == "map_B" else "trace_map_A.log"
else:
    from tools.mock_sim import MockSim
    sim = MockSim(mines={(3,4),(5,2),(6,6)}, file=(4,7))
    trace_path = "trace.log"
result = run(sim, trace_path=trace_path)
print(result)
if hasattr(sim, "summary"):
    print(sim.summary())
