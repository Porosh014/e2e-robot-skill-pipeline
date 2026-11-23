import json, sys
from skill_pipeline.data.libero import LiberoData
from skill_pipeline.tasks import EXPERIMENT_TASKS, SUITE_TASK_INDEX
D=LiberoData(); E=D.episodes
out={"suites":{}, "tasks":[]}
for s,idx in SUITE_TASK_INDEX.items():
    e=E[E.task_index.isin(idx)]
    out["suites"][s]=dict(tasks=len(idx),demos=len(e),frames=int(e.length.sum()),mean_len=round(e.length.mean()),min_len=int(e.length.min()),max_len=int(e.length.max()))
for t in EXPERIMENT_TASKS:
    e=D.episodes_of(t)
    out["tasks"].append(dict(key=t.key,suite=t.suite,sim_id=t.sim_id,task_index=t.task_index,instruction=e.instruction.iloc[0],demos=len(e),mean_len=round(e.length.mean()),challenge=t.challenge))
print(json.dumps(out,indent=1)); json.dump(out,open(sys.argv[1],"w"))
