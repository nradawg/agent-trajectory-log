# agent-trajectory-log

An append-only, content-addressed DAG of agent steps. Runs that did the same thing land on the same node, runs that did something different fork, and the projection of a head is the same in every process that reads it.

```ts
import { TrajectoryLog, project, forkPoint, diagnoseScope } from 'agent-trajectory-log';

const log = new TrajectoryLog({
  scope: {
    // In the id. Change any of these and the agent would do something else.
    identity: ['step', 'input', 'model', 'toolSchemaVersion'],
    // Recorded on the node, never hashed into it.
    incidental: ['at', 'requestId'],
  },
});

const plan = log.append({
  fields: {
    step: 'plan',
    input: 'refund policy',
    model: 'claude-opus-4',
    toolSchemaVersion: 3,
    at: new Date().toISOString(),
    requestId: 'req_01hzq4',
  },
  outcome: 'search the policy index',
});

const search = log.append({ parents: [plan.id], fields: { step: 'search', /* ... */ } });

project(log, search.id);
// [ { index: 0, id: 'baf1ed06aa6d…', identity: { step: 'plan', … } },
//   { index: 1, id: 'c23f96f22b3d…', identity: { step: 'search', … } } ]
```

Run the same agent again tomorrow and every `append` comes back `created: false`. The wall-clock times and the request ids are different. The trajectory is not.

## The whole design is one decision, and both ways of getting it wrong are cheap

A node id is a hash of the step's identity fields together with its parents' ids. Everything the library does well or badly follows from which fields are in that set, so the scope is declared once, explicitly, with no defaults and no wildcard. A field the scope does not name stops the append:

```
TrajectoryError: Step field "seed" is not classified by the scope, so this log
cannot tell whether it belongs in the trajectory id. Guessing is destructive in
both directions and silent in both: treating it as identity forks the DAG on
every value it takes, so no two branches share a cached prefix, while treating
it as incidental merges two genuinely different states onto one node, so replay
returns the wrong step and blame points at the wrong ancestor. Add "seed" to
scope.identity if changing it changes what the agent would do next, or to
scope.incidental if it does not…
```

That refusal is the feature. The two failures it prevents look nothing alike.

## Too inclusive: the two runs never met

Leave the timestamp and the provider request id in the identity set and every step is unique by construction:

```ts
const log = new TrajectoryLog({
  scope: { identity: ['step', 'input', 'model', 'toolSchemaVersion', 'at', 'requestId'], incidental: [] },
});

runAgent(log, 'monday');
runAgent(log, 'tuesday');

log.size;             // 10, for a five-step agent run twice
log.roots().length;   // 2
```

The interesting part is what blame says. Two runs of the same agent over the same input are not two branches that diverged late, and they are not two branches that diverged at step one either:

```
TrajectoryError: Heads 4c1f… and 9ab0… share no ancestor, so they are not two
branches of one trajectory but two separate trajectories that happen to live in
the same log. There is no fork point to report and reporting the root of either
one would be a fabrication.
```

Nothing is corrupt. Nothing shares a prefix either, so every cache keyed on a node id misses, and the graph is a fan of parallel chains that will never rejoin. `diagnoseScope` reads the finished log and looks for exactly this:

```
totalNodes 10   suspects [ 'at', 'requestId' ]   nodesIfSuspectsExcluded 5

[high] "at" took a distinct value at every one of its 10 nodes, and its values
       have the shape of an ISO-8601 timestamp. An identity field that never
       repeats forces a fork at every step… Moving it out on its own would still
       leave all 10 nodes, because another identity field is also distinct at
       every node; the suspects have to come out together.
```

Never repeating is necessary evidence and not sufficient evidence, which is why the shape check exists. The `step` field of a five-step plan also never repeats, and moving *that* out of the id is the other mistake, the bad one. So a field is only named as a suspect when its values or its name also look like something a clock or a provider generated, and the diagnosis for a field that never repeats but looks meaningful says so and leaves it alone.

## Too exclusive: nothing errors, which is the problem

Drop the model id from the identity set and two genuinely different states collapse onto one node. There is no exception, no warning and no artefact in the graph. Replay from that id returns a step recorded under a different model, blame attributes it to an ancestor that never ran under those conditions, and the node reports one outcome for two runs that produced different ones.

The only moment this is detectable is the moment it happens: when one node is reached twice and the two visits produced different results. So `append` takes an optional `outcome`, which is never hashed, because it is the thing identity is supposed to determine. Supplying it turns that claim into a checked assertion:

```ts
const log = new TrajectoryLog({ scope: { identity: ['step'], incidental: ['model', 'at'] } });

log.append({ fields: { step: 'ask', model: 'opus',   at: 'a' }, outcome: 'yes' });
log.append({ fields: { step: 'ask', model: 'sonnet', at: 'a' }, outcome: 'no'  });
```

```
TrajectoryError: Trajectory node e1d0034ece55 was reached twice with identical
identity fields but produced two different outcomes (ff4fbaf255ed and
e15fbed75b0b). A trajectory id promises that the same id means the same state,
so this is the log telling you the scope is too exclusive: something that decides
the outcome is being left out of it, and every replay from this node will return
one of the two outcomes arbitrarily while blame attributes both to the same step.
The incidental fields that differ between the two appends are the suspects:
"model". Move whichever of them determines the outcome into scope.identity…
```

The suspect list is the diff of the incidental fields between the two appends, which is why they are recorded rather than discarded. When nothing in the record differs at all, the message says that instead, because then the cause is outside the step entirely: hidden process state, a stateful tool, or sampling.

A refused append leaves the log exactly as it was. For steps that are genuinely nondeterministic, omit `outcome`, or construct the log with `{ onDivergentOutcome: 'record' }` to keep both observations and mark the node `divergent`.

## The projection is a function of the DAG, not of what you observed

`project()` returns identity fields only. Incidental fields differ between observations of the same node, so a projection that included them would return whichever observation happened to be recorded first, and two processes replaying the same id would disagree about what the step was. Excluding a field from the id and then reading it back during replay is the same mistake twice. The raw observations are still on the node when you want the wall-clock time for debugging.

Ordering is depth-first over parents in declared order, emitting a node after its ancestors and never twice. Two other tie-breaks were available and neither is safe. Ordering by insertion makes the projection depend on which of two concurrent workers appended first. Ordering by node id drops an unrelated branch's steps into the middle of a chain. Declared parent order is already part of the id, so it is the only tie-break that is both stable across processes and meaningful to read.

That is also why parent order is hashed: `parents: [a, b]` and `parents: [b, a]` are different nodes. Erasing the order would give one id two legitimate projections, which breaks determinism worse than an extra node does.

Where a DAG has genuinely merged histories, two heads can have more than one maximal common ancestor. `forkPoint` refuses rather than picking one, because the blame it would produce is confidently wrong:

```
TrajectoryError: Heads cb171efb1174 and 0d2b777b8bc2 have 2 maximal common
ancestors (95b335bb74b9, bca651d1b50f) and therefore no single fork point…
Picking one of the candidates would attribute the divergence to a step that is
not where they actually parted.
```

The walk is iterative. A real agent trajectory is thousands of steps long, and a recursive walk overflows the stack somewhere in the low thousands, which surfaces as a crash instead of a diagnosis.

## JSON.stringify is not a canonical encoding

The ids are built from a self-delimiting, type-tagged, key-sorted byte string. Six separate properties of `JSON.stringify` make it unusable here, and each one either splits a node that should be shared or merges two that should not:

- `{a:1,b:2}` and `{b:2,a:1}` serialise differently, so a step assembled by two code paths forks the DAG even though the state is identical.
- `NaN`, `Infinity` and `-Infinity` all serialise to `null`. A step carrying a failed computation would share an id with a step carrying no value.
- `{a: undefined, b: 1}` and `{b: 1}` serialise identically, so dropping a field by accident is indistinguishable from never having had it.
- A `Map` serialises to `{}`, and so does every other `Map`. A `Date` becomes a lossy string, a class instance becomes its enumerable fields.
- Joining values with a separator lets `{"a":"b|c"}` and `{"a|b":"c"}` produce the same bytes. Length prefixes are what make that impossible.
- An unpaired UTF-16 surrogate encodes to U+FFFD, so `"\ud800"` and `"�"` reach one id.

Key order and `-0` are normalised. Everything else in that list is refused with an error, because a repair is a guess about which of two states the caller meant. Normalisation also deep-copies and freezes, so a caller mutating the object it passed cannot change what a node reports without changing the id it is filed under.

The snapshot is the append log itself rather than the derived DAG. Reloading replays every append through the same checks, so an edited field re-derives to a different id and every child that named the old id fails to resolve. There is no separate integrity field to forge.

## Known limitations

**Number formatting is JavaScript's.** Numbers are encoded with the shortest round-trip decimal that `String(n)` produces. Integers and ordinary decimals are safe to reproduce elsewhere, but a port in another language has to match that algorithm exactly or the ids differ for unusual doubles. If you need cross-language ids, encode numbers as strings yourself.

**The too-exclusive check only fires on a repeat.** It needs the same node reached twice, with an `outcome` supplied both times. A scope that is too exclusive in a log where no node is ever revisited is not detectable by this module, and `diagnoseScope` looks only for the opposite mistake. Neither tool proves a scope is right.

**Nondeterministic steps get no verdict.** Sampling above temperature zero makes the outcome check fire on a correct scope. Omitting `outcome` or using `'record'` mode is the answer, and in `'record'` mode the node reports `divergent` rather than telling you whether the scope was at fault.

**`nodesIfExcluded` is an estimate.** It re-derives the DAG with a field removed and counts distinct ids. Collapsing two parents of a merge can leave that merge naming one parent twice, which a real append would refuse; the count does not model that case.

**Classification is top-level only.** A nested object under an identity field is hashed whole. There is no way to mark one key inside it incidental, so flatten the record if you need that granularity.

**Everything is in memory, and each node retains its canonical bytes.** Keeping the encoding is what lets a genuine hash collision be told apart from a dedupe, and it roughly doubles the per-node cost. There is no on-disk or incremental store, and `commonAncestors` walks both ancestor sets in full on every call, so fork analysis is linear in history size rather than incremental.

**`verify()` checks the store against itself.** It re-derives every id from the content it is filed under and confirms every parent resolves. It cannot tell you that a log which is internally perfect was built under the wrong scope.

## Test

```bash
npm install
npm test   # 114 tests: canonical collisions, scope refusals, divergence, projection determinism
```

## License

MIT
