"""Global execution or confidence-based residency budgets for LoopFill forests.

Confidence is the current draft/suffix path score, not a calibrated probability
of target acceptance. Exact target verification remains mandatory.
"""
from dataclasses import asdict, dataclass, replace
from math import exp, isfinite
from time import perf_counter

from .policies import LoopFill
from .runtime import Lane, Retention


@dataclass(frozen=True)
class ForestConfig:
    cells_per_request: int = 2
    allocation: str = "global"
    priority: str = "probability"
    layout: str = "split"
    prune_nodes: int | None = None
    min_confidence: float = 0.0
    branching: str = "all"
    fork_margin: float = 0.15
    fork_mass: float = 0.5
    wait_top1: float = 0.0
    checkpoints: str = "all"
    suffix_trigger: str = "always"
    suffix_confidence: float = 0.0
    fast_prepare: bool = False
    readout_depths: tuple[int, ...] | None = None
    fast_plan: bool = False
    winner_only_feedback: bool = False
    skip_feedback_confidence: float | None = None
    share_readout_cache: bool = False
    budget_scope: str = "active"
    reserve_root_draft: bool = False
    residency_priority: str = "probability"
    event_accounting: bool = False
    feedback_decay: float | None = None
    reserve_local_budget: bool = False
    borrow_policy: str = "all"
    pause_zero_min_active: int | None = None
    pause_competition_margin: float | None = None
    minimum_candidates: int = 0
    suffix_max_active: int | None = None
    incumbent_compare: bool = False
    incumbent_margin: float | None = None
    incumbent_min_completed: int = 1
    argmax_winner: bool = False
    unit_winner_scores: bool = False
    # Ordered (maximum active requests, candidates per request, branching).
    # Fall back to prune_nodes/branching above the final active-count band.
    active_bands: tuple[tuple[int, int, str], ...] = ()
    # Ouro-only first qualification: (maximum active requests, draft depths).
    # The default readout_depths remains the allocated superset and fallback.
    readout_bands: tuple[tuple[int, tuple[int, ...]], ...] = ()

    def __post_init__(self):
        if (type(self.argmax_winner) is not bool or type(self.unit_winner_scores) is not bool
                or self.argmax_winner and (not self.winner_only_feedback or self.incumbent_compare and not (
                    self.unit_winner_scores and self.incumbent_margin is not None
                    and self.incumbent_min_completed == 0))
                or self.unit_winner_scores and not self.argmax_winner):
            raise ValueError('Argmax/unit controls need exclusive feedback; unit margins must explicitly allow first-loop comparison')
        if self.unit_winner_scores and (
            self.prune_nodes != 3 or self.min_confidence != 1e-300 or self.checkpoints != 'all'
            or self.wait_top1 or self.feedback_decay is not None or self.skip_feedback_confidence is not None
            or self.budget_scope != 'active' or self.reserve_root_draft or self.reserve_local_budget
            or self.residency_priority != 'probability' or self.suffix_trigger != 'always'
            or self.minimum_candidates or self.suffix_max_active is not None or self.share_readout_cache
        ):
            raise ValueError('Unit scores require a complete unary pipeline budget and zero-only pruning')
        if (type(self.incumbent_min_completed) is not int or self.incumbent_min_completed not in (0, 1)
                or self.incumbent_min_completed == 0 and (
                    not self.incumbent_compare or not self.winner_only_feedback)):
            raise ValueError('Early incumbent comparison needs an explicit exclusive-branch control')
        if type(self.incumbent_compare) is not bool or self.incumbent_margin is not None and (
            type(self.incumbent_margin) not in (int, float) or not isfinite(self.incumbent_margin)
            or self.incumbent_margin < 0 or not self.incumbent_compare
        ):
            raise ValueError('Incumbent margin needs an explicit exact comparison and a finite nonnegative gap')
        if self.incumbent_compare and (
            self.branching != 'single' or self.prune_nodes is None or self.active_bands
            or self.feedback_decay is not None
            or self.skip_feedback_confidence is not None or self.wait_top1
        ):
            raise ValueError('Incumbent comparison requires an otherwise ungated bounded single branch')
        bands = self.active_bands
        if (not isinstance(bands,(tuple,list)) or any(
                not isinstance(b,(tuple,list)) or len(b)!=3
                or type(b[0]) is not int or b[0]<1 or type(b[1]) is not int or b[1]<0
                or b[2] not in ('single','all') for b in bands)
                or [b[0] for b in bands]!=sorted({b[0] for b in bands})):
            raise ValueError('Active bands require ordered positive limits and explicit node/branch budgets')
        object.__setattr__(self,'active_bands',tuple(tuple(b) for b in bands))
        depths = self.readout_bands
        if (not isinstance(depths, (tuple, list)) or any(
                not isinstance(b, (tuple, list)) or len(b) != 2
                or type(b[0]) is not int or b[0] < 1
                or not isinstance(b[1], (tuple, list)) or not b[1]
                or any(type(d) is not int or d < 1 for d in b[1])
                or tuple(sorted(set(b[1]))) != tuple(b[1]) for b in depths)
                or [b[0] for b in depths] != sorted({b[0] for b in depths})):
            raise ValueError('Readout bands require ordered active limits and ordered draft checkpoints')
        object.__setattr__(self, 'readout_bands', tuple((b[0], tuple(b[1])) for b in depths))
        if depths and (self.prune_nodes is None or self.checkpoints != 'all'
                or self.share_readout_cache or self.incumbent_compare or self.argmax_winner
                or self.skip_feedback_confidence is not None or self.wait_top1):
            raise ValueError('Readout bands require bounded ungated Ouro checkpoints without shared coda')
        if bands and (self.branching!='single' or self.wait_top1 or self.feedback_decay is not None
                      or self.winner_only_feedback or self.skip_feedback_confidence is not None
                      or self.suffix_trigger!='always' or self.residency_priority!='probability'):
            raise ValueError('Active bands require an otherwise ungated single-branch base')
        if (type(self.minimum_candidates) is not int or self.minimum_candidates < 0
                or self.suffix_max_active is not None and (
                    type(self.suffix_max_active) is not int or self.suffix_max_active < 1)):
            raise ValueError('Load control needs a nonnegative candidate floor and positive active threshold')
        if (self.minimum_candidates or self.suffix_max_active is not None or bands) and (
            self.prune_nodes is None or self.budget_scope != 'active'
            or self.reserve_root_draft or self.reserve_local_budget
        ):
            raise ValueError('Load control requires active residency without additional reservation policies')
        if self.pause_zero_min_active is not None and (
            type(self.pause_zero_min_active) is not int or self.pause_zero_min_active < 1
            or self.prune_nodes is None or self.min_confidence != 0
            or self.budget_scope != 'active' or self.residency_priority != 'probability'
            or self.active_bands
        ):
            raise ValueError('Zero-score pausing requires bounded active probability residency with a zero pruning floor')
        if self.pause_competition_margin is not None and (
            type(self.pause_competition_margin) not in (int,float)
            or not isfinite(self.pause_competition_margin) or self.pause_competition_margin < 0
            or self.pause_zero_min_active is None
        ):
            raise ValueError('Competition pausing needs a finite nonnegative gap and bounded pause residency')
        if type(self.cells_per_request) is not int or self.cells_per_request < 1:
            raise ValueError("Forest must reserve at least one exact cell per request")
        if self.allocation not in ("global", "independent"):
            raise ValueError("Unknown Forest allocation")
        if self.budget_scope not in ("active", "capacity") or (
            self.budget_scope == "capacity" and self.prune_nodes is None
        ):
            raise ValueError("Capacity recycling requires bounded confidence residency")
        if type(self.reserve_root_draft) is not bool or self.reserve_root_draft and (
            type(self.prune_nodes) is not int or self.prune_nodes < 1 or self.allocation != "global"
        ):
            raise ValueError("A root draft floor requires at least one global candidate per request")
        if self.priority not in ("probability", "remaining"):
            raise ValueError("Unknown Forest priority")
        if type(self.reserve_local_budget) is not bool or self.reserve_local_budget and (
            type(self.prune_nodes) is not int or self.prune_nodes < 1 or self.allocation != "global"
            or self.budget_scope != "active" or self.residency_priority != "probability"
            or self.reserve_root_draft
        ):
            raise ValueError("Local quota borrowing requires an active global probability budget without a root floor")
        if self.borrow_policy not in ('all', 'positive', 'lagging', 'lagging_positive') or (
            self.borrow_policy != 'all' and not self.reserve_local_budget
        ):
            raise ValueError('Borrow gates require a local quota and a known borrowing policy')
        if self.residency_priority not in ("probability", "remaining", "lagging", "lagging_ties") or (
            self.residency_priority != "probability"
            and (self.prune_nodes is None or self.reserve_root_draft)
        ):
            raise ValueError("Remaining-work residency requires bounded pruning without a root draft floor")
        if self.layout not in ("split", "tree"):
            raise ValueError("Unknown Forest physical layout")
        if self.branching not in ("all", "single", "margin") or self.checkpoints not in ("all", "last"):
            raise ValueError("Unknown Forest generation control")
        if self.suffix_trigger not in ("always", "draft"):
            raise ValueError("Unknown suffix trigger")
        if type(self.fast_prepare) is not bool or type(self.fast_plan) is not bool:
            raise ValueError("Host fast paths must be explicit booleans")
        if type(self.share_readout_cache) is not bool:
            raise ValueError('Shared readout cache must be an explicit boolean')
        if type(self.event_accounting) is not bool:
            raise ValueError('Event accounting must be an explicit boolean')
        if self.feedback_decay is not None and (
            type(self.feedback_decay) not in (int, float) or not isfinite(self.feedback_decay)
            or not 0 < self.feedback_decay < 1 or self.prune_nodes is None or self.winner_only_feedback
        ):
            raise ValueError('Feedback memory requires bounded residency, decay in (0, 1), and no winner-only gate')
        if self.readout_depths is not None:
            depths = self.readout_depths
            if (not isinstance(depths, (tuple, list)) or not depths
                    or any(type(d) is not int or d < 1 for d in depths)
                    or tuple(sorted(set(depths))) != tuple(depths) or self.prune_nodes is None):
                raise ValueError("Explicit readout depths require ordered checkpoints and bounded residency")
            object.__setattr__(self, "readout_depths", tuple(depths))
        if any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1
               for v in (self.fork_margin, self.fork_mass, self.wait_top1, self.suffix_confidence)):
            raise ValueError("Generation gates require finite probability thresholds")
        if self.suffix_trigger == "always" and self.suffix_confidence:
            raise ValueError("A suffix confidence threshold requires the draft trigger")
        if self.prune_nodes is None and (self.branching != "all" or self.wait_top1
                                        or self.checkpoints != "all" or self.suffix_trigger != "always"):
            raise ValueError("Generation controls require bounded confidence residency")
        if (type(self.min_confidence) not in (int, float) or not isfinite(self.min_confidence)
                or not 0 <= self.min_confidence <= 1
                or (self.prune_nodes is None and self.min_confidence)):
            raise ValueError("Confidence thresholds require a bounded pruning policy")
        if (type(self.winner_only_feedback) is not bool or self.winner_only_feedback
                and (self.branching != "single" or self.prune_nodes is None or self.min_confidence <= 0)):
            raise ValueError("Winner-only feedback needs single branches and a positive pruning floor")
        if self.skip_feedback_confidence is not None and (
            type(self.skip_feedback_confidence) not in (int, float)
            or not isfinite(self.skip_feedback_confidence)
            or not 0 < self.skip_feedback_confidence <= 1
            or self.branching != "single" or self.prune_nodes is None
        ):
            raise ValueError("Conditional feedback needs a bounded single branch and confidence in (0, 1]")
        if self.prune_nodes is not None and (
            type(self.prune_nodes) is not int or self.prune_nodes < 0
            or self.cells_per_request != self.prune_nodes + 1 or self.priority != "probability"
        ):
            raise ValueError("Confidence pruning advances all survivors within its root-plus-node budget")


class ForestTree(LoopFill):
    """LoopFill candidates with accounting that includes rejected and tail work."""

    def __init__(self, *args, defer_pruning=False, generation=None, fast_plan=False,
                 share_readout_cache=False, event_accounting=False, **kwargs):
        self.defer_pruning = defer_pruning
        self.generation = generation
        self.fast_plan = fast_plan
        self.share_readout_cache = share_readout_cache
        self.event_accounting = event_accounting
        self._accounted_commit = None
        self._queried_candidates = set()
        self._draft_feedback = {}
        self._memory_supported = set()
        self._incumbent_comparisons = {}
        self.incumbent_events = []
        self._incumbent_pending = {}
        self.incumbent_feedback = dict(reads=0, stale=0, agreements=0, disagreements=0,
                                       held=0, allowed=0, invested_loops_at_hold=0,
                                       gap_below_margin=0, gap_at_margin=0, gap_above_margin=0)
        self.feedback_memory = dict(updates=0, eligible_edges=0, raised_edges=0,
                                    raised_zero_edges=0, raised_computed_edges=0,
                                    matched_children=0, matched_progress=0)
        self.readout_gates = {}
        super().__init__(*args, **kwargs)
        if generation is not None and generation.unit_winner_scores:
            # A unit weight is an explicit structural marker, not a probability.
            # Request only the argmax, avoiding softmax/Top2 and its host packing.
            self.topk = 0
        self.account_suffix_work = bool(self.suffix_budget)
        self.executed_cells = self.committed_cells = self.discarded_cells = 0
        self.generation_counts = {}
        self.suffix_counts = dict(queries=0, created=0, skipped_root_queries=0, eligible=0,
                                  below_threshold=0, triggered=0, matched_children=0, matched_progress=0,
                                  executed=0, committed=0, discarded=0)
        original_hook = self._commit_hook

        def on_commit(root, token):
            if self._incumbent_pending:
                for event in self._incumbent_pending.pop(root.key, ()):
                    event['target_token'] = token
            if original_hook is not None:
                original_hook(root, token)
            if self.event_accounting:
                # GreedyPipeline calls this immediately before removing the
                # verified root. _retain must not also charge it as discarded.
                if self._accounted_commit is not None:
                    raise RuntimeError('Previous accounted commit was not retired')
                self._accounted_commit = root.key
                self.committed_cells += root.completed
                if self._suffix_origin(root):
                    self.suffix_counts['committed'] += root.completed
            child = self.nodes.get(root.children.get(token))
            has_next = len(self.output) + 1 < self.request.max_new_tokens and token not in self.request.eos_ids
            if has_next and self._suffix_origin(child):
                self.suffix_counts["matched_children"] += 1
                self.suffix_counts["matched_progress"] += child.completed
            if has_next and child is not None and child.key in self._memory_supported:
                # This is an observed match of a previously supported child,
                # not proof that it would have been evicted without memory.
                self.feedback_memory['matched_children'] += 1
                self.feedback_memory['matched_progress'] += child.completed
        self._commit_hook = on_commit

    def plan(self):
        if not self.fast_plan:
            return self._gate_feedback(super().plan())
        if self.stop is not None:
            return ()
        # Retention leaves exactly the root-reachable nodes. Lane construction
        # uses position/ID order, never path tuples or confidence products.
        # Keep confidence traversal in prepare(), where scores affect selection.
        lanes = []
        for node in sorted(self.nodes.values(), key=lambda node: (node.position, node.key)):
            if node.completed >= self.depth:
                continue
            end = node.completed + 1
            readout = "target" if end == self.depth else "draft" if end in self.draft_depths else None
            sampling = self.request.sampling
            draw = (sampling.draw(node.position + 1 - len(self.request.prompt))
                    if sampling is not None and readout == "target" else None)
            lanes.append(Lane(node.key, node.parent, node.position, node.token, node.completed,
                              readout, self.topk if readout == "draft" else 1, sample=draw))
        return self._gate_feedback(tuple(lanes))

    def _gate_feedback(self, lanes):
        threshold = self.generation.skip_feedback_confidence if self.generation else None
        compare = self.generation is not None and self.generation.incumbent_compare
        if threshold is None and not compare:
            return lanes
        self._incumbent_comparisons.clear()
        advancing = {lane.key for lane in lanes} if compare and self.generation.incumbent_min_completed == 0 else ()
        selected = []
        for lane in lanes:
            previous = self._draft_feedback.get(lane.key)
            # Only omit an optional later readout. A pruned winning child needs
            # a new proposal opportunity even if its old prediction was sure.
            if (threshold is not None and lane.readout == "draft" and previous is not None
                    and previous[2] < lane.loop + 1 and previous[1] >= threshold
                    and previous[0] in self.nodes[lane.key].children):
                lane = replace(lane, readout=None, topk=1)
            if compare and lane.readout == 'draft':
                node = self.nodes[lane.key]
                if len(node.children) == 1:
                    child = self.nodes[next(iter(node.children.values()))]
                    # The original control requires prior work. The explicit
                    # early control may compare a child scheduled to run its
                    # first loop now; feedback must confirm it actually ran.
                    if (child.completed >= self.generation.incumbent_min_completed
                            and (child.completed > 0 or child.key in advancing)):
                        lane = replace(lane, compare_token=child.token)
                        self._incumbent_comparisons[lane.key] = (child.key, lane.loop + 1, child.completed)
            selected.append(lane)
        return tuple(selected)

    @staticmethod
    def _suffix_origin(node):
        return node is not None and node.origin is not None and node.origin[0] == "suffix"

    def _retain(self, keep):
        if self.event_accounting:
            for key, node in self.nodes.items():
                if key not in keep and key != self._accounted_commit:
                    self.discarded_cells += node.completed
                    if self._suffix_origin(node):
                        self.suffix_counts['discarded'] += node.completed
            if self._accounted_commit is not None:
                if self._accounted_commit in keep or self._accounted_commit not in self.nodes:
                    raise RuntimeError('Accounted commit must leave its speculative tree')
                self._accounted_commit = None
        super()._retain(keep)
        self._queried_candidates.intersection_update(self.nodes)
        if self._incumbent_pending:
            for key in self._incumbent_pending.keys() - self.nodes.keys():
                for event in self._incumbent_pending.pop(key):
                    event['parent_discarded_before_target'] = True
        if self._memory_supported:
            self._memory_supported.intersection_update(self.nodes)
        if self._draft_feedback:
            self._draft_feedback = {k: v for k, v in self._draft_feedback.items() if k in self.nodes}

    def _on_root(self):
        if self.generation is not None and self.generation.suffix_trigger == "draft":
            if self.budget and self.suffix_budget and self._candidate_allowed(self.nodes[self.root]):
                self.suffix_counts["skipped_root_queries"] += 1
            self._prune()
        else:
            super()._on_root()

    def _retrieve(self, node):
        if not self.budget or not self.suffix_budget or not self._candidate_allowed(node):
            return
        before = self._next_node
        super()._retrieve(node)
        self.suffix_counts["queries"] += 1
        self.suffix_counts["created"] += self._next_node - before
        # Node IDs are monotonically allocated and _retrieve never prunes.
        # Mark only genuinely new suffix states; an existing shallow state
        # is not retroactively credited to retrieval.
        for i in range(before, self._next_node):
            self.nodes[(self.request.request_id, i)].origin = ("suffix", None, None)

    def _shallow(self, node, readout):
        if self.generation is None:
            return super()._shallow(node, readout)
        if not self.budget or not self._candidate_allowed(node):
            return
        unit = self.generation.unit_winner_scores
        if unit and readout.top:
            raise ValueError('Unit-score readouts must not request normalized Top2')
        top = ((readout.token, 1.0),) if unit else readout.top
        count = 1 if unit else 2
        if (len(top) != count or len(dict(top)) != count
                or any(not isfinite(p) or not 0 <= p <= 1 for _, p in top)
                or count == 2 and top[0][1] < top[1][1] or sum(p for _, p in top) > 1.000001):
            raise ValueError("Generation gates need ordered full-vocabulary Top-2 probabilities")
        if self.generation.argmax_winner:
            # The argmax is a maximizer of the same logits used by softmax.
            # If Top2 omits it in a tie, its probability equals the maximum.
            # This paired control deliberately fixes proposal tie handling
            # before removing the normalized scores.
            top = ((readout.token, top[0][1]),)
        comparison = (self._incumbent_comparisons.pop(node.key, None)
                      if self.generation.incumbent_compare else None)
        if comparison is not None:
            stats = self.incumbent_feedback
            stats['reads'] += 1
            key, checkpoint, invested = comparison
            if (node.completed != checkpoint or len(node.children) != 1
                    or next(iter(node.children.values())) != key or key not in self.nodes
                    or self.nodes[key].completed < 1):
                stats['stale'] += 1
            else:
                child = self.nodes[key]
                gap = readout.advantage
                if gap is None or not isfinite(gap) or gap < 0:
                    raise ValueError('Incumbent comparison requires the exact finite nonnegative logit gap')
                if top[0][0] == child.token:
                    stats['agreements'] += 1
                else:
                    stats['disagreements'] += 1
                    margin = self.generation.incumbent_margin
                    threshold = .125 if margin is None else margin
                    bucket = ('below' if gap < threshold else 'at' if gap == threshold else 'above')
                    stats['gap_' + bucket + '_margin'] += 1
                    held = margin is not None and gap < margin
                    event = dict(parent=node.key, child=key, checkpoint=checkpoint,
                                 old_token=child.token, new_token=top[0][0], gap=gap,
                                 diagnostic_margin=threshold,
                                 old_top2_rank=next((i for i, (token, _) in enumerate(top, 1)
                                                    if token == child.token), None),
                                 child_loops_at_plan=invested, child_loops_at_readout=child.completed,
                                 held=held, target_token=None, parent_discarded_before_target=False)
                    self.incumbent_events.append(event)
                    self._incumbent_pending.setdefault(node.key, []).append(event)
                    if held:
                        # One readout only: no permanent immunity from
                        # ordinary budget pruning or exact target rerooting.
                        stats['held'] += 1
                        stats['invested_loops_at_hold'] += child.completed
                        return
                    stats['allowed'] += 1
        # A deeper draft is only feedback, never a correctness certificate.
        # This opt-in control removes support for an older winner even when
        # it remains Top-2. Target verification still determines every commit.
        probabilities = dict(top[:1] if self.generation.winner_only_feedback else top)
        cfg = self.generation
        decay = cfg.feedback_decay
        if decay is not None:
            self.feedback_memory['updates'] += 1
        # Update existing edges even when no NEW shallow branch is allowed.
        # A later prediction is feedback, not a target correctness certificate.
        for token, key in node.children.items():
            child = self.nodes[key]
            score = probabilities.get(token, 0.0)
            if decay is not None and child.shallow_seen:
                # Only earlier draft-supported edges carry memory. A suffix
                # frequency alone is not a historical draft probability.
                self.feedback_memory['eligible_edges'] += 1
                decayed = decay * child.weight
                if decayed > score:
                    self.feedback_memory['raised_edges'] += 1
                    self.feedback_memory['raised_zero_edges'] += score == 0
                    self.feedback_memory['raised_computed_edges'] += child.completed > 0
                    self._memory_supported.add(key)
                    score = decayed
            child.weight = score
        if cfg.skip_feedback_confidence is not None:
            self._draft_feedback[node.key] = (top[0][0], top[0][1], node.completed)
        width = 2
        if top[0][1] < cfg.wait_top1 and node.completed < self.draft_depths[-1]:
            width = 0
        elif cfg.branching == "single":
            width = 1
        elif cfg.branching == "margin":
            width = 2 if (top[0][1] - top[1][1] <= cfg.fork_margin
                          and top[0][1] + top[1][1] >= cfg.fork_mass) else 1
        counts = self.generation_counts.setdefault(node.completed, dict(wait=0, extend=0, fork=0,
                                                                       proposed=0, created=0))
        counts[("wait", "extend", "fork")[width]] += 1
        counts["proposed"] += width
        before = self._next_node
        new_shallow = []
        proposed_children = []
        for rank, (token, probability) in enumerate(top[:width], 1):
            origin = ("shallow", node.completed, rank) if self.emissions is not None else None
            child = self._new(token, node, probability, origin=origin)
            if origin is not None:
                self._record_proposal(child)
            if not child.shallow_seen:
                child.shallow_seen = True
                new_shallow.append(child.key)
            proposed_children.append((child.key, probability))
        self._prune()
        if self.requery:
            if cfg.suffix_trigger == "draft":
                for key, probability in proposed_children:
                    child = self.nodes.get(key)
                    if (child is None or key in self._queried_candidates or not self.suffix_budget
                            or not self._candidate_allowed(child)):
                        continue
                    self.suffix_counts["eligible"] += 1
                    if probability < cfg.suffix_confidence:
                        self.suffix_counts["below_threshold"] += 1
                        continue
                    self.suffix_counts["triggered"] += 1
                    self._queried_candidates.add(key)
                    self._retrieve(child)
            else:
                for key in new_shallow:
                    if key in self.nodes:
                        self._retrieve(self.nodes[key])
            self._prune()
        counts["created"] += self._next_node - before

    def _prune(self):
        if not self.defer_pruning:
            super()._prune()

    def keep(self, keys):
        removed = self.nodes.keys() - keys
        # These are actually executed cells, including work on now-evicted
        # candidates. Virtual, never-executed proposals have zero work.
        if not self.event_accounting:
            self.discarded_cells += sum(self.nodes[key].completed for key in removed)
            self.suffix_counts["discarded"] += sum(self.nodes[key].completed for key in removed
                                                   if self._suffix_origin(self.nodes[key]))
        self._retain(keys)
        return removed

    def step(self, lanes, readouts):
        if self.generation and self.generation.skip_feedback_confidence is not None:
            for lane in lanes:
                end = lane.loop + 1
                if end in self.draft_depths:
                    counts = self.readout_gates.setdefault(end, dict(eligible=0, executed=0, skipped=0))
                    counts['eligible'] += 1
                    counts['executed' if lane.readout == 'draft' else 'skipped'] += 1
        if self.event_accounting:
            # Only actually executed lanes count, including paused/resumed and
            # suffix nodes. Commit and eviction hooks account for their exit.
            self.executed_cells += len(lanes)
            if self.account_suffix_work:
                self.suffix_counts['executed'] += sum(self._suffix_origin(self.nodes[lane.key]) for lane in lanes)
            return super().step(lanes, readouts)
        before = dict(self.nodes)  # Keep references across commit and local pruning.
        delta = super().step(lanes, readouts)
        self.executed_cells += len(lanes)
        self.committed_cells += sum(before[key].completed for key in delta.verified)
        self.discarded_cells += sum(before[key].completed for key in delta.discarded)
        self.suffix_counts["executed"] += sum(self._suffix_origin(before[lane.key]) for lane in lanes)
        self.suffix_counts["committed"] += sum(before[key].completed for key in delta.verified
                                               if self._suffix_origin(before[key]))
        self.suffix_counts["discarded"] += sum(before[key].completed for key in delta.discarded
                                               if self._suffix_origin(before[key]))
        return delta

    def work(self):
        return dict(executed=self.executed_cells, committed=self.committed_cells,
                    discarded=self.discarded_cells,
                    outstanding=sum(node.completed for node in self.nodes.values()))

    def step_quiet(self, lanes, iterations):
        delta = super().step_quiet(lanes, iterations)
        self.executed_cells += len(lanes) * iterations
        if self.account_suffix_work:
            self.suffix_counts['executed'] += iterations * sum(
                self._suffix_origin(self.nodes[lane.key]) for lane in lanes)
        return delta


class ForestController:
    """B2/B3 controls: exact roots first, then dependency-ready speculative cells.

    `remaining` ranks by path-score / remaining loop passes. This is explicitly
    a heuristic for future work, not a claim that sunk computation is a reward
    or that shallow softmax scores are calibrated target-acceptance probabilities.
    """

    tree_type = ForestTree

    def __init__(self, depth, draft_depths, *, config=None, loopfill=None, batch_capacity=None):
        self.config = config or ForestConfig()
        if self.config.budget_scope == "capacity" and (
            type(batch_capacity) is not int or batch_capacity < 1
        ):
            raise ValueError("Capacity recycling needs the declared maximum active batch")
        self.batch_capacity = batch_capacity if self.config.budget_scope == "capacity" else None
        self.cell_capacity = (self.batch_capacity * self.config.cells_per_request
                              if self.batch_capacity is not None else None)
        self.depth = depth
        self.draft_depths = self.config.readout_depths or tuple(draft_depths)
        if (not self.draft_depths or tuple(sorted(set(self.draft_depths))) != self.draft_depths
                or any(type(d) is not int or not 0 < d < depth for d in self.draft_depths)):
            raise ValueError("Forest readout checkpoints must be strictly inside the target depth")
        if self.config.readout_bands and (depth != 4 or any(
                not set(ds) <= set(self.draft_depths) for _, ds in self.config.readout_bands)):
            raise ValueError('Readout bands currently require Ouro T4 and allocated checkpoint subsets')
        if self.config.incumbent_compare and (depth != 4 or self.draft_depths != (1, 2, 3)
                                              or self.config.checkpoints != 'all'):
            raise ValueError('Incumbent comparison is an Ouro T4 R1/R2/R3 experiment')
        if self.config.checkpoints == "last":
            self.draft_depths = self.draft_depths[-1:]
        self.generation = (self.config if self.config.branching != "all" or self.config.wait_top1
                           or self.config.suffix_trigger != "always" or self.config.feedback_decay is not None else None)
        self.loopfill = dict(loopfill or {})
        if self.config.argmax_winner and (depth != 4 or self.draft_depths != (1, 2, 3)):
            raise ValueError('Argmax readout controls are an Ouro T4 R1/R2/R3 experiment')
        if self.config.unit_winner_scores and self.loopfill.get('suffix_budget', 4) != 0:
            raise ValueError('Unit-score pipelines cannot retrieve additional suffix branches')
        if self.generation is not None and (not self.draft_depths or self.loopfill.get("topk", 2) != 2):
            raise ValueError("Generation gates require draft checkpoints and Top-2 readout")
        self.trees = {}
        self.steps = self.selected_cells = self.eligible_cells = 0
        self.paused_node_steps = self.resumed_nodes = 0
        self.planning_seconds = 0.0
        self._paused = set()
        self.zero_pause = dict(active_steps=0, new_pause_events=0, paused_cells=0,
                               resumed_nodes=0, resume_progress=0)
        self.competition_pause = dict(passes=0,positive_node_steps=0,rejected_positive_node_steps=0,trace=[])
        self.pruning_seconds = 0.0
        self.proposed_node_steps = self.kept_node_steps = self.pruned_nodes = 0
        self.pruned_computed_nodes = 0
        self.pruning_trace = []
        self.max_request_candidates = 0
        self.unpruned_prepares = 0
        self.root_draft = dict(selection_passes=0, eligible_request_steps=0,
                               lost_request_steps=0, protected_request_steps=0)
        # Only actual selection passes, excluding keep-all/quiet fast paths.
        self.borrowing_selection = dict(passes=0, budget=0, reserved=0, borrowed=0,
                                        recipients=0, unused=0)
        self.borrowing_gates = dict(considered=0, rejected=0, rejected_nonpositive=0,
                                   rejected_ahead=0, accepted=0, accepted_nonpositive=0, accepted_ahead=0)

        self.lagging_priority = dict(passes=0, unequal_passes=0, candidates=0, downweighted=0)
        if self.config.residency_priority == 'lagging_ties':
            self.lagging_priority['zero_rank_candidates'] = 0
        self.load_control = dict(logical_prepares=0, suffix_enabled_prepares=0, transitions=[])
        self.depth_control = dict(logical_prepares=0, transitions=[])
        self._band_generations = {branch: replace(self.config,branching=branch,active_bands=())
                                  for branch in {b[2] for b in self.config.active_bands}}

    def make_policy(self, request):
        options = dict(self.loopfill)
        if self.config.suffix_max_active is not None:
            # Admission alone does not yet know the full active batch. Defer
            # the initial lookup to the first common prepare boundary.
            options['suffix_budget'] = 0
        policy = self.tree_type(request, self.depth, self.draft_depths,
                            defer_pruning=self.config.prune_nodes is not None,
                            generation=self.generation, fast_plan=self.config.fast_plan,
                            share_readout_cache=self.config.share_readout_cache,
                            event_accounting=self.config.event_accounting, **options)
        self.trees[request.request_id] = policy
        # Disabling future retrieval must not hide work on retained copied
        # states when new arrivals raise the active count again.
        policy.account_suffix_work = bool(self.loopfill.get('suffix_budget', 4))
        return policy

    def _borrow_allows_all(self, policies, sizes):
        """Prove keep-all is still legal, including after progress/score changes."""
        mode=self.config.borrow_policy
        if mode == 'all':
            return True
        borrowers=[i for i,n in enumerate(sizes) if n > self.config.prune_nodes]
        if not borrowers:
            return True
        if 'lagging' in mode:
            remaining=[p.request.max_new_tokens-len(p.output) for p in policies]
            longest=max(remaining)
            if any(remaining[i] != longest for i in borrowers):
                return False
        # If a tree exceeds N, any zero-score node sorts outside the local
        # Top-N (or at least one such node does). Keep-all then violates the
        # positive-only borrowing rule, even when the global budget is idle.
        return ('positive' not in mode or all(score > 0 for i in borrowers
                for node,_,score in policies[i]._walk() if node.key != policies[i].root))

    def _active_rule(self, active):
        for limit, nodes, branching in self.config.active_bands:
            if active <= limit:
                return nodes, branching
        return self.config.prune_nodes, self.config.branching

    def _budget(self, active, step=None):
        if self.cell_capacity is None:
            nodes, _ = self._active_rule(active)
            budget = max(nodes * active, self.config.minimum_candidates)
        else:
            if active > self.batch_capacity:
                raise ValueError("Live requests exceed the declared capacity")
            budget = self.cell_capacity - active
        base, extra = divmod(budget, active)
        step = self.steps if step is None else step
        limits = [base + ((i-step) % active < extra) for i in range(active)]
        return budget, limits

    def _load_enabled(self, active):
        threshold = self.config.suffix_max_active
        return bool(self.loopfill.get('suffix_budget', 4)) and (threshold is None or active <= threshold)

    def _record_load(self, active, budget, extra=1):
        if not (self.config.minimum_candidates or self.config.suffix_max_active is not None or self.config.active_bands):
            return
        enabled = self._load_enabled(active)
        state = dict(active=active, budget=budget, suffix_enabled=enabled)
        if self.config.active_bands:
            state['branching'] = self._active_rule(active)[1]
        trace = self.load_control['transitions']
        if not trace or any(trace[-1][k] != v for k,v in state.items()):
            trace.append(dict(step=self.steps, **state))
        self.load_control['logical_prepares'] += extra
        self.load_control['suffix_enabled_prepares'] += extra * enabled

    def prepare(self, policies):
        """Globally prune after draft feedback, before allocating the next KV rows."""
        if self.config.prune_nodes is None:
            return Retention()
        if not policies:
            raise ValueError("Confidence pruning requires active policies")
        begin = perf_counter()
        if any(p.root is None or p.stop is not None for p in policies):
            raise ValueError("Confidence pruning needs a live exact root for every request")
        active = len(policies)
        budget, limits = self._budget(active)
        if self.config.readout_bands:
            depths = next((ds for maximum, ds in self.config.readout_bands if active <= maximum),
                          self.draft_depths)
            # Only future lanes change. Existing nodes retain hidden/KV and
            # completed depth; neither replay nor synthetic draft feedback.
            for p in policies:
                p.draft_depths = depths
            trace = self.depth_control['transitions']
            if not trace or trace[-1]['active'] != active or trace[-1]['draft_depths'] != depths:
                trace.append(dict(step=self.steps, active=active, draft_depths=depths))
            self.depth_control['logical_prepares'] += 1
        if self.config.active_bands:
            branching = self._active_rule(active)[1]
            generation = self._band_generations.get(branching,self.generation)
            for p in policies:
                p.generation = generation
        if self.config.suffix_max_active is not None:
            suffix_budget = self.loopfill.get('suffix_budget', 4) if self._load_enabled(active) else 0
            for p in policies:
                before = p.suffix_budget
                p.suffix_budget = suffix_budget
                if not before and suffix_budget:
                    # A live root becomes eligible now. Lookup and proposal
                    # work remain inside the measured prepare boundary.
                    p._retrieve(p.nodes[p.root])
        self._record_load(active, budget)
        if self.config.fast_prepare:
            # Trees are ancestor-closed by construction/retention. If every
            # live candidate fits, sorting and rebuilding those same trees
            # cannot change selection. Preserve the sampled cutoff evidence.
            sizes = [len(p.nodes)-1 for p in policies]
            total = sum(sizes)
            fits = (total <= budget if self.config.allocation == "global"
                    else all(size <= limit for size, limit in zip(sizes, limits)))
            if fits and self._passes_floor(policies) and self._borrow_allows_all(policies, sizes):
                self.proposed_node_steps += total
                self.kept_node_steps += total
                self.max_request_candidates = max(self.max_request_candidates, *sizes)
                self.unpruned_prepares += 1
                if self.steps % 16 == 0:
                    cutoff = min((score for p in policies for node, _, score in p._walk()
                                  if node.key != p.root), default=None)
                    self.pruning_trace.append(dict(step=self.steps, budget=budget, kept=total, cutoff=cutoff,
                        per_request={p.request.request_id:n for p,n in zip(policies,sizes)}))
                self.pruning_seconds += perf_counter()-begin
                return Retention()
        candidates = []
        keep = {p.root for p in policies}
        counts = [0] * len(policies)
        remaining_outputs = None
        if self.config.residency_priority in ('lagging', 'lagging_ties'):
            remaining_outputs = [p.request.max_new_tokens-len(p.output) for p in policies]
            if min(remaining_outputs) < 1:
                raise ValueError('Lagging ranking requires unfinished live requests')
            longest_output_budget = max(remaining_outputs)
            self.lagging_priority['passes'] += 1
            self.lagging_priority['unequal_passes'] += len(set(remaining_outputs)) > 1
        for index, p in enumerate(policies):
            tie = (index - self.steps) % len(policies)
            for node, path, score in p._walk():
                if node.key != p.root:
                    rank = score
                    if self.config.residency_priority == "remaining":
                        if not 0 <= node.completed < self.depth or node.completed > p.nodes[node.parent].completed:
                            raise ValueError("Remaining-work ranking requires unfinished causal candidates")
                        rank /= self.depth - node.completed
                    elif remaining_outputs is not None:
                        rank *= remaining_outputs[index] / longest_output_budget
                        self.lagging_priority['candidates'] += 1
                        self.lagging_priority['downweighted'] += remaining_outputs[index] < longest_output_budget
                    # Retain the raw path score separately: confidence floors
                    # and reported cutoffs do not use the cost-adjusted rank.
                    depth_tie = len(path)
                    if self.config.residency_priority == 'lagging_ties':
                        # Multiplication cannot distinguish zero-confidence candidates.
                        # Break equal ranks using CURRENT remaining budgets before
                        # lexical token paths; ancestry remains ordered within a request.
                        depth_tie = (-remaining_outputs[index], len(path))
                        self.lagging_priority['zero_rank_candidates'] += score == 0
                    candidates.append((-rank, depth_tie, path, tie, index, node.key, node.parent, score))
        self.proposed_node_steps += len(candidates)
        candidates.sort()
        first = {}
        for candidate in candidates:
            _, _, _, _, index, key, parent, score = candidate
            if score < self.config.min_confidence:
                continue
            if parent == policies[index].root and index not in first:
                first[index] = candidate
        chosen = 0
        cutoff = None
        protected = []
        if self.config.reserve_root_draft:
            # Protect the best available direct continuation of each exact
            # root. Remaining candidates still compete across requests.
            # The floor uses existing proposals, never target/future tokens.
            for index, candidate in first.items():
                _, _, _, _, _, key, _, score = candidate
                keep.add(key)
                counts[index] = 1
                chosen += 1
                cutoff = score if cutoff is None else min(cutoff, score)
                protected.append(policies[index].request.request_id)
        reserved = None
        if self.config.reserve_local_budget:
            # First reproduce independent Top-N on each CURRENT tree. The
            # global score order restricted to a request is its local order;
            # nonincreasing path scores put ancestors before descendants.
            # Borrowed branches can change later trees, so this is not a
            # guarantee about the independent algorithm's future trajectory.
            for _, _, _, _, index, key, parent, score in candidates:
                if (counts[index] >= limits[index] or score < self.config.min_confidence
                        or parent not in keep):
                    continue
                keep.add(key)
                counts[index] += 1
                chosen += 1
                cutoff = score if cutoff is None else min(cutoff, score)
            reserved = counts.copy()
        remaining = ([p.request.max_new_tokens-len(p.output) for p in policies]
                     if reserved is not None else None)
        longest_remaining = max(remaining) if remaining is not None else None
        borrowed_min = [None]*active
        # With a local floor, only the unused part of N * active can move
        # across requests. Reuse the same order and preserve ancestor closure.
        for _, _, _, _, index, key, parent, score in candidates:
            if chosen >= budget:
                break
            if score < self.config.min_confidence:
                continue
            if self.config.allocation == "independent" and counts[index] >= limits[index]:
                continue
            # A child has no higher path score or completed depth than its
            # parent, so either rank preserves ancestor order. Explicit closure
            # also protects equal-score and threshold boundaries.
            if parent not in keep or key in keep:
                continue
            if reserved is not None:
                gate=self.borrowing_gates
                ahead=remaining[index] < longest_remaining
                unsupported=score <= 0
                reject_progress='lagging' in self.config.borrow_policy and ahead
                reject_score='positive' in self.config.borrow_policy and unsupported
                gate['considered'] += 1
                gate['rejected_nonpositive'] += int(reject_score)
                gate['rejected_ahead'] += int(reject_progress)
                if reject_progress or reject_score:
                    gate['rejected'] += 1
                    continue
                gate['accepted'] += 1
                gate['accepted_nonpositive'] += int(unsupported)
                gate['accepted_ahead'] += int(ahead)
                borrowed_min[index] = score if borrowed_min[index] is None else min(borrowed_min[index],score)
            keep.add(key)
            counts[index] += 1
            chosen += 1
            cutoff = score if cutoff is None else min(cutoff, score)
        borrowing = None
        if reserved is not None:
            borrowing = dict(reserved={p.request.request_id:n for p,n in zip(policies,reserved)},
                             borrowed={p.request.request_id:n-r for p,n,r in zip(policies,counts,reserved)})
            self.borrowing_selection['passes'] += 1
            self.borrowing_selection['budget'] += budget
            self.borrowing_selection['reserved'] += sum(reserved)
            self.borrowing_selection['borrowed'] += chosen-sum(reserved)
            self.borrowing_selection['recipients'] += sum(n>r for n,r in zip(counts,reserved))
            self.borrowing_selection['unused'] += budget-chosen
        eligible = [policies[i].request.request_id for i in first]
        lost = [policies[i].request.request_id for i in first if not counts[i]]
        self.root_draft['selection_passes'] += 1
        self.root_draft['eligible_request_steps'] += len(eligible)
        self.root_draft['lost_request_steps'] += len(lost)
        self.root_draft['protected_request_steps'] += len(protected)
        removed = set()
        for p in policies:
            self.pruned_computed_nodes += sum(n.completed > 0 for k, n in p.nodes.items() if k not in keep)
            removed.update(p.keep(keep))
        self.kept_node_steps += chosen
        self.pruned_nodes += len(removed)
        self.max_request_candidates = max(self.max_request_candidates, *counts)
        if self.steps % 16 == 0:
            event = dict(step=self.steps, budget=budget, kept=chosen, cutoff=cutoff,
                         per_request={p.request.request_id: n for p, n in zip(policies, counts)})
            if remaining_outputs is not None:
                event['lagging_rank'] = {p.request.request_id:n for p,n in zip(policies,remaining_outputs)}
            # If nothing is evicted this must match the under-budget fast path,
            # which keeps every candidate without executing a selection pass.
            if removed:
                event['root_draft'] = dict(eligible=eligible, lost=lost, protected=protected)
                if borrowing is not None:
                    event['local_quota'] = borrowing
                    event['borrow_gate'] = dict(
                        remaining={p.request.request_id:n for p,n in zip(policies,remaining)},
                        min_score={p.request.request_id:s for p,s in zip(policies,borrowed_min)})
            self.pruning_trace.append(event)
        self.pruning_seconds += perf_counter() - begin
        return Retention(discarded=tuple(sorted(removed)))

    def plan(self, policies):
        begin = perf_counter()
        if not policies or any(not isinstance(p, ForestTree) or p.stop is not None for p in policies):
            raise ValueError("Forest requires active ForestTree policies")
        frontiers = [p.plan() for p in policies]
        if self.config.prune_nodes is not None:
            if any(p.root not in {lane.key for lane in group} for p, group in zip(policies, frontiers)):
                raise ValueError("Confidence pruning lost an exact root")
            groups = tuple(frontiers)
            if self.config.pause_zero_min_active is not None:
                enabled = len(policies) >= self.config.pause_zero_min_active
                if enabled:
                    positive = self._pause_execution_keys(policies,frontiers)
                    groups = tuple(tuple(lane for lane in group if lane.key == p.root or lane.key in positive)
                                   for p, group in zip(policies, frontiers))
                    self.zero_pause['active_steps'] += 1
                live = {lane.key for group in frontiers for lane in group}
                chosen = {lane.key for group in groups for lane in group}
                paused, resumed = live-chosen, chosen & self._paused
                self.zero_pause['new_pause_events'] += len(paused-self._paused)
                self.zero_pause['paused_cells'] += len(paused)
                self.zero_pause['resumed_nodes'] += len(resumed)
                self.zero_pause['resume_progress'] += sum(self.trees[key[0]].nodes[key].completed for key in resumed)
                self.paused_node_steps += len(paused)
                self.resumed_nodes += len(resumed)
                self._paused = paused
            if self.config.layout == "tree":
                groups = tuple(tuple(replace(lane, tree_pack=True) for lane in group) for group in groups)
            self.selected_cells += sum(map(len, groups))
            self.eligible_cells += sum(map(len, frontiers))
            self.steps += 1
            self.planning_seconds += perf_counter() - begin
            return groups
        chosen, counts, candidates = set(), [0] * len(policies), []
        for index, (p, lanes) in enumerate(zip(policies, frontiers, strict=True)):
            by_key = {lane.key: lane for lane in lanes}
            if p.root not in by_key:
                raise ValueError("Every Forest request must have a runnable exact root")
            chosen.add(p.root)
            counts[index] = 1
            # Rotate tie-breaking across requests; identical replicas should not
            # always grant spare work to the same request ID.
            tie = (index - self.steps) % len(policies)
            for node, path, score in p._walk():
                if node.key == p.root or node.key not in by_key:
                    continue
                if self.config.priority == "remaining":
                    score /= p.depth - node.completed
                candidates.append((-score, len(path), tie, node.key, index, by_key[node.key]))
        limit = len(policies) * self.config.cells_per_request
        # Scores are nonincreasing along a path (including remaining-work
        # priority), so any required ancestor is considered before its child.
        for _, _, _, key, index, lane in sorted(candidates):
            if len(chosen) >= limit:
                break
            if self.config.allocation == "independent" and counts[index] >= self.config.cells_per_request:
                continue
            p = policies[index]
            parent = p.nodes.get(lane.parent)
            if parent is not None and parent.completed <= lane.loop and not (
                parent.completed == lane.loop and parent.key in chosen
            ):
                continue
            chosen.add(key)
            counts[index] += 1
        groups = tuple(tuple(lane for lane in lanes if lane.key in chosen) for lanes in frontiers)
        if self.config.layout == "tree":
            groups = tuple(tuple(replace(lane, tree_pack=True) for lane in group) for group in groups)
        live = {lane.key for lanes in frontiers for lane in lanes}
        self.resumed_nodes += len(chosen & self._paused)
        self._paused = live - chosen
        self.paused_node_steps += len(self._paused)
        self.eligible_cells += len(live)
        self.selected_cells += len(chosen)
        self.steps += 1
        self.planning_seconds += perf_counter() - begin
        return groups

    def _pause_execution_keys(self, policies, frontiers):
        margin=self.config.pause_competition_margin
        if margin is None:
            return {node.key for p in policies for node,_,score in p._walk() if score>0}
        cutoff=exp(-margin)
        selected=set();positive=0;rejected=0;witnesses=[]
        sample=self.steps%16==0 and len(self.competition_pause['trace'])<16
        for p,frontier in zip(policies,frontiers):
            runnable={lane.key for lane in frontier}
            best={node.key:max((p.nodes[k].weight for k in node.children.values()),default=0.)
                  for node in p.nodes.values()}
            relative={}
            for node,_,score in p._walk():
                if node.key==p.root:
                    relative[node.key]=1.;selected.add(node.key);continue
                peak=best[node.parent]
                ratio=min(relative[node.parent],relative[node.parent]*(node.weight/peak)) if peak>0 else 0.
                relative[node.key]=ratio
                if score>0 and ratio>=cutoff:
                    selected.add(node.key)
                if node.key not in runnable or score<=0:
                    continue
                positive+=1
                if node.key not in selected:
                    rejected+=1
                    if sample and len(witnesses)<4:
                        edges=[];child=node
                        while child.key!=p.root:
                            edges.append([child.weight,best[child.parent]])
                            child=p.nodes[child.parent]
                        witnesses.append(dict(key=node.key,completed=node.completed,path_score=score,
                            relative_score=ratio,edges=list(reversed(edges))))
        self.competition_pause['passes']+=1
        self.competition_pause['positive_node_steps']+=positive
        self.competition_pause['rejected_positive_node_steps']+=rejected
        if witnesses:
            self.competition_pause['trace'].append(dict(step=self.steps,witnesses=witnesses))
        return selected

    def observe(self, policies, groups, elapsed):
        # No timing-based tuning on the evaluation inputs in this first control.
        pass

    def quiet_horizon(self, policies, groups, limit):
        cfg = self.config
        # Repeated fast prepares would keep exactly these same nodes. Exclude
        # rotating capacity quotas and paused frontiers. A positive floor is
        # safe only when every current path passes it: policy quiet_horizon
        # independently stops before feedback, commit or any tree mutation.
        if (cfg.prune_nodes is None or not cfg.fast_prepare
                or cfg.budget_scope != 'active' or cfg.residency_priority != 'probability'
                or any(len(g) != len(p.nodes) for p, g in zip(policies, groups))):
            return 1
        sizes = [len(p.nodes)-1 for p in policies]
        budget, _ = self._budget(len(policies))
        # Indivisible local quotas rotate each step. Reuse is safe only when
        # every tree also fits its smallest quota throughout the window.
        fits = (sum(sizes) <= budget if cfg.allocation == 'global'
                else all(n <= budget//len(policies) for n in sizes))
        return limit if fits and self._passes_floor(policies) and self._borrow_allows_all(policies,sizes) else 1

    def _passes_floor(self, policies):
        floor = self.config.min_confidence
        if self.config.unit_winner_scores and self.config.fast_plan:
            # This mode has only {0,1} edge markers and a zero-only floor.
            # A nonroot zero edge is equivalent to a zero path product, so
            # keep-all need not build every ancestor path just to prove it.
            passes = True
            for policy in policies:
                for node in policy.nodes.values():
                    if node.key == policy.root:
                        continue
                    if node.weight == 0:
                        passes = False
                    elif node.weight != 1:
                        raise ValueError('Structural unit markers must remain exactly zero or one')
            return passes
        return not floor or all(score >= floor for p in policies for node, _, score in p._walk()
                                if node.key != p.root)

    def account_quiet(self, policies, groups, extra):
        """Conserve logical per-loop work/trace without rerunning the planner."""
        begin = perf_counter()
        sizes = [len(p.nodes)-1 for p in policies]
        total = sum(sizes)
        budget, _ = self._budget(len(policies))
        self._record_load(len(policies), budget, extra)
        if self.config.readout_bands:
            self.depth_control['logical_prepares'] += extra
        self.selected_cells += sum(map(len, groups)) * extra
        self.eligible_cells += sum(map(len, groups)) * extra
        if self.config.pause_zero_min_active is not None and len(policies) >= self.config.pause_zero_min_active:
            # Quiet horizon admits only the full, unpaused frontier.
            self.zero_pause['active_steps'] += extra
            if self.config.pause_competition_margin is not None:
                self.competition_pause['passes']+=extra
                self.competition_pause['positive_node_steps']+=(sum(map(len,groups))-len(policies))*extra
        self.proposed_node_steps += total * extra
        self.kept_node_steps += total * extra
        self.unpruned_prepares += extra
        self.max_request_candidates = max(self.max_request_candidates, *sizes)
        sampled = [step for step in range(self.steps, self.steps+extra) if step % 16 == 0]
        if sampled:
            cutoff = min((score for p in policies for node, _, score in p._walk()
                          if node.key != p.root), default=None)
            for step in sampled:
                self.pruning_trace.append(dict(step=step, budget=budget,
                    kept=total, cutoff=cutoff,
                    per_request={p.request.request_id:n for p,n in zip(policies,sizes)}))
        self.steps += extra
        self.planning_seconds += perf_counter()-begin

    def diagnostics(self):
        if self.config.unit_winner_scores and self.max_request_candidates > 3:
            raise RuntimeError('Unit-score structural pipeline bound was exceeded')
        work = {key: tree.work() for key, tree in self.trees.items()}
        for row in work.values():
            if row["executed"] != row["committed"] + row["discarded"] + row["outstanding"]:
                raise RuntimeError("Forest cell accounting did not conserve executed work")
        suffix = {}
        for key, tree in self.trees.items():
            row = dict(tree.suffix_counts,
                       outstanding=sum(n.completed for n in tree.nodes.values() if tree._suffix_origin(n)))
            if row["executed"] != row["committed"] + row["discarded"] + row["outstanding"]:
                raise RuntimeError("Suffix cell accounting did not conserve executed work")
            suffix[key] = row
        return dict(config=asdict(self.config), candidate_options=self.loopfill,
                    **(dict(depth_control=self.depth_control) if self.config.readout_bands else {}),
                    **(dict(draft_score_kind='unit_structural_marker' if self.config.unit_winner_scores
                            else 'normalized_probability_argmax_winner') if self.config.argmax_winner else {}),
                    **(dict(load_control=self.load_control) if self.config.minimum_candidates
                       or self.config.suffix_max_active is not None or self.config.active_bands else {}),
                    batch_capacity=self.batch_capacity, cell_capacity=self.cell_capacity,
                    draft_depths=self.draft_depths,
                    **(dict(lagging_priority=self.lagging_priority)
                       if self.config.residency_priority in ('lagging', 'lagging_ties') else {}),
                    generation={key: tree.generation_counts for key, tree in self.trees.items()},
                    feedback_memory={key: tree.feedback_memory for key, tree in self.trees.items()},
                    readout_gates={key: tree.readout_gates for key, tree in self.trees.items()},
                    **(dict(incumbent_feedback={key: tree.incumbent_feedback for key, tree in self.trees.items()})
                       if self.config.incumbent_compare else {}),
                    **(dict(incumbent_events={key: tree.incumbent_events for key, tree in self.trees.items()})
                       if self.config.incumbent_compare else {}),
                    suffix=suffix,
                    **(dict(zero_pause=dict(minimum_active=self.config.pause_zero_min_active, **self.zero_pause))
                       if self.config.pause_zero_min_active is not None else {}),
                    **(dict(competition_pause=dict(margin=self.config.pause_competition_margin,**self.competition_pause))
                       if self.config.pause_competition_margin is not None else {}),
                    scope=("batch_confidence_residency_competition_pause" if self.config.pause_competition_margin is not None
                           else "batch_confidence_residency_zero_pause" if self.config.pause_zero_min_active is not None
                           else "batch_confidence_pruning" if self.config.prune_nodes is not None
                           else "global_execution_budget_local_residency"),
                    steps=self.steps, selected_cells=self.selected_cells, eligible_cells=self.eligible_cells,
                    paused_node_steps=self.paused_node_steps, resumed_nodes=self.resumed_nodes,
                    planning_seconds=self.planning_seconds, work=work,
                    pruning=dict(seconds=self.pruning_seconds, proposed_node_steps=self.proposed_node_steps,
                                 kept_node_steps=self.kept_node_steps, discarded_nodes=self.pruned_nodes,
                                 discarded_computed_nodes=self.pruned_computed_nodes,
                                 max_request_candidates=self.max_request_candidates, trace=self.pruning_trace,
                                 unpruned_prepares=self.unpruned_prepares, root_draft=self.root_draft,
                                 **(dict(borrowing_selection=self.borrowing_selection, borrowing_gates=self.borrowing_gates)
                                    if self.config.reserve_local_budget else {})))
