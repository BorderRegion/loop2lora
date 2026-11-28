"""Compile paid Ouro draft choices into primitive actions on actual native continuations."""

from dataclasses import dataclass
from itertools import accumulate
import json
import operator

from elastic_arrival_schedule import RULE, load_refs
from elastic_entry_sources import LOGS
from elastic_flood_service import PACKET, matched
from elastic_role_prices import cohorts, fast_prices, history_fee, read_inputs
from elastic_role_witness import Visit


MODES = ("native", "shallow", "shallow_carry", "mask", "mask_pause", "slo", "slo_carry",
         "feedback", "feedback_carry")


@dataclass(frozen=True)
class Action:
    kind: str
    width: int
    heads: int
    history: int
    index: int
    level: int
    child: int
    read: bool
    read_child: bool
    emitted: int

    def public(self):
        # No private word, future acceptance, final output count or remaining schedule.
        return self.kind, self.width, self.heads, self.history, self.index, self.level


def fee(profiles, lengths, band):
    if band == "2048_tail":
        lengths = [min(x, 2048) for x in lengths]
    return history_fee(profiles["fastest"], lengths, None if band == "flat" else profiles)


def block_width(probabilities, words, available, depth, packet_ns, core, head):
    joint = list(accumulate(probabilities, operator.mul))
    limit = min(available, PACKET)
    if 0 in words:
        limit = min(limit, words.index(0) + 2)
    return max(range(1, limit+1), key=lambda w:
               (1+sum(joint[:w-1])) / (packet_ns + depth*core[w] + head[w]))


def compile_program(offer, ref, tape, shallow, mode, core, head, profiles, band, start=0, one_block=False):
    """The model returns readings only after the operation that paid for them."""
    assert mode in MODES and ref["complete"]
    gold, cap, depth = ref["words"], offer.cap, offer.depth
    assert len(gold) == cap or gold[-1] == 0
    half = depth // 2
    single_ns = depth*core[1] + head[1]
    i, progress, cooldown = start, 0, 0
    inherited = None
    trace = []
    while i+1 < len(gold):
        history = ref["prompt_length"] + i
        packet_ns = fee(profiles, [history], band) + head[PACKET]
        can_mask = progress == 0 and i+2 < cap
        if mode.startswith("slo"):
            buy = offer.gap >= packet_ns + depth*core[2] + head[2]
        elif mode.startswith("feedback") or mode == "mask_pause":
            buy = cooldown == 0
        else:
            buy = mode == "mask"
        if can_mask and buy:
            trace.append(Action("draft", PACKET, PACKET, history, i, 0, 0, False, False, 0))
            words, probabilities = tape[i]
            width = block_width(probabilities, words, cap-i-1, depth, packet_ns, core, head)
            accepted = matched(words[:width-1], gold[i+1:])
            take = min(accepted+1, len(gold)-i-1)
            for level in range(1, depth+1):
                terminal = level == depth
                trace.append(Action("block", width, width if terminal else 0, 0, i, level, 0,
                                    False, False, take if terminal else 0))
            if mode.startswith("feedback") and packet_ns+depth*core[width]+head[width] > take*single_ns:
                cooldown = (23*packet_ns + 3*single_ns-1) // (3*single_ns)
            elif mode == "mask_pause" and take == 1:
                cooldown = 2
            i += take
            if one_block:
                break
            continue

        use_wave = mode.startswith(("shallow", "slo", "feedback"))
        # Preserve already executed target visits and allow a feedback controller to
        # switch sources after this root when its exploration cooldown has expired.
        if mode.startswith("feedback") and cooldown == 0:
            use_wave = False
        carry = mode.endswith("_carry")
        proposal = inherited if use_wave else None
        child = 0
        saved = None
        for level in range(progress+1, depth+1):
            advance = proposal is not None and child < level-1
            child += int(advance)
            read = use_wave and level == half and i+2 < cap
            final = level == depth
            read_child = bool(carry and advance and final and child == half and i+3 < cap
                              and proposal != 0 and (not mode.startswith("feedback") or cooldown > 1))
            trace.append(Action("wave", 1+int(advance), int(read)+int(final)+int(read_child),
                                0, i, level, child, read, read_child, int(final)))
            if read:
                proposal = shallow["reads"][i][half-1]
            if final and proposal == gold[i+1] and i+2 < len(gold):
                saved = child
                if read_child:
                    # Keep the paid logits until the parent's target RNG has advanced.
                    inherited = shallow["reads"][i+1][half-1]
                else:
                    inherited = None
            elif final:
                inherited = None
        progress = saved or 0
        cooldown = max(0, cooldown-1)
        i += 1
        if one_block:
            break
    assert sum(a.emitted for a in trace) == i-start
    assert one_block or i == len(gold)-1
    return tuple(trace)


def data():
    refs, tapes, _ = read_inputs()
    shallow = load_refs(LOGS)
    panels, core, head = cohorts(refs)
    profiles = fast_prices()[0]
    cutoff = json.loads(RULE.read_bytes())["selected"]["cutoff_ns"]
    return refs, tapes, shallow, panels, core, head, profiles, cutoff


def solo(op, core, head, profiles, band):
    body = fee(profiles, [op.history], band) if op.kind == "draft" else core[op.width]
    return body + head[op.heads]


def as_visits(offer, trace, prefill, end, core, head, profiles, band, for_search=False):
    events = [Visit("prefill", 0, 1, 0, prefill)]
    dues = [offer.first_due]
    outputs = [0, 1]
    for a in trace:
        kind = "draft" if a.kind == "draft" else "verify"
        price_length = min(2048,a.history) if band=="2048_tail" else a.history
        events.append(Visit(kind, a.width, a.emitted, a.heads, solo(a, core, head, profiles, band), price_length))
        dues.append(offer.first_due + outputs[-1]*offer.gap)
        outputs.append(outputs[-1]+a.emitted)
    remaining = [0]*(len(events)+1)
    # The beam applies the handback to remaining work separately. Its publication
    # credit correction applies exclusively to word deadlines.
    latest = [10**22 if for_search else end]*(len(events)+1)
    for i in reversed(range(len(events))):
        remaining[i] = remaining[i+1] + events[i].ns
        latest[i] = min(dues[i], latest[i+1]) - events[i].ns
    return events, latest, remaining, dues, outputs
