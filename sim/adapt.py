"""Adaptive plans: branches, sequels and battle drills for the company-team engine.

Both sides fight a plan (the COA's routes and positions). When the fight goes against the plan,
a trigger fires; the leader who owns the decision sees it, an order follows after a latency, and
the unit executes a branch drawn from doctrine. The other side can then react to what it sees,
which is the action, reaction, counteraction cycle of FM 5-0 wargaming and FM 3-0.

Blue (attacker, FM 3-0 offense; ATP 3-21.8 attack and battle drills):

=================  ==========================================  ===========================================
drill / branch     trigger (observed by the owning leader)     action
=================  ==========================================  ===========================================
react_to_contact   a team is suppressed or a friend within     every Blue element within the radius halts,
(battle drill)     react_radius is killed                      takes cover (exposure x react_cover) for
                                                               react_s seconds, then resumes the move
counterfire        a Red team fires and Blue has it in the     the next fire mission prefers that shooter
(report, call      shared picture                              (weight counterfire_weight)
for fire)
shift_sbf          SBF tanks have had no target for            surviving SBF tanks move to the alternate
(branch)           sbf_idle_s while Red is engaging, or        SBF position
                   the SBF has lost sbf_loss_frac of its tanks
flank              before the decision point, Blue has lost    infantry carriers not yet past the decision
(branch)           flank_losses fighting units or              point take the flank approach and dismount
                   flank_supp carriers are suppressed          off the objective's flank
break_contact      Blue has lost break_loss_frac of its        all Blue fighting elements withdraw along
(battle drill /    fighting units and no infantry is within    their routes; the attack ends (Blue fails)
branch)            assault_m of the objective                  once each has pulled back break_dist_m
=================  ==========================================  ===========================================

Red (defender, FM 3-0 defense; ATP 3-21.8 defend):

=================  ==========================================  ===========================================
displace           an AT team has been suppressed              the team leaves its position (cannot fire,
(drill)            displace_supp times                         exposed and moving) for displace_s seconds,
                                                               then fights from its alternate position;
                                                               Blue loses track of it
reorient           Red sees Blue infantry on the flank         Red infantry teams displace to their
(counteraction)    approach                                    supplementary positions on that flank
=================  ==========================================  ===========================================

The two sides answer each other: Blue's SBF suppresses an AT team (action), the team displaces
(reaction), and the SBF loses its targets and shifts (counteraction); or Blue's assault stalls,
the infantry flank (action), Red reorients (reaction), and Blue breaks contact if that fails.

Latency. A battle drill executes on the leader's own initiative; a branch is a company
commander's order. Each is delayed by a lognormal latency with mean drill_s or branch_s and the
log-sd latency_sd, drawn per decision from its own random stream ("adapt_b", "adapt_r").
react_to_contact and counterfire are immediate.

EVERY THRESHOLD AND LATENCY HERE IS NOTIONAL. They are chosen to be plausible on the
company-team time scale (fights here are decided in about five minutes), are not fitted to
anything, and are labelled notional wherever they are reported. Switching adaptation off
(simulate(..., adapt=None), the default) runs exactly the calibrated engine.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

DRILLS_BLUE = ("react_to_contact", "counterfire", "shift_sbf", "flank", "break_contact")
DRILLS_RED = ("displace", "reorient")
DRILLS = DRILLS_BLUE + DRILLS_RED


@dataclass(frozen=True)
class AdaptConfig:
    # which drills are enabled
    react_to_contact: bool = True
    counterfire: bool = True
    shift_sbf: bool = True
    flank: bool = True
    break_contact: bool = True
    displace: bool = True
    reorient: bool = True
    # react to contact (notional)
    react_s: float = 30.0            # seconds a section stays down after contact
    react_radius: float = 150.0      # m: elements this close to a suppressed or killed friend react
    react_cover: float = 0.6         # exposure multiplier while down in cover
    # counterfire (notional)
    counterfire_weight: float = 4.0  # fire-mission priority multiplier on Red teams seen firing
    # shift SBF (notional)
    sbf_idle_s: float = 30.0         # seconds without a target while Red is engaging
    sbf_loss_frac: float = 0.5       # or this share of the SBF tanks lost
    # flank (notional)
    flank_losses: int = 2            # Blue fighting units lost before the decision point
    flank_supp: int = 2              # or this many infantry carriers suppressed at once
    # break contact (notional)
    break_loss_frac: float = 0.4     # share of Blue fighting units lost
    assault_m: float = 200.0         # not while infantry is this close to the objective
    break_dist_m: float = 300.0      # each element pulls back this far (or to its start)
    # displace (notional)
    displace_supp: int = 2           # suppressions before an AT team displaces
    displace_s: float = 60.0         # seconds out of action while moving
    # latencies (notional), seconds
    blue_drill_s: float = 10.0
    blue_branch_s: float = 45.0
    red_drill_s: float = 15.0
    red_branch_s: float = 60.0
    latency_sd: float = 0.5

    def only(self, *names):
        """A copy with only the named drills enabled."""
        bad = set(names) - set(DRILLS)
        if bad:
            raise ValueError(f"unknown drills: {sorted(bad)}")
        return replace(self, **{d: d in names for d in DRILLS})

    def without(self, *names):
        return replace(self, **{d: False for d in names})

    def blue_only(self):
        return self.only(*[d for d in DRILLS_BLUE if getattr(self, d)])

    def red_only(self):
        return self.only(*[d for d in DRILLS_RED if getattr(self, d)])

    @property
    def enabled(self):
        return tuple(d for d in DRILLS if getattr(self, d))

    def as_dict(self):
        return asdict(self)


NONE = AdaptConfig().only()          # adaptive tables, every drill off: reproduces the planned fight
DOCTRINE = AdaptConfig()             # every drill on, notional thresholds


__all__ = ["AdaptConfig", "DOCTRINE", "DRILLS", "DRILLS_BLUE", "DRILLS_RED", "NONE"]
