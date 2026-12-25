------------------------------ MODULE Weights ------------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Matches, WeightSlots, RetryAt, Versions

VARIABLES published, holds, writing, version, acting, torn, used

vars == <<published, holds, writing, version, acting, torn, used>>

SlotOf(v) == v % WeightSlots

Init ==
  /\ published = 1
  /\ holds = [s \in 0..WeightSlots - 1 |-> IF s = SlotOf(1) THEN 1 ELSE 0]
  /\ writing = FALSE
  /\ version = [m \in Matches |-> 1]
  /\ acting = [m \in Matches |-> FALSE]
  /\ torn = [m \in Matches |-> FALSE]
  /\ used = [m \in Matches |-> FALSE]

PublishWrites ==
  /\ ~writing /\ published < Versions
  /\ writing' = TRUE
  /\ holds' = [holds EXCEPT ![SlotOf(published + 1)] = published + 1]
  /\ torn' = [m \in Matches |-> torn[m] \/
                (acting[m] /\ SlotOf(version[m]) = SlotOf(published + 1))]
  /\ UNCHANGED <<published, version, acting, used>>

PublishBumps ==
  /\ writing
  /\ writing' = FALSE
  /\ published' = published + 1
  /\ UNCHANGED <<holds, version, acting, torn, used>>

TakeWeights(m) ==
  /\ ~acting[m] /\ version[m] # published
  /\ version' = [version EXCEPT ![m] = published]
  /\ used' = [used EXCEPT ![m] = FALSE]
  /\ UNCHANGED <<published, holds, writing, acting, torn>>

ActBegins(m) ==
  /\ ~acting[m]
  /\ acting' = [acting EXCEPT ![m] = TRUE]
  /\ torn' = [torn EXCEPT ![m] = holds[SlotOf(version[m])] # version[m]]
  /\ used' = [used EXCEPT ![m] = FALSE]
  /\ UNCHANGED <<published, holds, writing, version>>

ActEnds(m) ==
  /\ acting[m]
  /\ acting' = [acting EXCEPT ![m] = FALSE]
  /\ IF published - version[m] < RetryAt
       THEN used' = [used EXCEPT ![m] = TRUE] /\ UNCHANGED version
       ELSE version' = [version EXCEPT ![m] = published] /\ UNCHANGED used
  /\ UNCHANGED <<published, holds, writing, torn>>

Next == PublishWrites \/ PublishBumps \/
        \E m \in Matches: TakeWeights(m) \/ ActBegins(m) \/ ActEnds(m)

Spec == Init /\ [][Next]_vars

NoActionFromTornWeights == \A m \in Matches: used[m] => ~torn[m]
=============================================================================
