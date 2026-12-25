------------------------------ MODULE Schedule ------------------------------
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS Threads, Segments, GroupSize, Break

Groups == (Segments + GroupSize - 1) \div GroupSize
GroupOf(s) == s \div GroupSize
Members(g) == {s \in 0..Segments - 1: GroupOf(s) = g}

VARIABLES rings, heard, pc, task, which, encoding, left, ready, returns,
          finished, encoded, recurred, returned

vars == <<rings, heard, pc, task, which, encoding, left, ready, returns,
          finished, encoded, recurred, returned>>
lists == <<encoding, left, ready, returns, finished>>
log == <<encoded, recurred, returned>>

Init ==
  /\ rings = 0
  /\ heard = [t \in Threads |-> 0]
  /\ pc = [t \in Threads |-> "hear"]
  /\ task = [t \in Threads |-> "none"]
  /\ which = [t \in Threads |-> 0]
  /\ encoding = 0 /\ finished = 0 /\ ready = <<>> /\ returns = <<>>
  /\ left = [g \in 0..Groups - 1 |-> Cardinality(Members(g))]
  /\ encoded = [s \in 0..Segments - 1 |-> 0]
  /\ recurred = [g \in 0..Groups - 1 |-> 0]
  /\ returned = [s \in 0..Segments - 1 |-> 0]

Go(t, where) == pc' = [pc EXCEPT ![t] = where]
Last(list) == list[Len(list)]
Front(list) == SubSeq(list, 1, Len(list) - 1)

Hear(t) ==
  /\ pc[t] = "hear"
  /\ heard' = [heard EXCEPT ![t] = rings]
  /\ Go(t, "take")
  /\ UNCHANGED <<rings, task, which, lists, log>>

Give(t, what, number) ==
  /\ task' = [task EXCEPT ![t] = what]
  /\ which' = [which EXCEPT ![t] = number]
  /\ Go(t, "do")

Take(t) ==
  /\ pc[t] = "take"
  /\ CASE ready # <<>> ->
            /\ Give(t, "recur", Last(ready))
            /\ ready' = Front(ready)
            /\ UNCHANGED <<encoding, returns>>
       [] ready = <<>> /\ encoding < Segments ->
            /\ Give(t, "encode", encoding)
            /\ encoding' = encoding + 1
            /\ UNCHANGED <<ready, returns>>
       [] ready = <<>> /\ encoding = Segments /\ returns # <<>> ->
            /\ Give(t, "return", Last(returns))
            /\ returns' = Front(returns)
            /\ UNCHANGED <<encoding, ready>>
       [] OTHER ->
            /\ Go(t, IF finished < Groups
                       THEN IF Break = "heard_late" THEN "hear_late" ELSE "wait"
                       ELSE "end")
            /\ UNCHANGED <<task, which, encoding, ready, returns>>
  /\ UNCHANGED <<rings, heard, left, finished, log>>

HearLate(t) ==
  /\ pc[t] = "hear_late"
  /\ heard' = [heard EXCEPT ![t] = rings]
  /\ Go(t, "wait")
  /\ UNCHANGED <<rings, task, which, lists, log>>

Wait(t) ==
  /\ pc[t] = "wait" /\ rings # heard[t]
  /\ Go(t, "hear")
  /\ UNCHANGED <<rings, heard, task, which, lists, log>>

Do(t) ==
  /\ pc[t] = "do"
  /\ encoded' = IF task[t] = "encode"
                  THEN [encoded EXCEPT ![which[t]] = @ + 1] ELSE encoded
  /\ recurred' = IF task[t] = "recur"
                   THEN [recurred EXCEPT ![which[t]] = @ + 1] ELSE recurred
  /\ returned' = IF task[t] = "return"
                   THEN [returned EXCEPT ![which[t]] = @ + 1] ELSE returned
  /\ Go(t, IF Break = "ring_early" /\ task[t] # "return"
             THEN "ring_early" ELSE "finish")
  /\ UNCHANGED <<rings, heard, task, which, lists>>

RECURSIVE Listed(_)
Listed(numbers) == IF numbers = {} THEN <<>> ELSE
  LET most == CHOOSE n \in numbers: \A other \in numbers: n >= other
  IN Append(Listed(numbers \ {most}), most)

Finish(t) ==
  LET group == IF task[t] = "encode" THEN GroupOf(which[t]) ELSE which[t]
      full == task[t] = "encode" /\ left[group] = 1
      news == full \/ (task[t] = "recur" /\ Break # "quiet_recur")
  IN
  /\ pc[t] = "finish"
  /\ left' = IF task[t] = "encode" THEN [left EXCEPT ![group] = @ - 1] ELSE left
  /\ ready' = IF full THEN Append(ready, group) ELSE ready
  /\ finished' = IF task[t] = "recur" THEN finished + 1 ELSE finished
  /\ returns' = IF task[t] = "recur" THEN returns \o Listed(Members(group))
                ELSE returns
  /\ Go(t, IF news /\ Break # "ring_early" THEN "ring" ELSE "hear")
  /\ UNCHANGED <<rings, heard, task, which, encoding, log>>

Ring(t) ==
  /\ pc[t] \in {"ring", "ring_early"}
  /\ rings' = rings + 1
  /\ Go(t, IF pc[t] = "ring" THEN "hear" ELSE "finish")
  /\ UNCHANGED <<heard, task, which, lists, log>>

Step(t) == Hear(t) \/ Take(t) \/ HearLate(t) \/ Wait(t) \/ Do(t) \/ Finish(t)
           \/ Ring(t)

Ended == (\A t \in Threads: pc[t] = "end") /\ UNCHANGED vars

Spec == Init /\ [][(\E t \in Threads: Step(t)) \/ Ended]_vars

Working(t, what) == pc[t] = "do" /\ task[t] = what

NothingRunsBeforeWhatItNeeds == \A t \in Threads:
  /\ Working(t, "recur") => \A s \in Members(which[t]): encoded[s] = 1
  /\ Working(t, "return") => recurred[GroupOf(which[t])] = 1

NothingRunsTwice ==
  /\ \A s \in DOMAIN encoded: encoded[s] <= 1 /\ returned[s] <= 1
  /\ \A g \in DOMAIN recurred: recurred[g] <= 1

TheTeamLeavesNothingUndone == (\A t \in Threads: pc[t] = "end") =>
  /\ \A s \in DOMAIN encoded: encoded[s] = 1 /\ returned[s] = 1
  /\ \A g \in DOMAIN recurred: recurred[g] = 1
=============================================================================
