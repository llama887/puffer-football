------------------------------ MODULE Meeting ------------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Threads, Rounds, Jobs, Break

VARIABLES rings, sleepers, asleep, arrived, next, pc, heard, looked, round, job,
          done

vars == <<rings, sleepers, asleep, arrived, next, pc, heard, looked, round, job,
          done>>
shared == <<rings, sleepers, asleep, arrived, next>>
own == <<heard, looked, round, job, done>>

Init ==
  /\ rings = 0 /\ sleepers = 0 /\ asleep = {} /\ arrived = 0 /\ next = 0
  /\ pc = [t \in Threads |-> "hear"]
  /\ heard = [t \in Threads |-> 0]
  /\ looked = [t \in Threads |-> FALSE]
  /\ round = [t \in Threads |-> 0]
  /\ job = [t \in Threads |-> 0]
  /\ done = [r \in 0..Rounds - 1 |-> [j \in 0..Jobs - 1 |-> 0]]

Go(t, where) == pc' = [pc EXCEPT ![t] = where]

Hear(t) ==
  /\ pc[t] = "hear"
  /\ heard' = [heard EXCEPT ![t] = rings]
  /\ Go(t, "arrive")
  /\ UNCHANGED <<shared, looked, round, job, done>>

Arrive(t) ==
  /\ pc[t] = "arrive"
  /\ arrived' = arrived + 1
  /\ Go(t, IF arrived + 1 = Cardinality(Threads)
             THEN IF Break = "reset_late" THEN "look" ELSE "reset"
             ELSE IF Break = "heard_late" THEN "hear_late" ELSE "spin")
  /\ UNCHANGED <<rings, sleepers, asleep, next, own>>

HearLate(t) ==
  /\ pc[t] = "hear_late"
  /\ heard' = [heard EXCEPT ![t] = rings]
  /\ Go(t, "spin")
  /\ UNCHANGED <<shared, looked, round, job, done>>

Reset(t) ==
  /\ pc[t] = "reset"
  /\ arrived' = 0 /\ next' = 0
  /\ Go(t, IF Break = "reset_late" THEN "work" ELSE "look")
  /\ UNCHANGED <<rings, sleepers, asleep, own>>

Look(t) ==
  /\ pc[t] = "look"
  /\ looked' = [looked EXCEPT ![t] = sleepers > 0]
  /\ Go(t, "ring")
  /\ UNCHANGED <<shared, heard, round, job, done>>

Ring(t) ==
  /\ pc[t] = "ring"
  /\ rings' = rings + 1
  /\ Go(t, "wake")
  /\ UNCHANGED <<sleepers, asleep, arrived, next, own>>

Wake(t) ==
  /\ pc[t] = "wake"
  /\ asleep' = IF (IF Break = "look_first" THEN looked[t] ELSE sleepers > 0)
                 THEN {} ELSE asleep
  /\ Go(t, IF Break = "reset_late" THEN "reset" ELSE "work")
  /\ UNCHANGED <<rings, sleepers, arrived, next, own>>

Spin(t) ==
  /\ pc[t] = "spin"
  /\ Go(t, IF rings # heard[t] THEN "work" ELSE "tire")
  /\ UNCHANGED <<shared, own>>

Tire(t) ==
  /\ pc[t] = "tire"
  /\ sleepers' = sleepers + 1
  /\ Go(t, "check")
  /\ UNCHANGED <<rings, asleep, arrived, next, own>>

Check(t) ==
  /\ pc[t] = "check"
  /\ Go(t, IF rings = heard[t] THEN "futex" ELSE "leave")
  /\ UNCHANGED <<shared, own>>

Futex(t) ==
  /\ pc[t] = "futex"
  /\ IF rings = heard[t] \/ Break = "sleep_blindly"
       THEN asleep' = asleep \cup {t} /\ Go(t, "asleep")
       ELSE UNCHANGED asleep /\ Go(t, "check")
  /\ UNCHANGED <<rings, sleepers, arrived, next, own>>

WakeUp(t) ==
  /\ pc[t] = "asleep" /\ t \notin asleep
  /\ Go(t, "check")
  /\ UNCHANGED <<shared, own>>

Leave(t) ==
  /\ pc[t] = "leave"
  /\ sleepers' = sleepers - 1
  /\ Go(t, "work")
  /\ UNCHANGED <<rings, asleep, arrived, next, own>>

TakeJob(t) ==
  /\ pc[t] = "work"
  /\ next' = next + 1
  /\ job' = [job EXCEPT ![t] = next]
  /\ IF next < Jobs
       THEN Go(t, "busy") /\ UNCHANGED round
       ELSE /\ round' = [round EXCEPT ![t] = @ + 1]
            /\ Go(t, IF round[t] + 1 = Rounds THEN "end" ELSE "hear")
  /\ UNCHANGED <<rings, sleepers, asleep, arrived, heard, looked, done>>

DoJob(t) ==
  /\ pc[t] = "busy"
  /\ done' = [done EXCEPT ![round[t]][job[t]] = @ + 1]
  /\ Go(t, "work")
  /\ UNCHANGED <<shared, heard, looked, round, job>>

Step(t) == Hear(t) \/ Arrive(t) \/ HearLate(t) \/ Reset(t) \/ Look(t) \/ Ring(t)
           \/ Wake(t) \/ Spin(t) \/ Tire(t) \/ Check(t) \/ Futex(t) \/ WakeUp(t)
           \/ Leave(t) \/ TakeJob(t) \/ DoJob(t)

Ended == (\A t \in Threads: pc[t] = "end") /\ UNCHANGED vars

Spec == Init /\ [][(\E t \in Threads: Step(t)) \/ Ended]_vars

EveryJobIsDoneOnce == \A r \in DOMAIN done: \A j \in DOMAIN done[r]:
  done[r][j] <= 1

NobodyIsAheadOfTheTeam == \A t \in Threads: pc[t] \in {"work", "busy", "end"} =>
  /\ \A r \in 0..round[t] - 1: \A j \in DOMAIN done[r]:
       done[r][j] = 1 \/ \E u \in Threads: pc[u] = "busy" /\ round[u] = r
                                          /\ job[u] = j /\ pc[t] = "end"
  /\ \A u \in Threads: pc[u] = "busy" /\ pc[t] # "end" => round[u] = round[t]
=============================================================================
