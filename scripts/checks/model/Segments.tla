------------------------------ MODULE Segments ------------------------------
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS Matches, Horizon, Epochs, BlocksPerMatch, SlotsPerMatch, Gpu,
          LatestTurn, Break

VARIABLES
  published, allowed, trainer,
  next, free, data, reported,
  turnAt, pc, block, ending, step, turns, version, begun, asleep, wake,
  waiting, uploading, copied, freeSlots, slots, arrived,
  updates, launched, finished

weights == <<published, allowed, trainer>>
blocks == <<next, free, data, reported>>
match == <<turnAt, pc, block, ending, step, turns, version, begun>>
sleep == <<asleep, wake>>
upload == <<waiting, uploading, copied, freeSlots, slots, arrived>>
update == <<updates, launched, finished>>
vars == <<weights, blocks, match, sleep, upload, update>>

Count == Cardinality(Matches)
Blocks == 1..BlocksPerMatch * Count
Slots == IF Gpu THEN 1..SlotsPerMatch * Count ELSE {}
NoLimit == 1000
Nothing == [match |-> 0, number |-> 0, played |-> <<>>, valued |-> 0]
Members(s) == {s[i] : i \in 1..Len(s)}
Cleared(contents, S) ==
  [x \in DOMAIN contents |-> IF x \in S THEN Nothing ELSE contents[x]]
Least(S) == CHOOSE x \in S: \A y \in S: x <= y
At(m) == turnAt[m] % Horizon
Late(m) == turnAt[m] \div Horizon

RECURSIVE HandOut(_, _)
HandOut(following, pool) ==
  LET without == {m \in Matches: following[m] = 0} IN
  IF without = {} \/ pool = {} THEN <<following, pool>>
  ELSE HandOut([following EXCEPT ![Least(without)] = Least(pool)],
               pool \ {Least(pool)})

GiveBack(returned) ==
  LET dealt == HandOut(next, free \cup returned) IN
  /\ next' = dealt[1]
  /\ free' = dealt[2]
  /\ wake' = [m \in Matches |-> wake[m] \/ next[m] # dealt[1][m]]

Init ==
  LET dealt == HandOut([m \in Matches |-> 0], Blocks) IN
  /\ published = 0 /\ trainer = "publish"
  /\ allowed = IF Break = "open_start" THEN NoLimit ELSE 0
  /\ next = dealt[1] /\ free = dealt[2]
  /\ data = [b \in Blocks |-> Nothing] /\ reported = <<>>
  /\ turnAt \in [Matches -> 0..LatestTurn]
  /\ \A m, n \in Matches: m < n => turnAt[m] <= turnAt[n]
  /\ LatestTurn = Horizon => \A m \in Matches: turnAt[m] = Horizon
  /\ pc = [m \in Matches |-> "play"]
  /\ block = [m \in Matches |-> 0] /\ ending = [m \in Matches |-> 0]
  /\ step = [m \in Matches |-> 0] /\ turns = [m \in Matches |-> 0]
  /\ version = [m \in Matches |-> 0] /\ begun = [m \in Matches |-> 0]
  /\ asleep = [m \in Matches |-> FALSE] /\ wake = [m \in Matches |-> FALSE]
  /\ waiting = <<>> /\ uploading = <<>> /\ copied = {}
  /\ freeSlots = Slots /\ slots = [s \in Slots |-> Nothing] /\ arrived = <<>>
  /\ updates = <<>> /\ launched = 0 /\ finished = 0

-----------------------------------------------------------------------------

Goto(m, where) == pc' = [pc EXCEPT ![m] = where]

WaitFor(m, ready) ==
  /\ ~ready
  /\ asleep' = [asleep EXCEPT ![m] = TRUE]
  /\ UNCHANGED <<weights, blocks, match, wake, upload, update>>

Wakes(m) ==
  /\ asleep[m] /\ wake[m]
  /\ asleep' = [asleep EXCEPT ![m] = FALSE]
  /\ wake' = [wake EXCEPT ![m] = FALSE]
  /\ UNCHANGED <<weights, blocks, match, upload, update>>

Played(m, b, v) ==
  LET last == step[m] + 1 = Horizon IN
  /\ step' = [step EXCEPT ![m] = IF last THEN 0 ELSE @ + 1]
  /\ ending' = [ending EXCEPT ![m] = IF last THEN b ELSE @]
  /\ block' = [block EXCEPT ![m] = IF last THEN 0 ELSE b]
  /\ version' = [version EXCEPT ![m] = v]

Play(m) ==
  /\ pc[m] = "play" /\ block[m] # 0
  /\ IF step[m] = At(m)
       THEN Goto(m, "turn") /\ UNCHANGED <<data, block, ending, step, version>>
       ELSE /\ data' = [data EXCEPT ![block[m]].played =
                          Append(@, version[m])]
            /\ Played(m, block[m], version[m])
            /\ UNCHANGED pc
  /\ UNCHANGED <<weights, next, free, reported, turnAt, turns, begun, sleep,
                 upload, update>>

TurnComes(m) ==
  LET ready == Break = "no_turns" \/ turns[m] < allowed + Late(m) IN
  /\ pc[m] \in {"turn", "opening_turn"}
  /\ \/ WaitFor(m, ready)
     \/ /\ ready
        /\ turns' = [turns EXCEPT ![m] = @ + 1]
        /\ Goto(m, IF pc[m] = "turn" THEN "take" ELSE "start")
        /\ UNCHANGED <<weights, blocks, turnAt, block, ending, step, version,
                       begun, sleep, upload, update>>

Take(m) ==
  /\ pc[m] = "take"
  /\ data' = [data EXCEPT ![block[m]].played = Append(@, published)]
  /\ Played(m, block[m], published)
  /\ Goto(m, "play")
  /\ UNCHANGED <<weights, next, free, reported, turnAt, turns, begun, sleep,
                 upload, update>>

Open(m) ==
  /\ pc[m] = "play" /\ block[m] = 0
  /\ \/ WaitFor(m, published > 0)
     \/ /\ published > 0
        /\ IF ending[m] = 0
             THEN /\ version' = [version EXCEPT ![m] = published]
                  /\ UNCHANGED <<data, reported, ending>>
             ELSE /\ data' = [data EXCEPT ![ending[m]].valued = version[m]]
                  /\ reported' = Append(reported, ending[m])
                  /\ ending' = [ending EXCEPT ![m] = 0]
                  /\ UNCHANGED version
        /\ Goto(m, IF At(m) = 0 THEN "opening_turn" ELSE "start")
        /\ UNCHANGED <<weights, next, free, turnAt, block, step, turns, begun,
                       sleep, upload, update>>

Start(m) ==
  LET newest == IF At(m) = 0 THEN published ELSE version[m] IN
  /\ pc[m] = "start"
  /\ \/ WaitFor(m, next[m] # 0)
     \/ /\ next[m] # 0
        /\ next' = [next EXCEPT ![m] = 0]
        /\ begun' = [begun EXCEPT ![m] = @ + 1]
        /\ data' = [data EXCEPT ![next[m]] =
             [match |-> m, number |-> begun[m] + 1, played |-> <<newest>>,
              valued |-> 0]]
        /\ Played(m, next[m], newest)
        /\ Goto(m, "play")
        /\ UNCHANGED <<weights, free, reported, turnAt, turns, sleep, upload,
                       update>>

Match(m) ==
  \/ Wakes(m)
  \/ ~asleep[m] /\ (Play(m) \/ TurnComes(m) \/ Take(m) \/ Open(m) \/
                    Start(m))

-----------------------------------------------------------------------------

Listed(us) == SelectSeq(us, LAMBDA u: ~(u.finished /\ u.stage = "over"))
InFlight == SelectSeq(updates, LAMBDA u: ~u.finished)

Poll ==
  /\ trainer = "idle"
  /\ reported # <<>> \/ copied # {}
  /\ GiveBack(copied)
  /\ copied' = {} /\ reported' = <<>>
  /\ IF Gpu THEN waiting' = waiting \o reported /\ UNCHANGED arrived
            ELSE arrived' = arrived \o reported /\ UNCHANGED waiting
  /\ UNCHANGED <<weights, data, match, asleep, uploading, freeSlots, slots,
                 update>>

UploadStarts ==
  /\ trainer = "idle" /\ waiting # <<>> /\ freeSlots # {}
  /\ LET slot == Least(freeSlots) IN
       /\ uploading' = Append(uploading, <<Head(waiting), slot>>)
       /\ arrived' = Append(arrived, slot)
       /\ freeSlots' = freeSlots \ {slot}
  /\ waiting' = Tail(waiting)
  /\ copied' = IF Break = "release_early" THEN copied \cup {Head(waiting)}
               ELSE copied
  /\ UNCHANGED <<weights, blocks, match, sleep, slots, update>>

UploadEnds ==
  /\ uploading # <<>>
  /\ LET from == Head(uploading)[1] to == Head(uploading)[2] IN
       /\ slots' = [slots EXCEPT ![to] = data[from]]
       /\ data' = IF Break = "release_early" THEN data
                  ELSE [data EXCEPT ![from] = Nothing]
       /\ copied' = IF Break = "release_early" THEN copied
                    ELSE copied \cup {from}
  /\ uploading' = Tail(uploading)
  /\ UNCHANGED <<weights, next, free, reported, match, sleep, waiting, freeSlots, arrived,
                 update>>

Launch ==
  /\ trainer = "idle" /\ launched < Epochs
  /\ Len(arrived) >= Count /\ Len(InFlight) < 2
  /\ updates' = Append(Listed(updates),
                        [taken |-> SubSeq(arrived, 1, Count),
                         number |-> launched + 1, stage |-> "queued",
                         finished |-> FALSE])
  /\ arrived' = SubSeq(arrived, Count + 1, Len(arrived))
  /\ launched' = launched + 1
  /\ UNCHANGED <<weights, blocks, match, sleep, waiting, uploading, copied,
                 freeSlots, slots, finished>>

Uploaded(u) == \A i \in 1..Len(uploading): uploading[i][2] \notin Members(u.taken)

Computes ==
  \E i \in 1..Len(updates):
    LET u == updates[i] IN
    /\ \A j \in 1..i - 1: updates[j].stage = "over"
    /\ \/ /\ u.stage = "queued" /\ (Uploaded(u) \/ Break = "read_early")
          /\ updates' = [updates EXCEPT ![i].stage = "trains"]
       \/ /\ u.stage = "trains"
          /\ updates' = [updates EXCEPT ![i].stage = "logs"]
       \/ /\ u.stage = "logs"
          /\ updates' = [updates EXCEPT ![i].stage = "over"]
    /\ UNCHANGED <<weights, blocks, match, sleep, upload, launched, finished>>

Finish ==
  /\ trainer = "idle" /\ InFlight # <<>>
  /\ LET i == Len(updates) - Len(InFlight) + 1
         u == updates[i] IN
       /\ u.stage = "over" \/ (Break = "log_after_done" /\ u.stage = "logs")
       /\ updates' = Listed([updates EXCEPT ![i].finished = TRUE])
       /\ IF Gpu THEN /\ freeSlots' = freeSlots \cup Members(u.taken)
                      /\ slots' = Cleared(slots, Members(u.taken))
                      /\ UNCHANGED <<next, free, wake, data>>
                 ELSE /\ GiveBack(Members(u.taken))
                      /\ data' = Cleared(data, Members(u.taken))
                      /\ UNCHANGED <<freeSlots, slots>>
  /\ finished' = finished + 1
  /\ trainer' = "publish"
  /\ UNCHANGED <<published, allowed, reported, match, asleep, waiting,
                 uploading, copied, arrived, launched>>

Publish ==
  /\ trainer = "publish"
  /\ published' = published + 1
  /\ trainer' = "allow"
  /\ wake' = [m \in Matches |-> wake[m] \/ published = 0]
  /\ UNCHANGED <<allowed, blocks, match, asleep, upload, update>>

Allow ==
  /\ trainer = "allow"
  /\ allowed' = published
  /\ trainer' = "idle"
  /\ wake' = [m \in Matches |-> wake[m] \/ Break # "no_wake"]
  /\ UNCHANGED <<published, blocks, match, asleep, upload, update>>

Over == finished = Epochs /\ UNCHANGED vars

Next ==
  \/ \E m \in Matches: Match(m)
  \/ Poll \/ UploadStarts \/ UploadEnds \/ Launch \/ Computes \/ Finish
  \/ Publish \/ Allow
  \/ Over

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------

InMatches == UNION {{<<"next", m, next[m]>>, <<"block", m, block[m]>>,
                     <<"ending", m, ending[m]>>} : m \in Matches}
InUse == {h \in InMatches: h[3] # 0}
InTrainer ==
  {<<"free", 0, b>> : b \in free} \cup
  {<<"reported", i, reported[i]>> : i \in 1..Len(reported)} \cup
  {<<"waiting", i, waiting[i]>> : i \in 1..Len(waiting)} \cup
  {<<"uploading", i, uploading[i][1]>> : i \in 1..Len(uploading)} \cup
  {<<"copied", 0, b>> : b \in copied} \cup
  IF Gpu THEN {}
  ELSE {<<"arrived", i, arrived[i]>> : i \in 1..Len(arrived)} \cup
       UNION {{<<"update", u.number, b>> : b \in Members(u.taken)} :
              u \in {v \in Members(updates): ~v.finished}}

EveryBlockHasOneOwner ==
  \A b \in Blocks:
    Cardinality({h \in InUse \cup InTrainer: h[3] = b}) = 1

EverySlotHasOneOwner ==
  Gpu => \A s \in Slots:
    Cardinality({0 : x \in {s} \cap freeSlots} \cup
                {i \in 1..Len(arrived) : arrived[i] = s} \cup
                {-u.number : u \in {v \in Members(updates):
                                    ~v.finished /\ s \in Members(v.taken)}}) = 1

NothingReadIsOverwritten ==
  \A u \in Members(updates):
    u.stage \in {"trains", "logs"} =>
      /\ Uploaded(u)
      /\ u.finished => Gpu

Content(x) == IF Gpu THEN slots[x] ELSE data[x]
TrainedOn(u) == {Content(x) : x \in Members(u.taken)}

EpochIsOneSegmentOfEveryMatch ==
  \A u \in Members(updates):
    u.stage = "trains" =>
      {<<d.match, d.number>> : d \in TrainedOn(u)} = Matches \X {u.number}

Older(n) == IF n = 1 THEN 1 ELSE n - 1

DataIsAsOldAsTheTurnSays ==
  \A u \in Members(updates):
    u.stage = "trains" =>
      \A d \in TrainedOn(u):
        /\ Len(d.played) = Horizon
        /\ \A s \in 1..Horizon:
             d.played[s] = IF s <= turnAt[d.match] THEN Older(u.number)
                           ELSE u.number
        /\ d.valued = d.played[Horizon]

OneUpdateAtATime == Len(InFlight) <= 1

Held(b) == IF b = 0 THEN 0 ELSE data[b]
Taken(x) == IF Gpu THEN <<slots[x], {i \in 1..Len(uploading):
                                       uploading[i][2] = x}>>
            ELSE <<data[x], {}>>
UpToNumbering ==
  <<weights, EveryBlockHasOneOwner, EverySlotHasOneOwner,
    [m \in Matches |-> next[m] # 0], Cardinality(free),
    [i \in 1..Len(reported) |-> Held(reported[i])],
    turnAt, pc, step, turns, version, begun, sleep,
    [m \in Matches |-> <<Held(block[m]), Held(ending[m])>>],
    [i \in 1..Len(waiting) |-> Held(waiting[i])],
    [i \in 1..Len(uploading) |-> Held(uploading[i][1])],
    {Held(b) : b \in copied}, Cardinality(copied), Cardinality(freeSlots),
    [i \in 1..Len(arrived) |-> Taken(arrived[i])],
    [i \in 1..Len(updates) |->
      <<updates[i].number, updates[i].stage, updates[i].finished,
        [j \in 1..Count |-> Taken(updates[i].taken[j])]>>],
    launched, finished>>
=============================================================================
